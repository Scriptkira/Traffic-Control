"""
Fast Nepali plate OCR — recognition-only EasyOCR with grammar snapping.

Why this exists: EasyOCR's readtext() spends ~80% of its 200-400ms per
plate running CRAFT neural *text detection* — pure waste on a crop that
the YOLO plate detector already localized. This reader:

  1. Splits the two-line Nepali plate deterministically using a
     horizontal ink-projection profile (no neural detection),
  2. Feeds the line strips straight to EasyOCR's *recognizer*
     (reader.recognize) — same Devanagari+English model, ~15-25ms/line,
  3. Transliterates Devanagari (बा२ह४१५१ -> BA2HA4151) and snaps the
     result onto the Nepali plate grammar
     [province letters][digit][category letters][4 digits],
     with zone-aware confusion correction (O->0 in digit zones,
     0->O in letter zones, etc.).

Net effect: ~5-8x faster per read than readtext(), with higher accuracy
on format-valid plates. Same interface as PlateReader: read(crop) ->
(text, confidence) or None.
"""

import logging
import os
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from ocr.text_normalize import clean_raw_reading
from utils.device import resolve_device

logger = logging.getLogger(__name__)

# Nepali plate structure: province letters, province number,
# category letters, 3-4 digit registration number (e.g. BA1HA4099, BA47PA778).
PLATE_RE = re.compile(r'^([A-Z]{1,4})(\d{1,2})([A-Z]{1,4})(\d{3,4})$')

# Provincial-era plates (post-2017 embossed/painted, ~40% of the demo
# fleet): a header line naming the province (e.g. बागमती प्रदेश ०१)
# above a digits-first body — [2-3 digit lot][category][4 digits],
# e.g. ००२ज ८४८० -> 002JA8480. The body alone identifies the vehicle
# within its province.
PROVINCIAL_RE = re.compile(r'^(\d{2,3})([A-Z]{1,4})(\d{4})$')

# Transliterated fragments of the provincial header line — the header
# is metadata, not plate identity, and merging it into the read
# produced strings like '00SHAGAJATI6880' for plate 002JA8480.
_PLATE_HEADER_RE = re.compile(
    r'PRADE|PADESH|RADESH|PRDES|PRAD|BAGAMAT|BAGMAT|MADHESH|MADHES|MADESH|ADHESH|'
    r'KOSHI|GANDAK|LUMBIN|KARNAL|SUDUR'
)
_ZONE_CODES_PAT = "|".join(sorted((
    "ME", "KO", "SA", "JA", "BA", "NA", "GA", "GAN", "LU",
    "DH", "DHA", "RA", "BHE", "KA", "SE", "MA",
), key=len, reverse=True))
_LEADING_HEADER_RE = re.compile(
    r'^(?:\d{1,2})?[A-Z]*?(?:'
    + _PLATE_HEADER_RE.pattern
    + r')[A-Z]*?(?=\d|(?:'
    + _ZONE_CODES_PAT
    + r')\d)(.{4,})$'
)

# Bus route / destination signboards & non-plate text in Kathmandu footage that
# YOLO occasionally boxes as plates (e.g. '२ सिनमंगल' -> '2SANAMAGALA',
# 'SANANGANGA997', 'SAMA99').
_SIGNBOARD_RE = re.compile(
    r'SINAMANG|SANAMAG|SANANGA|MAGALA|RATNAP|KALANK|SAMAKH|GONGAB|GANGAB|'
    r'CHABAH|KOTES|BOUDH|MAITI|MAIT\b|^SAMA\d*$'
)
_LONG_WORD_RE = re.compile(r'[A-Z]{6,}')

# The zone codes that can legitimately open a Nepali plate, romanized
# the same way ocr/text_normalize.py transliterates them. These are the
# 14 pre-federal administrative zones (Mechi, Kosi, Sagarmatha,
# Janakpur, Bagmati, Narayani, Gandaki, Lumbini, Dhawalagiri, Rapti,
# Bheri, Karnali, Seti, Mahakali) — zonal-era plates, which is what
# this footage carries, all start with one of them. Both the 2-letter
# plate romanization and the transliterator's 3-letter form (trailing
# 'A' kept, e.g. ध -> DHA) are included; गं (Gandaki) comes out GAN.
VALID_PROVINCE_CODES = frozenset({
    "ME", "KO", "SA", "JA", "BA", "NA", "GA", "GAN", "LU",
    "DH", "DHA", "RA", "BHE", "KA", "SE", "MA",
})

# The vehicle-category letters that can follow the lot number, again in
# this project's transliteration. Zonal-system classes by ownership:
# private क KA / च CHA / प PA, three-wheeler ह HA, tractor त TA,
# public ख KHA / ज JA / फ PHA, government ग GA / झ JHA / ब BA,
# corporation घ GHA / ञ NYA, tourist य YA. (Diplomatic सी.डी. plates
# use a different structure PLATE_RE never matches, so CD is omitted.)
VALID_CATEGORY_CODES = frozenset({
    "KA", "KHA", "GA", "GHA", "CHA", "JA", "JHA", "NYA",
    "TA", "PA", "PHA", "BA", "HA", "YA",
})

# Devanagari codepoint block — used to detect a plate's script so the
# digit-line retry can be constrained to the matching digit set.
_DEVANAGARI_RE = re.compile(r'[ऀ-ॿ]')

# Zone-aware confusion pairs (aggressive but one-directional per zone).
_TO_DIGIT = str.maketrans({
    'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1',
    'Z': '2', 'S': '5', 'B': '8', 'G': '6', 'T': '7',
})
# Conservative on purpose: only the unambiguous digit->letter pairs.
# Anything broader manufactures "format-valid" garbage (e.g. reading
# GASHAN27708 as GA-5-HANZ-7708), which then outvotes honest reads.
_TO_LETTER = str.maketrans({
    '0': 'O', '1': 'I', '8': 'B',
})
# Unambiguous Devanagari/Latin zone-prefix lookalikes (e.g. व/ब -> WA/BA).
# WA and VA are never Nepali zone codes, so snapping them to BA when the
# rest of the plate strictly matches a valid category + registration block
# recovers genuine plates without fabricating false positives.
_ZONE_CONFUSION = {
    'WA': 'BA',
    'VA': 'BA',
    '8A': 'BA',
}


def _is_zonal_head(head_txt: str) -> bool:
    """True when head_txt is or starts with a valid Nepali zone code (incl. WA/VA/8A)."""
    if not head_txt:
        return False
    h_let = head_txt.translate(_TO_LETTER)
    for cand in (head_txt, h_let):
        c_norm = _ZONE_CONFUSION.get(cand[:2], cand[:2]) + cand[2:]
        if cand in VALID_PROVINCE_CODES or c_norm in VALID_PROVINCE_CODES:
            return True
        if any(
            cand.startswith(z) or c_norm.startswith(z)
            for z in VALID_PROVINCE_CODES
        ):
            return True
    return False


def _snap_core(text: str) -> Tuple[str, bool]:
    """Core Nepali zonal + provincial grammar matcher (no boundary trim)."""
    m = PLATE_RE.match(text)
    if (m and m.group(1) in VALID_PROVINCE_CODES
            and m.group(3) in VALID_CATEGORY_CODES):
        return text, True

    m = PROVINCIAL_RE.match(text)
    if m and m.group(2) in VALID_CATEGORY_CODES:
        return text, True

    if len(text) < 6 or len(text) > 12:
        return text, False

    # Try 4-digit registration tail first, then 3-digit (older 2-wheeler plates).
    for tail_len in (4, 3):
        if len(text) < tail_len + 3:
            continue
        head, tail = text[:-tail_len], text[-tail_len:]
        tail = tail.translate(_TO_DIGIT)
        if not tail.isdigit():
            continue

        # Normalize zone lookalikes (WA/VA/8A -> BA) before BA[TILZ]HA check
        # so WATHA4099 / VATHA4099 / 8ATHA4099 recover to BA1HA4099.
        head_zone = _ZONE_CONFUSION.get(head[:2], head[:2]) + head[2:]
        if re.match(r'^BA[TILZ]HA$', head_zone):
            candidate = f"BA1HA{tail}"
            if PLATE_RE.match(candidate):
                return candidate, True

        m = re.match(r'^([A-Z018]{1,4}?)([\dOILZT]{1,2})([A-Z018]{1,4})$', head)
        if m:
            p1 = m.group(1).translate(_TO_LETTER)
            p1 = _ZONE_CONFUSION.get(p1, p1)
            num = m.group(2).translate(_TO_DIGIT)
            p2 = m.group(3).translate(_TO_LETTER)
            candidate = f"{p1}{num}{p2}{tail}"
            cm = PLATE_RE.match(candidate)
            if (cm and cm.group(1) in VALID_PROVINCE_CODES
                    and cm.group(3) in VALID_CATEGORY_CODES):
                return candidate, True

        # Provincial head: digits-letters (4-digit registration only).
        if tail_len == 4:
            m = re.match(r'^([\dOQDILZ]{2,3})([A-Z018]{1,4})$', head)
            if m:
                num = m.group(1).translate(_TO_DIGIT)
                cat = m.group(2).translate(_TO_LETTER)
                candidate = f"{num}{cat}{tail}"
                cm = PROVINCIAL_RE.match(candidate)
                if cm and cm.group(2) in VALID_CATEGORY_CODES:
                    return candidate, True

            # Provincial province-number bleed (e.g. 01002JA8480, 03002JA8480,
            # 01032CHA5417 — leading 0[1-7] or [1-7] before 3-digit lot).
            if 10 <= len(text) <= 12:
                m_bleed = re.match(
                    r'^([0O]?[1-7])([\dOQDILZ]{3})([A-Z018]{1,4})$',
                    head,
                )
                if m_bleed:
                    num = m_bleed.group(2).translate(_TO_DIGIT)
                    cat = m_bleed.group(3).translate(_TO_LETTER)
                    candidate = f"{num}{cat}{tail}"
                    cm = PROVINCIAL_RE.match(candidate)
                    if (
                        cm
                        and len(cm.group(1)) == 3
                        and cm.group(2) in VALID_CATEGORY_CODES
                    ):
                        return candidate, True

    return text, False


def snap_to_plate_grammar(text: str) -> Tuple[str, bool]:
    """
    Try to conform a cleaned reading to the Nepali plate format.

    Returns (possibly corrected text, format_valid). Correction is only
    attempted when the string is close to the format — a trailing
    4-char block is treated as the digit zone, the middle single char
    as the province digit, the rest as letter zones.

    format_valid additionally requires the leading letters to be a real
    zone code (VALID_PROVINCE_CODES) and the middle letters a real
    vehicle-category code (VALID_CATEGORY_CODES): structure alone lets
    accidentally well-formed garbage through (e.g. 'LA2TA1282' — LA is
    no zone; 'NA8DNA6577' — DNA is no category).
    """
    snapped, valid = _snap_core(text)
    if valid:
        return snapped, True

    # Recover from 1 stray plate-rivet / border-rail character at the
    # left or right edge (e.g. 'L032CHA5417', 'IBA7CHA5183', 'BA1HA4099I')
    # ONLY when trimming yields a strict grammar-valid plate of length >= 7.
    if 8 <= len(text) <= 13:
        for cand in (text[1:], text[:-1] if not text[-1].isdigit() else ""):
            if len(cand) >= 7:
                s2, v2 = _snap_core(cand)
                if v2:
                    return s2, True

    # Recover from 2-char left border/bracket artifacts on provincial plates
    # (e.g. 'LLOO2JA8880' -> '002JA8880'), strictly requiring a 3-digit lot
    # provincial body with valid category.
    if 11 <= len(text) <= 13 and text[:2] in ("LL", "II", "IL", "LI"):
        s2, v2 = _snap_core(text[2:])
        if v2:
            cm = PROVINCIAL_RE.match(s2)
            if cm and len(cm.group(1)) == 3 and cm.group(2) in VALID_CATEGORY_CODES:
                return s2, True

    return text, False


def classify_plate_read(text: str) -> str:
    """
    Read-completeness label for a (consensus) plate text:

      "full"    — grammar-valid plate: zonal (PLATE_RE + real zone +
                  category codes) or provincial body (PROVINCIAL_RE +
                  real category code, e.g. 002JA8480).
      "digits"  — a trailing 4-digit registration block is present but
                  the rest isn't grammar-valid (garbled letter zones).
                  Registration digits are the most OCR-reliable part
                  of Nepali plates, so this is still usable.
      "partial" — no reliable registration block.

    A quality LABEL, deliberately not a gate: every tracked vehicle is
    counted and every stabilized consensus is logged; this only says
    how complete the read is.
    """
    if not text:
        return "partial"
    _, valid = snap_to_plate_grammar(text)
    if valid:
        return "full"
    return "digits" if re.search(r'\d{4}$', text) else "partial"


class FastPlateReader:
    """
    Recognition-only Nepali plate reader.

    Drop-in replacement for PlateReader — exposes read(plate_crop) ->
    (plate_text, confidence) | None.
    """

    def __init__(self, languages: list = None, gpu: bool = True):
        import easyocr

        langs = languages or config.OCR_LANGUAGES
        use_gpu = gpu and resolve_device("FastPlateReader (EasyOCR rec-only)") == "cuda"

        logger.info(
            f"Initializing FastPlateReader (languages={langs}, gpu={use_gpu}, "
            f"recognition-only — CRAFT detection bypassed)..."
        )
        easyocr_dir = os.path.join(config.MODELS_DIR, "easyocr")
        reader_kwargs = {"verbose": False}
        if os.path.isdir(easyocr_dir) and any(
            n.endswith(".pth") for n in os.listdir(easyocr_dir)
        ):
            reader_kwargs["model_storage_directory"] = easyocr_dir
            reader_kwargs["download_enabled"] = False
        try:
            self.reader = easyocr.Reader(langs, gpu=use_gpu, **reader_kwargs)
            self.en_reader = easyocr.Reader(["en"], gpu=use_gpu, detector=False, **reader_kwargs)
        except Exception as e:
            logger.warning(f"EasyOCR GPU init failed, trying CPU: {e}")
            self.reader = easyocr.Reader(langs, gpu=False, **reader_kwargs)
            self.en_reader = easyocr.Reader(["en"], gpu=False, detector=False, **reader_kwargs)

        self.min_length = config.OCR_MIN_PLATE_LENGTH
        self.max_length = config.OCR_MAX_PLATE_LENGTH
        self.conf_threshold = config.OCR_CONFIDENCE_THRESHOLD
        logger.info("FastPlateReader initialized.")

    # ── Public API ──────────────────────────────────────────────────

    def read(
        self,
        plate_crop: np.ndarray,
        det_conf: float = 1.0,
        allow_heavy: bool = True,
    ) -> Optional[Tuple[str, float]]:
        """
        Read text from a plate crop using an adaptive multi-stage pipeline:
          1. Red-channel-aware polarity normalization (black ink on white bg)
             + layout-aware band extraction (1-line, 2-line, 3-line provincial).
          2. Batched Devanagari+English recognition + digit-line allowlist retry
             + 1-line vertical-space tail split.
          3. Fast English-only pass when Devanagari wasn't detected.
          4. Targeted rescues on high-value crops (provincial bottom-body,
             natural-polarity fallback, bounded CRAFT rescue) ONLY when needed.

        Returns (plate_text, confidence) or None.
        """
        if plate_crop is None or plate_crop.size == 0:
            logger.debug("reject: empty crop")
            return None
        ph, pw = plate_crop.shape[:2]
        if ph < config.OCR_MIN_CROP_HEIGHT or pw < 24:
            logger.debug(
                f"reject: crop {pw}x{ph} below minimum size"
            )
            return None

        # Quick blank-surface guard (flat bumper / sky / blank stripe):
        # avoids wasting neural inference on empty patches.
        gray_raw = (
            cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
            if plate_crop.ndim == 3
            else plate_crop
        )
        iy0, iy1 = max(0, int(ph * 0.15)), max(1, int(ph * 0.85))
        ix0, ix1 = max(0, int(pw * 0.12)), max(1, int(pw * 0.88))
        inner_raw = gray_raw[iy0:iy1, ix0:ix1]
        if inner_raw.size == 0 or float(inner_raw.std()) < 7.5:
            return None

        try:
            bow = self._to_black_on_white(plate_crop)
            strips = self._extract_layout_strips(bow)
            scored, deva_seen, pairs = self._run_ne_cascade(strips, bow=bow)
            if scored is not None and scored[2]:
                return scored[0], scored[1]

            # 1-line vertical-space split: on single-line Nepali plates
            # (BA7CHA5183, 032CHA5417, 001CHA1148), a clear whitespace gap
            # separates prefix letters from the 4 registration digits.
            # Decoding the right block with digits-only allowlist prevents
            # letter/symbol substitutions (4->Q, 5->S, 1->L).
            if len(strips) == 1 and (pw / max(1, ph)) >= 2.0:
                split_scored = self._read_1line_split(strips[0], deva_seen=deva_seen)
                if split_scored is not None:
                    if split_scored[2]:
                        return split_scored[0], split_scored[1]
                    if scored is None:
                        scored = split_scored

            # Dedicated English recognizer on the same clean strips (catches
            # Latin plates such as BA1HA3997 / BA1HA4099, even when the
            # Devanagari model hallucinated low-confidence Devanagari).
            if ph >= 20 and (
                not deva_seen or scored is None or (not scored[2] and scored[1] < 0.42)
            ):
                en_pairs = self._recognize_en_strips(strips)
                en_scored = self._score_lines(en_pairs) if en_pairs else None
                if en_scored is not None and en_scored[2]:
                    return en_scored[0], en_scored[1]
                if (
                    len(strips) == 2
                    and not (
                        len(en_pairs) == 2
                        and re.search(r'\d{4}$', en_pairs[1][0].strip())
                    )
                ):
                    en_bot = self._recognize_en_strip(strips[1], digits_only=True)
                    if en_bot is not None:
                        if len(en_pairs) == 2:
                            en_pairs[1] = en_bot
                        elif len(en_pairs) == 1:
                            en_pairs = [en_pairs[0], en_bot]
                        en_scored = self._score_lines(en_pairs)
                if en_scored is not None:
                    if en_scored[2]:
                        return en_scored[0], en_scored[1]
                    if scored is None or (len(en_scored[0]), en_scored[1]) > (len(scored[0]), scored[1]):
                        scored = en_scored

            # Provincial bottom-65% pass for wide readable plates where the
            # province header touched the top of the registration body.
            if (
                allow_heavy
                and (det_conf >= 0.30 or scored is not None)
                and (pw / max(1, ph)) >= 2.4
                and ph >= 30
                and pw >= 72
                and (scored is None or not scored[2])
            ):
                bot_crop = plate_crop[int(ph * 0.34):, :]
                bot_bow = self._to_black_on_white(bot_crop)
                bh_b = bot_bow.shape[0]
                sc_b = max(1.0, 72.0 / max(1, bh_b))
                if sc_b > 1.0:
                    bot_bow = cv2.resize(bot_bow, None, fx=sc_b, fy=sc_b, interpolation=cv2.INTER_CUBIC)
                bot_strip = self._clean_strip(bot_bow)
                bot_scored = self._read_1line_split(bot_strip, deva_seen=deva_seen)
                if bot_scored is None or not bot_scored[2]:
                    r_whole = self._recognize_strip(bot_strip)
                    if r_whole is not None:
                        w_sc = self._score_lines([r_whole])
                        if w_sc is not None and (bot_scored is None or w_sc[2] or len(w_sc[0]) > len(bot_scored[0])):
                            bot_scored = w_sc
                if bot_scored is not None:
                    if bot_scored[2]:
                        return bot_scored[0], bot_scored[1]
                    if scored is None or (len(bot_scored[0]), bot_scored[1]) > (len(scored[0]), scored[1]):
                        scored = bot_scored

            # Targeted bounded CRAFT rescue ONLY for large, high-confidence
            # plates (e.g. slanted/italic BA.1HA / 4099) where heuristic
            # projection couldn't snap grammar.
            if (
                allow_heavy
                and det_conf >= 0.55
                and ph >= 36
                and pw >= 80
                and (scored is None or not scored[2])
            ):
                scale_c = min(2.0, 112.0 / ph) if ph < 112 else (144.0 / ph if ph > 160 else 1.0)
                clean_big = (
                    cv2.resize(
                        gray_raw, None, fx=scale_c, fy=scale_c,
                        interpolation=cv2.INTER_CUBIC if scale_c > 1.0 else cv2.INTER_AREA,
                    )
                    if scale_c != 1.0
                    else gray_raw
                )
                craft_scored = self._craft_fallback(clean_big)
                if craft_scored is not None:
                    if craft_scored[2]:
                        return craft_scored[0], craft_scored[1]
                    if scored is None or (len(craft_scored[0]), craft_scored[1]) > (len(scored[0]), scored[1]):
                        scored = craft_scored

            if scored is None:
                logger.debug(
                    "reject: read emptied by normalization "
                    f"(length bounds {self.min_length}-{self.max_length})"
                )
                return None

            text, confidence, format_valid = scored
            if format_valid:
                return text, confidence
            digit_count = sum(1 for ch in text if ch.isdigit())
            min_len_ok = (len(text) >= 4 and digit_count >= 1) or (
                len(text) == 3 and digit_count >= 2
            )
            if min_len_ok and confidence >= self.conf_threshold:
                return text, min(1.0, confidence)
            logger.debug(
                f"reject: '{text}' conf={confidence:.2f} below "
                f"threshold {self.conf_threshold} (not format-valid)"
            )
            return None

        except Exception as e:
            logger.warning(f"Fast OCR failed on plate crop: {e}")
            return None

    def _run_ne_cascade(
        self, strips: List[np.ndarray], bow: Optional[np.ndarray] = None
    ) -> Tuple[Optional[Tuple[str, float, bool]], bool, List[Tuple[str, float]]]:
        """Run Devanagari+English strip recognition, per-line salvage, and scoring."""
        line_results = self._recognize_batched(strips)

        if len(strips) == 2:
            if self._line_empty(line_results[0]):
                line_results[0] = self._recognize_strip(strips[0])
            deva = any(
                not self._line_empty(r) and _DEVANAGARI_RE.search(r[0])
                for r in line_results
            )
            has_latin_digit = (
                not self._line_empty(line_results[1])
                and any('0' <= ch <= '9' for ch in line_results[1][0])
            )
            if (
                self._line_empty(line_results[1])
                or not any(ch.isdigit() for ch in line_results[1][0])
                or (deva and has_latin_digit)
            ):
                res = self._recognize_strip(
                    strips[1], digits_only=True, devanagari_digits=deva
                )
                if res is not None:
                    line_results[1] = res

        if (
            bow is not None
            and len(strips) > 1
            and all(
                self._line_empty(r) or r[1] < self._MIN_LINE_CONF
                for r in line_results
            )
        ):
            whole_strip = self._clean_strip(self._scale_bow(bow))
            whole = self._recognize_strip(whole_strip)
            if not self._line_empty(whole):
                line_results = [whole]

        if len(line_results) == 2 and not self._line_empty(line_results[0]):
            head_txt = clean_raw_reading(line_results[0][0], 1, 64) or ""
            tail_txt = (
                clean_raw_reading(line_results[1][0], 1, 64)
                if not self._line_empty(line_results[1])
                else ""
            ) or ""
            if _PLATE_HEADER_RE.search(head_txt) or (
                tail_txt
                and PROVINCIAL_RE.match(tail_txt)
                and not _is_zonal_head(head_txt)
            ):
                line_results = [line_results[1]]

        pairs = [r for r in line_results if not self._line_empty(r)]
        if not pairs:
            return None, False, []

        deva_detected = any(_DEVANAGARI_RE.search(t) for t, _ in pairs)
        scored = self._score_lines(pairs)
        if scored is not None and scored[2]:
            return scored, deva_detected, pairs

        strong = [r for r in pairs if r[1] >= self._MIN_LINE_CONF]
        if strong and len(strong) < len(pairs):
            rescored = self._score_lines(strong)
            if rescored is not None:
                scored = rescored

        return scored, deva_detected, pairs

    def _read_1line_split(
        self, strip: np.ndarray, deva_seen: bool = False
    ) -> Optional[Tuple[str, float, bool]]:
        """
        Split a single-line plate at its widest central whitespace gap so
        the trailing 4 registration digits can be decoded with digits-only
        allowlist while the prefix stays unconstrained.
        """
        _, sb = cv2.threshold(
            strip, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        col_prof = np.convolve(
            sb.sum(axis=0).astype(np.float64), np.ones(5) / 5.0, mode="same"
        )
        sw = strip.shape[1]
        if sw < 40 or col_prof.max() <= 0:
            return None
        lo, hi = int(sw * 0.34), int(sw * 0.68)
        mid_c = col_prof[lo:hi]
        if mid_c.size == 0 or mid_c.min() > 0.18 * col_prof.max():
            return None
        split_x = lo + int(np.argmin(mid_c))
        left_s = cv2.copyMakeBorder(
            strip[:, :split_x], 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=255
        )
        right_s = cv2.copyMakeBorder(
            strip[:, split_x:], 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=255
        )
        lr_l = self._recognize_strip(left_s)
        if lr_l is None:
            return None
        has_left_deva = any('\u0900' <= c <= '\u097f' for c in lr_l[0])
        left_deva = has_left_deva or (
            deva_seen and not re.search(r'[A-Za-z0-9]', lr_l[0])
        )
        lr_r = self._recognize_strip(
            right_s, digits_only=True, devanagari_digits=left_deva
        )
        if lr_r is None:
            return None
        return self._score_lines([lr_l, lr_r])

    @staticmethod
    def _to_black_on_white(crop: np.ndarray) -> np.ndarray:
        """
        Select the highest-contrast channel (Green on red Nepali plates) and
        normalize polarity to dark ink on white background with gentle stretch.
        """
        if crop.ndim == 2:
            g = crop.copy()
        else:
            _, g_ch, r = cv2.split(crop)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            y0, y1 = int(h * 0.15), max(int(h * 0.15) + 1, int(h * 0.85))
            x0, x1 = int(w * 0.15), max(int(w * 0.15) + 1, int(w * 0.85))
            r_mean = float(r[y0:y1, x0:x1].mean())
            g_mean = float(g_ch[y0:y1, x0:x1].mean())
            if r_mean > g_mean + 20:
                gr_rng = float(
                    np.percentile(g_ch[y0:y1, x0:x1], 95)
                    - np.percentile(g_ch[y0:y1, x0:x1], 5)
                )
                gy_rng = float(
                    np.percentile(gray[y0:y1, x0:x1], 95)
                    - np.percentile(gray[y0:y1, x0:x1], 5)
                )
                g = g_ch.copy() if gr_rng >= gy_rng * 0.95 else gray
            else:
                g = gray

        h, w = g.shape[:2]
        y0, y1 = int(h * 0.15), max(int(h * 0.15) + 2, int(h * 0.85))
        x0, x1 = int(w * 0.15), max(int(w * 0.15) + 2, int(w * 0.85))
        inner = g[y0:y1, x0:x1]
        t_val, _ = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright_frac = float((inner > t_val).mean())
        ry0, ry1 = int(h * 0.14), max(int(h * 0.14) + 2, int(h * 0.86))
        rx0, rx1 = int(w * 0.14), max(int(w * 0.14) + 2, int(w * 0.86))
        ring = np.concatenate([
            g[ry0, rx0:rx1], g[ry1 - 1, rx0:rx1],
            g[ry0:ry1, rx0], g[ry0:ry1, rx1 - 1],
        ])
        if (
            (bright_frac < 0.55 and np.median(ring) < t_val)
            or (bright_frac < 0.42 and np.median(inner) < t_val)
        ):
            g = 255 - g
        p2, p98 = np.percentile(g[y0:y1, x0:x1], (2, 98))
        if p98 > p2 + 12:
            g = np.clip(
                (g.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255
            ).astype(np.uint8)
        return g

    @staticmethod
    def _clean_strip(strip: np.ndarray) -> np.ndarray:
        """Remove horizontal/vertical plate borders and edge rivets, then pad white."""
        h, w = strip.shape[:2]
        _, b = cv2.threshold(
            strip, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        n, labels, stats, _ = cv2.connectedComponentsWithStats(b, 8)
        out = strip.copy()
        edge_x = max(2, int(w * 0.02))
        if n > 1:
            inner_hs = [
                stats[i, cv2.CC_STAT_HEIGHT]
                for i in range(1, n)
                if stats[i, cv2.CC_STAT_LEFT] > edge_x
                and stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] < w - edge_x
                and stats[i, cv2.CC_STAT_AREA] > 15
            ]
            med_h = float(np.median(inner_hs)) if inner_hs else h * 0.6
            kill_lut = np.zeros(n, dtype=bool)
            for i in range(1, n):
                x, y, cw, ch, area = stats[i]
                touches_x = (x <= edge_x) or (x + cw >= w - edge_x)
                touches_y = (y <= 1) or (y + ch >= h - 1)
                fill = area / max(1, cw * ch)
                if (
                    (cw > 0.70 * w and ch < 0.35 * h)
                    or (touches_x and ch > 0.80 * h and cw < 0.16 * w)
                    or (touches_x and cw < 0.18 * w and fill > 0.55)
                    or (touches_x and ch < 0.45 * med_h and cw < 0.12 * w)
                    or (touches_x and touches_y and area > 0.10 * w * h)
                ):
                    kill_lut[i] = True
            if kill_lut.any():
                kill_mask = kill_lut[labels]
                out[kill_mask] = 255
                b[kill_mask] = 0
        cols = b.sum(axis=0)
        nz = np.nonzero(cols > 0)[0]
        if len(nz) >= 10:
            x1 = max(0, int(nz[0]) - 3)
            x2 = min(w, int(nz[-1]) + 4)
            out = out[:, x1:x2]
        return cv2.copyMakeBorder(out, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=255)

    @staticmethod
    def _scale_bow(bow: np.ndarray) -> np.ndarray:
        """Scale polarity-normalized plate crop to recognizer-friendly height."""
        h = bow.shape[0]
        if h < 28:
            scale = 4.0
        elif h < 48:
            scale = 3.0
        elif h < 80:
            scale = 2.0
        elif h > 160:
            scale = 140.0 / h
        else:
            scale = 1.0
        if scale != 1.0:
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            return cv2.resize(bow, None, fx=scale, fy=scale, interpolation=interp)
        return bow

    def _extract_layout_strips(self, bow: np.ndarray) -> List[np.ndarray]:
        """
        Extract clean text-line strips from a polarity-normalized plate image.
        Handles 1-line zonal, 2-line zonal, 2-line wide provincial (drops
        short top header), and 3-line boxy provincial plates.
        """
        bow = self._scale_bow(bow)

        bh, bw = bow.shape[:2]
        ix0, ix1 = max(0, int(bw * 0.12)), min(bw, int(bw * 0.88))
        iy0, iy1 = max(0, int(bh * 0.04)), min(bh, int(bh * 0.96))
        inner = bow[iy0:iy1, ix0:ix1]
        if inner.size == 0:
            return [self._clean_strip(bow)]

        _, bi = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        prof = np.convolve(bi.sum(axis=1).astype(np.float64), np.ones(5) / 5.0, mode="same")
        mx = prof.max()
        bands = []
        if mx > 0:
            act = prof > 0.14 * mx
            inb, s = False, 0
            for i, a in enumerate(act):
                if a and not inb:
                    s = i
                    inb = True
                elif not a and inb:
                    if i - s >= max(8, int(0.10 * bh)):
                        bands.append((s + iy0, i + iy0))
                    inb = False
            if inb and len(act) - s >= max(8, int(0.10 * bh)):
                bands.append((s + iy0, len(act) + iy0))

        merged = []
        for b0, b1 in bands:
            if merged and b0 - merged[-1][1] < 3:
                merged[-1] = (merged[-1][0], b1)
            else:
                merged.append((b0, b1))
        bands = merged

        # Drop short provincial header on 3-line boxy plates
        if len(bands) >= 3:
            hs = [b1 - b0 for b0, b1 in bands]
            if hs[0] < 0.65 * max(hs[1:]):
                bands = bands[1:]
        if len(bands) > 2:
            bands = sorted(bands, key=lambda b: b[1] - b[0], reverse=True)[:2]
            bands.sort()

        # Drop short provincial header on 2-line wide plates
        if len(bands) == 2:
            h0 = bands[0][1] - bands[0][0]
            h1 = bands[1][1] - bands[1][0]
            if h0 < 0.38 * h1 and (bw / max(1, bh)) >= 2.2:
                bands = [bands[1]]

        # Boxy 2-line plates where lines touch: try valley / shear / mid-split
        if len(bands) <= 1 and (bw / max(1, bh)) < 2.2 and bh >= 40:
            y_mid_lo, y_mid_hi = int(len(prof) * 0.30), int(len(prof) * 0.70)
            if y_mid_hi > y_mid_lo and mx > 0:
                sp = y_mid_lo + int(np.argmin(prof[y_mid_lo:y_mid_hi]))
                if prof[sp] < 0.40 * mx:
                    bands = [(iy0, sp + iy0), (sp + iy0, iy1)]
                else:
                    _, bi_full = cv2.threshold(
                        bow, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
                    )
                    bi_full = self._strip_frame_ink(bi_full)
                    g_lvl, b_lvl = self._shear_level(bow, bi_full, tall=True)
                    sp2 = self._valley_split(b_lvl, tall=True) if g_lvl is not None else None
                    if sp2 is not None and g_lvl is not None:
                        bow = g_lvl
                        bh, bw = bow.shape[:2]
                        bands = [(0, sp2), (sp2, bh)]
                    else:
                        mid = int(bh * 0.48)
                        bands = [(iy0, mid), (mid, iy1)]

        if not bands:
            bands = [(iy0, iy1)]

        strips = []
        for y_a, y_b in bands:
            ya = max(0, y_a - 2)
            yb = min(bh, y_b + 2)
            s = self._clean_strip(bow[ya:yb, max(0, int(bw * 0.02)):min(bw, int(bw * 0.98))])
            if s.shape[0] >= 12 and s.shape[1] >= 16:
                strips.append(s)
        return strips or [self._clean_strip(bow)]

    # ── Internals ───────────────────────────────────────────────────

    _SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

    # Per-line noise floor: measured garbage on unreadable line strips
    # scores 0.007-0.12, honest line reads 0.25+. Applied only when the
    # full multi-line assembly is not already format-valid.
    _MIN_LINE_CONF = 0.15

    def _score_lines(
        self, pairs: List[Tuple[str, float]]
    ) -> Optional[Tuple[str, float, bool]]:
        """
        Assemble line reads into one plate candidate.

        Returns (text, confidence, format_valid), with the format-valid
        confidence boost applied, or None when normalization empties
        the assembled text.
        """
        texts = [t for t, _ in pairs]
        confs = [c for _, c in pairs]

        # Guard against reading the same text twice via a bad line
        # split — either near-equal length containment OR a valid
        # prefix/body overlap (e.g. 'BA1HA' + 'BA1HA4099').
        if len(texts) == 2:
            a, b = texts
            shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
            if shorter and shorter in longer and len(shorter) > 0.6 * len(longer):
                texts = [longer]
            else:
                shorter_c = clean_raw_reading(shorter, 1, 48)
                longer_c = clean_raw_reading(longer, 1, 48)
                if (
                    shorter_c
                    and longer_c
                    and len(shorter_c) >= 2
                    and not shorter_c.isdigit()
                    and longer_c.startswith(shorter_c)
                    and snap_to_plate_grammar(longer_c)[1]
                ):
                    texts = [longer]

        raw = "".join(texts)
        cleaned = clean_raw_reading(raw, 1, 48)
        if not cleaned or _SIGNBOARD_RE.search(cleaned):
            return None

        # Strip leading provincial header text (+ optional province number)
        # when a plate body follows, BEFORE length truncation and grammar
        # snapping so merged reads like BAGAMATI01002JA8480 keep their body.
        hdr_stripped = False
        m_hdr = _LEADING_HEADER_RE.match(cleaned)
        if m_hdr:
            body = m_hdr.group(1)
            if _SIGNBOARD_RE.search(body):
                return None
            cleaned = body
            hdr_stripped = True

        confidence = float(np.mean(confs))
        snapped, format_valid = snap_to_plate_grammar(cleaned)
        if not format_valid and hdr_stripped:
            m_prov = re.match(r'^(?:0[1-7]|[1-7])([A-Z0-9]{4,})$', cleaned)
            if m_prov:
                sub = m_prov.group(1)
                s2, v2 = snap_to_plate_grammar(sub)
                if v2:
                    snapped, format_valid = s2, True
                else:
                    cleaned = sub

        if format_valid:
            if len(snapped) < self.min_length or len(snapped) > self.max_length:
                return None
            # A format-valid plate is stronger evidence than raw
            # decoder confidence (which runs low on small crops
            # without CRAFT's tight boxes) — boost it so it wins
            # consensus votes accordingly.
            confidence = min(1.0, max(confidence + 0.15, 0.40))
            return snapped, confidence, True

        if len(cleaned) < self.min_length:
            return None
        if len(cleaned) > self.max_length:
            cleaned = cleaned[:self.max_length]
        if _LONG_WORD_RE.search(cleaned):
            # Genuine Nepali plates never carry 6+ consecutive English
            # letters without an intervening lot/registration digit.
            return None
        return cleaned, confidence, False

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        """
        Grayscale, aggressive integer upscale + sharpen (the combination
        validated on this footage by the legacy reader), then CLAHE.
        """
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

        h = gray.shape[0]
        # Two lines of ~64px each — recognition model input height.
        if h < 32:
            s = 6.0
        elif h < 64:
            s = 4.0
        elif h < 128:
            s = 2.0
        else:
            s = 1.0
        if s > 1.0:
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            gray = cv2.filter2D(gray, -1, self._SHARPEN)

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _tighten(self, strip: np.ndarray) -> np.ndarray:
        """
        Trim a line strip to its ink extents (plus a small margin).

        This substitutes for what CRAFT detection gave the recognizer:
        a tight text box without the plate border, rivets, and shadow
        that otherwise wreck recognition confidence.
        """
        h, w = strip.shape[:2]
        _, binary = cv2.threshold(
            strip, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        # Ignore a thin frame border in the ink search
        bh, bw = max(2, h // 12), max(2, w // 24)
        inner = binary[bh:h - bh, bw:w - bw]
        if inner.size == 0:
            return strip

        rows = inner.sum(axis=1)
        cols = inner.sum(axis=0)
        r_ink = np.nonzero(rows > 0.05 * (rows.max() + 1))[0]
        c_ink = np.nonzero(cols > 0.05 * (cols.max() + 1))[0]
        if len(r_ink) < 8 or len(c_ink) < 8:
            return strip

        m = 4  # margin
        y1 = max(0, bh + r_ink[0] - m)
        y2 = min(h, bh + r_ink[-1] + m)
        x1 = max(0, bw + c_ink[0] - m)
        x2 = min(w, bw + c_ink[-1] + m)
        if y2 - y1 < 12 or x2 - x1 < 16:
            return strip
        return strip[y1:y2, x1:x2]

    def _split_lines(self, gray: np.ndarray) -> List[np.ndarray]:
        """
        Split a (possibly) two-line plate into line strips using the
        horizontal ink-projection profile — the row band with the least
        ink near the vertical middle is the line gap.

        Tilted plates fill the straight projection valley (the tail of
        line 1 overlaps the head of line 2 in row space — measured 0.43
        valley ratio on a plate needing ~8° of leveling, vs the 0.15
        guard), which used to silently degrade them to single-strip
        reads that latch onto the digits line. When the straight valley
        fails, shear angles are searched for one that opens a clean gap.
        """
        h, w = gray.shape[:2]
        if h < 40:  # too short to hold two readable lines
            return [self._tighten(gray)]

        tall = (w / max(1, h)) < 2.2
        thresh_modes = [cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU]
        if np.median(gray) < 155:
            # Dark-background plates (red/black Nepali plates, even after CLAHE)
            # have light text.
            thresh_modes.append(cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        for mode in thresh_modes:
            _, binary = cv2.threshold(gray, 0, 255, mode)
            binary = self._strip_frame_ink(binary)
            split = self._valley_split(binary, tall=tall)
            if split is None:
                gray_lvl, binary_lvl = self._shear_level(gray, binary, tall=tall)
                if gray_lvl is not None:
                    split = self._valley_split(binary_lvl, tall=tall)
                    if split is not None:
                        gray = gray_lvl
            if split is not None:
                top, bottom = gray[:split], gray[split:]
                if top.shape[0] >= 12 and bottom.shape[0] >= 12:
                    return [self._tighten(top), self._tighten(bottom)]

        return [self._tighten(gray)]

    @staticmethod
    def _strip_frame_ink(binary: np.ndarray) -> np.ndarray:
        """
        Remove the plate's frame/rim from an ink mask: connected
        components that touch the crop edge AND span most of a
        dimension are border artifacts, not characters. Left in, the
        frame's side rails add ink to every profile row and no line
        gap can ever show (measured: a clean two-line plate's valley
        read 0.43 with its frame, 0.02 without).
        """
        h, w = binary.shape[:2]
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if n <= 1:
            return binary
        edge = np.unique(np.concatenate([
            labels[0], labels[-1], labels[:, 0], labels[:, -1]
        ]))
        out = binary.copy()
        for lbl in edge:
            if lbl == 0:
                continue
            _, _, bw, bh, _ = stats[lbl]
            if bw > 0.85 * w or bh > 0.85 * h:
                out[labels == lbl] = 0
        return out

    @staticmethod
    def _valley_split(binary: np.ndarray, tall: bool = False) -> Optional[int]:
        """
        Find the row separating two text lines in an ink mask, or None.

        A real line gap is nearly ink-free relative to text rows, and
        both halves must contain substantial text of their own —
        otherwise this is a single-line plate whose characters merely
        thin out mid-height (e.g. 0/8 digit strokes), and splitting it
        reads the same text twice.
        """
        h = binary.shape[0]
        profile = binary.sum(axis=1).astype(np.float64)
        # Smooth to ignore single-row noise
        kernel = np.ones(5) / 5.0
        profile = np.convolve(profile, kernel, mode="same")

        lo, hi = int(h * 0.25), int(h * 0.75)
        band = profile[lo:hi]
        if band.size == 0 or profile.max() <= 0:
            return None
        split = lo + int(np.argmin(band))

        max_val = profile.max()
        valley_limit = 0.42 if (tall and h >= 60) else 0.15
        peak_limit = 0.55 if (tall and h >= 60) else 0.40

        if profile[split] > valley_limit * max_val:
            return None
        top_peak = profile[:split].max() if split > 0 else 0
        bot_peak = profile[split:].max() if split < h else 0
        if min(top_peak, bot_peak) < peak_limit * max_val:
            return None
        return split

    def _shear_level(self, gray: np.ndarray, binary: np.ndarray, tall: bool = False):
        """
        Search vertical shear angles (±~17°) for the one that opens the
        deepest ink-free valley between two text lines, and return the
        (sheared gray, sheared binary) pair — or (None, None) when no
        shear produces a usable valley.
        """
        h, w = gray.shape[:2]

        best = (None, None, 1.0)  # (gray, binary, valley_ratio)
        for t in (-0.25, -0.15, -0.08, 0.08, 0.15, 0.25):
            pad = int(abs(t) * w) + 1
            ty = pad if t < 0 else 0
            m = np.float32([[1, 0, 0], [t, 1, ty]])
            size = (w, h + pad)
            b = cv2.warpAffine(
                binary, m, size,
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            profile = b.sum(axis=1).astype(np.float64)
            profile = np.convolve(profile, np.ones(5) / 5.0, mode="same")
            if profile.max() <= 0:
                continue
            bh = b.shape[0]
            band = profile[int(bh * 0.25):int(bh * 0.75)]
            if band.size == 0:
                continue
            ratio = band.min() / profile.max()
            if ratio < best[2]:
                g = cv2.warpAffine(
                    gray, m, size,
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=255,
                )
                best = (g, b, ratio)

        gate = 0.40 if (tall and h >= 60) else 0.15
        if best[2] <= gate:
            logger.debug(f"shear-leveled two-line split (valley {best[2]:.2f})")
            return best[0], best[1]
        return None, None

    def _recognize_en_strip(
        self, strip: np.ndarray, digits_only: bool = False
    ) -> Optional[Tuple[str, float]]:
        """Run the dedicated English recognizer on a single strip."""
        kwargs = {
            "detail": 1,
            "paragraph": False,
            "batch_size": 2,
            "contrast_ths": 0.0,
        }
        if digits_only:
            kwargs["allowlist"] = "0123456789"
        res = self.en_reader.recognize(strip, **kwargs)
        if not res:
            return None
        res = sorted(res, key=lambda r: min(p[0] for p in r[0]))
        txt = "".join(r[1] for r in res)
        conf = float(np.mean([r[2] for r in res]))
        if not txt.strip():
            return None
        return txt, conf

    def _recognize_en_strips(
        self, strips: List[np.ndarray]
    ) -> List[Tuple[str, float]]:
        """Run the dedicated English recognizer on line strips."""
        out: List[Tuple[str, float]] = []
        for s in strips:
            r = self._recognize_en_strip(s)
            if r is not None:
                out.append(r)
        return out

    def _craft_fallback(
        self, gray: np.ndarray
    ) -> Optional[Tuple[str, float, bool]]:
        """
        Targeted CRAFT line-detection rescue when projection splitting did
        not yield a grammar-valid plate. Runs CRAFT once with bounded canvas
        to localize boxes, then tests Devanagari+English and English recognizers.
        """
        try:
            h_list, f_list = self.reader.detect(gray, canvas_size=320, mag_ratio=1.0)
            boxes = h_list[0] if h_list else []
            free = f_list[0] if f_list else []
            if not boxes and not free:
                return None

            best = None
            deva_seen = False
            for rec in (self.reader, self.en_reader):
                if rec is self.en_reader and deva_seen:
                    break
                results = rec.recognize(
                    gray,
                    horizontal_list=boxes,
                    free_list=free,
                    detail=1,
                    paragraph=False,
                    contrast_ths=0.0,
                )
                if not results:
                    continue
                if rec is self.reader:
                    deva_seen = any(_DEVANAGARI_RE.search(r[1]) for r in results if r[1])
                results = sorted(
                    results,
                    key=lambda r: (
                        (min(p[1] for p in r[0]) + max(p[1] for p in r[0])) / 2,
                        min(p[0] for p in r[0]),
                    ),
                )
                if rec is self.reader and deva_seen and results:
                    last_box, last_txt, _ = results[-1]
                    if last_txt and any("0" <= ch <= "9" for ch in last_txt):
                        xs = [int(round(p[0])) for p in last_box]
                        ys = [int(round(p[1])) for p in last_box]
                        bx = [max(0, min(xs)), min(gray.shape[1], max(xs)),
                              max(0, min(ys)), min(gray.shape[0], max(ys))]
                        if bx[1] > bx[0] + 4 and bx[3] > bx[2] + 4:
                            deva_retry = self.reader.recognize(
                                gray,
                                horizontal_list=[bx],
                                free_list=[],
                                detail=1,
                                paragraph=False,
                                contrast_ths=0.0,
                                allowlist="०१२३४५६७८९",
                            )
                            if deva_retry and deva_retry[0][1].strip():
                                results[-1] = deva_retry[0]
                pairs = [
                    (r[1], float(r[2]))
                    for r in results
                    if r[1] and r[1].strip() and float(r[2]) >= self._MIN_LINE_CONF
                ]
                if len(pairs) >= 2:
                    head_txt = clean_raw_reading(pairs[0][0], 1, 64) or ""
                    rest_txt = clean_raw_reading(
                        "".join(p[0] for p in pairs[1:]), 1, 64
                    ) or ""
                    if _PLATE_HEADER_RE.search(head_txt) or (
                        rest_txt
                        and PROVINCIAL_RE.match(rest_txt)
                        and not _is_zonal_head(head_txt)
                    ):
                        pairs = pairs[1:]
                if not pairs:
                    continue
                scored = self._score_lines(pairs)
                if scored is None:
                    continue
                if scored[2]:
                    return scored
                if best is None or (len(scored[0]), scored[1]) > (len(best[0]), best[1]):
                    best = scored
            return best
        except Exception as e:
            logger.debug(f"CRAFT fallback failed: {e}")
            return None

    @staticmethod
    def _line_empty(result: Optional[Tuple[str, float]]) -> bool:
        """True when a per-strip recognition slot holds no usable text."""
        return result is None or not result[0].strip()

    def _recognize_batched(
        self, strips: List[np.ndarray]
    ) -> List[Optional[Tuple[str, float]]]:
        """
        Recognize all line strips in ONE recognizer call: strips are
        stacked into a single canvas (padded to common width, separated
        by blank gaps) and passed as a horizontal_list, so the model
        runs one batched forward instead of one call per line.

        Returns a list ALIGNED with `strips` — entry i is (text, conf)
        for strip i, or None when the recognizer produced nothing for
        that strip. Alignment is what lets the caller retry exactly the
        line that failed.
        """
        if len(strips) == 1:
            return [self._recognize_strip(strips[0])]

        gap = 16
        w = max(s.shape[1] for s in strips)
        total_h = sum(s.shape[0] for s in strips) + gap * (len(strips) - 1)
        canvas = np.full((total_h, w), 255, dtype=np.uint8)

        boxes = []
        centers = []  # vertical center of each strip on the canvas
        y = 0
        for s in strips:
            sh, sw = s.shape[:2]
            canvas[y:y + sh, :sw] = s
            # Box tight to the strip's OWN width — spanning the full
            # padded canvas width put a slab of blank padding inside
            # narrower strips' boxes and degraded their recognition.
            boxes.append([0, sw, y, y + sh])  # [x_min, x_max, y_min, y_max]
            centers.append(y + sh / 2)
            y += sh + gap

        results = self.reader.recognize(
            canvas,
            horizontal_list=boxes,
            free_list=[],
            detail=1,
            paragraph=False,
            batch_size=len(boxes),
            contrast_ths=0.0,
        )

        # Map each result back to its strip by vertical center; keep
        # slots with no text as None so the caller sees which line failed.
        out: List[Optional[Tuple[str, float]]] = [None] * len(strips)
        for r in results or []:
            text, conf = r[1], float(r[2])
            if not text.strip():
                continue
            yc = (min(p[1] for p in r[0]) + max(p[1] for p in r[0])) / 2
            idx = min(range(len(strips)), key=lambda i: abs(centers[i] - yc))
            if out[idx] is None:
                out[idx] = (text, conf)
            else:  # recognizer split one strip into fragments — merge
                out[idx] = (out[idx][0] + text, (out[idx][1] + conf) / 2)
        return out

    def _recognize_strip(
        self,
        strip: np.ndarray,
        digits_only: bool = False,
        devanagari_digits: bool = False,
    ) -> Optional[Tuple[str, float]]:
        """
        Run EasyOCR's recognizer (no detection stage) on one line strip.

        digits_only constrains the decoder to digits for the bottom
        (registration-number) line — a large accuracy win there.
        devanagari_digits further restricts that to ०-९ (for plates
        whose other lines decoded as Devanagari): the allowlist is a
        hard decode-time mask, so excluding Latin digits makes the
        ४ -> '8' cross-script confusion impossible.
        """
        # contrast_ths=0 disables EasyOCR's low-contrast retry, which
        # silently re-runs the recognition model (doubling latency) on
        # exactly the kind of low-contrast crops plates produce — CLAHE
        # in _preprocess already handles contrast deterministically.
        kwargs = {
            "detail": 1,
            "paragraph": False,
            "batch_size": 2,
            "contrast_ths": 0.0,
        }
        if digits_only:
            kwargs["allowlist"] = (
                "०१२३४५६७८९" if devanagari_digits
                else "0123456789०१२३४५६७८९"
            )

        results = self.reader.recognize(strip, **kwargs)
        if not results:
            return None

        # Whole strip is one line — concatenate left-to-right just in
        # case the recognizer returned fragments.
        results = sorted(results, key=lambda r: min(p[0] for p in r[0]))
        text = "".join(r[1] for r in results)
        conf = float(np.mean([r[2] for r in results]))
        if not text.strip():
            return None
        return text, conf
