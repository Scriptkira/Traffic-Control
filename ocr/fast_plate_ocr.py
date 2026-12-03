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
_PLATE_HEADER_RE = re.compile(r'PRADE|PADESH|RADESH|BAGAMAT|BAGMAT')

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

        # Zonal head: letters-digit(s)-letters (with BA[T/I]HA -> BA1HA
        # serif-1 normalization on English tempo plates).
        if re.match(r'^BA[TI]HA$', head):
            candidate = f"BA1HA{tail}"
            if PLATE_RE.match(candidate):
                return candidate, True

        m = re.match(r'^([A-Z018]{1,4}?)([\dOIL]{1,2})([A-Z018]{1,4})$', head)
        if m:
            p1 = m.group(1).translate(_TO_LETTER)
            num = m.group(2).translate(_TO_DIGIT)
            p2 = m.group(3).translate(_TO_LETTER)
            candidate = f"{p1}{num}{p2}{tail}"
            cm = PLATE_RE.match(candidate)
            if (cm and cm.group(1) in VALID_PROVINCE_CODES
                    and cm.group(3) in VALID_CATEGORY_CODES):
                return candidate, True

        # Provincial head: digits-letters (4-digit registration only).
        if tail_len == 4:
            m = re.match(r'^([\dOIL]{2,3})([A-Z018]{1,4})$', head)
            if m:
                num = m.group(1).translate(_TO_DIGIT)
                cat = m.group(2).translate(_TO_LETTER)
                candidate = f"{num}{cat}{tail}"
                cm = PROVINCIAL_RE.match(candidate)
                if cm and cm.group(2) in VALID_CATEGORY_CODES:
                    return candidate, True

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

    def read(self, plate_crop: np.ndarray, det_conf: float = 1.0) -> Optional[Tuple[str, float]]:
        """
        Read text from a plate crop.

        Returns (plate_text, confidence) or None.
        """
        if plate_crop is None or plate_crop.size == 0:
            logger.debug("reject: empty crop")
            return None
        if plate_crop.shape[0] < config.OCR_MIN_CROP_HEIGHT:
            logger.debug(
                f"reject: crop height {plate_crop.shape[0]}px < "
                f"OCR_MIN_CROP_HEIGHT ({config.OCR_MIN_CROP_HEIGHT}px)"
            )
            return None

        try:
            gray = self._preprocess(plate_crop)
            strips = self._split_lines(gray)

            # One batched recognizer forward for all line strips.
            # Results stay ALIGNED with strips (None = line unread), so
            # a missed line is identifiable and retryable.
            line_results = self._recognize_batched(strips)

            if len(strips) == 2:
                # Per-line salvage: the batched pass can whiff one line
                # while the other reads fine. Retry each missing line
                # individually — the bottom (registration) line with a
                # digits-only decoder, the top unconstrained. Without
                # the top retry, crisp two-line plates were logged as
                # digits-only whenever the batched pass lost line 1.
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
                    # When any line decoded as Devanagari, restrict the digit
                    # retry to ०-९ so cross-script confusion (e.g. ४ -> '8')
                    # cannot turn BA1HA4050 into BA1HA8050.
                    res = self._recognize_strip(
                        strips[1], digits_only=True, devanagari_digits=deva
                    )
                    if res is not None:
                        line_results[1] = res

            if len(strips) > 1 and all(
                self._line_empty(r) or r[1] < self._MIN_LINE_CONF
                for r in line_results
            ):
                # Every line strip read as noise — the line split was
                # probably wrong (a single-line plate cut mid-characters
                # by a false projection valley). Re-read the plate as
                # one strip before giving up: a real single-line plate
                # recognizes far better whole than halved.
                whole = self._recognize_strip(self._tighten(gray))
                if not self._line_empty(whole):
                    logger.debug(
                        f"line split yielded only noise — whole-plate "
                        f"reread: '{whole[0]}' ({whole[1]:.2f})"
                    )
                    line_results = [whole]

            if len(line_results) == 2 and not self._line_empty(line_results[0]):
                # Provincial plates carry a header line (बागमती प्रदेश ०१)
                # above the registration body. The header is metadata,
                # not identity — merged in, it produced reads like
                # '00SHAGAJATI6880' for plate 002JA8480. Drop it.
                head_txt = clean_raw_reading(line_results[0][0], 1, 64) or ""
                if _PLATE_HEADER_RE.search(head_txt):
                    logger.debug(
                        f"dropped provincial header line '{head_txt}'"
                    )
                    line_results = [line_results[1]]

            pairs = [r for r in line_results if not self._line_empty(r)]
            if not pairs:
                logger.debug(
                    f"reject: recognizer returned no text "
                    f"({len(strips)} line strip(s))"
                )
                return None

            scored = self._score_lines(pairs)
            if scored is not None and scored[2]:
                # Format-valid even with every line included — a
                # grammar match is stronger evidence than per-line
                # decoder confidence, keep the full read.
                return scored[0], scored[1]

            # A line read at garbage confidence is recognizer noise —
            # an unreadable top line comes back as e.g. '@नम' at 0.01,
            # and concatenating it corrupts the other line's honest
            # text ('4099' -> 'NAMA4099'). Since the full assembly
            # didn't snap to a valid plate above, drop noise lines and
            # score what remains.
            strong = [r for r in pairs if r[1] >= self._MIN_LINE_CONF]
            if strong and len(strong) < len(pairs):
                logger.debug(
                    f"dropped {len(pairs) - len(strong)} noise line(s) "
                    f"(conf < {self._MIN_LINE_CONF}): "
                    f"{[(t, round(c, 3)) for t, c in pairs if c < self._MIN_LINE_CONF]}"
                )
                rescored = self._score_lines(strong)
                if rescored is not None:
                    scored = rescored

            if scored is not None and scored[2]:
                return scored[0], scored[1]

            # Fast pass did not produce a format-valid plate.
            # On close-up readable crops (plate_crop.shape[0] >= 40), try:
            # 1) Dedicated English recognizer on the same strips (catches
            #    Latin plates where the Devanagari model confused I/1/B/8).
            deva_detected = any(
                _DEVANAGARI_RE.search(t) for t, _ in pairs
            )
            if not deva_detected and plate_crop.shape[0] >= 22:
                en_pairs = self._recognize_en_strips(strips)
                en_scored = self._score_lines(en_pairs) if en_pairs else None
                if en_scored is not None and en_scored[2]:
                    return en_scored[0], en_scored[1]
                if en_scored is not None and (
                    scored is None or (len(en_scored[0]), en_scored[1]) > (len(scored[0]), scored[1])
                ):
                    scored = en_scored

            # Geometric mid-split rescue for tilted/dark boxy two-line plates
            # (aspect < 2.3) when projection splitting collapsed to 1 strip.
            if (
                len(strips) == 1
                and det_conf >= 0.28
                and plate_crop.shape[0] >= 24
                and (gray.shape[1] / max(1, gray.shape[0])) < 2.3
                and (scored is None or not scored[2])
            ):
                mid = int(gray.shape[0] * 0.48)
                mid_strips = [self._tighten(gray[:mid]), self._tighten(gray[mid:])]
                mid_pairs = self._recognize_en_strips(mid_strips)
                if mid_pairs:
                    mid_scored = self._score_lines(mid_pairs)
                    if mid_scored is not None:
                        if mid_scored[2]:
                            return mid_scored[0], mid_scored[1]
                        if scored is None or (len(mid_scored[0]), mid_scored[1]) > (len(scored[0]), scored[1]):
                            scored = mid_scored

            # 2) Clean 3x grayscale CRAFT fallback (without sharpen/CLAHE ringing):
            #    runs whenever the fast pass didn't achieve format_valid (both
            #    1-strip AND mis-split 2-strip plates) on readable 24px+ crops.
            if (
                det_conf >= 0.30
                and plate_crop.shape[0] >= 24
                and plate_crop.shape[1] >= 48
                and (scored is None or not scored[2])
            ):
                raw_g = (
                    cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                    if plate_crop.ndim == 3
                    else plate_crop
                )
                scale_c = 3.0 if raw_g.shape[0] < 96 else 1.5
                clean_big = cv2.resize(
                    raw_g, None, fx=scale_c, fy=scale_c, interpolation=cv2.INTER_CUBIC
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
                # Partial reads (digits-only tails, garbled letter
                # zones, provincial-format bodies PLATE_RE can't model)
                # stay valid consensus input: the right-aligned char
                # vote in VehicleRecord needs them as digit evidence.
                # Read COMPLETENESS is judged on the stabilized
                # consensus instead — see classify_plate_read().
                return text, min(1.0, confidence)
            logger.debug(
                f"reject: '{text}' conf={confidence:.2f} below "
                f"threshold {self.conf_threshold} (not format-valid)"
            )
            return None

        except Exception as e:
            logger.warning(f"Fast OCR failed on plate crop: {e}")
            return None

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
        # split — but only when the two reads are near-equal length AND
        # one contains the other. A genuinely short line is often a
        # substring of the other by coincidence (top 'BA' inside a
        # bottom 'BA2JA3418') and must not be discarded.
        if len(texts) == 2:
            a, b = texts
            shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
            if (shorter and shorter in longer
                    and len(shorter) > 0.6 * len(longer)):
                texts = [longer]

        raw = "".join(texts)
        cleaned = clean_raw_reading(raw, self.min_length, self.max_length)
        if not cleaned or _SIGNBOARD_RE.search(cleaned):
            return None

        confidence = float(np.mean(confs))
        snapped, format_valid = snap_to_plate_grammar(cleaned)
        if format_valid:
            # A format-valid plate is stronger evidence than raw
            # decoder confidence (which runs low on small crops
            # without CRAFT's tight boxes) — boost it so it wins
            # consensus votes accordingly.
            confidence = min(1.0, max(confidence + 0.15, 0.40))
            return snapped, confidence, True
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
                    borderMode=cv2.BORDER_REPLICATE,
                )
                best = (g, b, ratio)

        gate = 0.40 if (tall and h >= 60) else 0.15
        if best[2] <= gate:
            logger.debug(f"shear-leveled two-line split (valley {best[2]:.2f})")
            return best[0], best[1]
        return None, None

    def _recognize_en_strips(
        self, strips: List[np.ndarray]
    ) -> List[Tuple[str, float]]:
        """Run the dedicated English recognizer on line strips."""
        out: List[Tuple[str, float]] = []
        for s in strips:
            res = self.en_reader.recognize(
                s, detail=1, paragraph=False, batch_size=2, contrast_ths=0.0
            )
            if not res:
                continue
            res = sorted(res, key=lambda r: min(p[0] for p in r[0]))
            txt = "".join(r[1] for r in res)
            conf = float(np.mean([r[2] for r in res]))
            if txt.strip():
                out.append((txt, conf))
        return out

    def _craft_fallback(
        self, gray: np.ndarray
    ) -> Optional[Tuple[str, float, bool]]:
        """
        Targeted CRAFT line-detection rescue when projection splitting did
        not yield a grammar-valid plate. Runs CRAFT once to localize boxes,
        then tests both English and Devanagari+English recognizers.
        """
        try:
            h_list, f_list = self.reader.detect(gray)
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
                    tail_txt = clean_raw_reading(pairs[-1][0], 1, 64) or ""
                    if _PLATE_HEADER_RE.search(head_txt) or PROVINCIAL_RE.match(tail_txt):
                        pairs = [pairs[-1]]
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
