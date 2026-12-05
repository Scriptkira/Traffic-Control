"""
Vehicle Record — Data class for tracked vehicle state.

Maintains the best OCR reading and tracking state for each
vehicle across multiple frames.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import config
from ocr.fast_plate_ocr import classify_plate_read
from ocr.text_normalize import clean_consensus_reading


def _is_4digit_full(text: Optional[str], quality: Optional[str] = None) -> bool:
    """True when text is a grammar-valid 'full' plate ending in 4 registration digits."""
    if not text or len(text) < 4 or not text[-4:].isdigit():
        return False
    if quality is None:
        quality = classify_plate_read(text)
    return quality == "full"


@dataclass
class VehicleRecord:
    """
    Persistent record for a tracked vehicle.

    Stores the best OCR reading seen so far and tracking metadata.
    Only updates plate text when a higher-confidence reading arrives.
    """

    track_id: int
    vehicle_class: str = "Vehicle"
    best_plate_text: Optional[str] = None
    best_confidence: float = 0.0
    plate_bbox: Optional[tuple] = None
    crossed_tripwire: bool = False
    logged: bool = False
    frames_seen: int = 0
    ocr_attempts: int = 0
    ocr_last_frame: int = -100
    best_ocr_area: float = 0.0
    last_bbox: Optional[tuple] = None

    # History of raw readings: list of (plate_text, confidence, area)
    plate_history: list = field(default_factory=list)

    # A candidate replacement consensus text seen on the immediately
    # preceding vote, awaiting a second, agreeing vote before it's
    # allowed to overwrite an already-logged reading (see update_plate).
    pending_consensus: Optional[str] = None

    def update_plate(
        self,
        plate_text: str,
        confidence: float,
        plate_bbox: tuple = None,
    ) -> bool:
        """
        Update the plate reading using area-weighted confidence character consensus.
        """
        if not plate_text:
            return False

        # Crop area is recorded for diagnostics but deliberately NOT
        # used as a vote weight: read quality is non-monotonic in crop
        # size. The largest crops come from the tripwire-crossing
        # frames where the plate is tilted/flattened, and area
        # weighting let those garbage reads outvote correct mid-range
        # reads (measured: '8050' from a 202x122 crossing crop outvoted
        # '4050' from a 92x63 mid-approach crop, logging 808050 for
        # plate BA1HA4050). The size floor is already enforced at read
        # time (OCR_MIN_CROP_HEIGHT); an upper size/aspect bound can't
        # be used instead because flattened two-line plates overlap
        # legitimate single-line plates in shape (aspect ~4.4 vs ~4.5).
        if plate_bbox:
            x1, y1, x2, y2 = plate_bbox
            area = max(1.0, (x2 - x1) * (y2 - y1))
        else:
            area = 1.0

        # Append new reading to history: (plate_text, confidence, area)
        self.plate_history.append((plate_text, confidence, area))
        if len(self.plate_history) > 30:
            full4_idx = []
            full3_idx = []
            other_idx = []
            for idx, (r, _, _) in enumerate(self.plate_history):
                if classify_plate_read(r) == "full":
                    if len(r) >= 4 and r[-4:].isdigit():
                        full4_idx.append(idx)
                    else:
                        full3_idx.append(idx)
                else:
                    other_idx.append(idx)

            # Protect up to 15 'full' reads (prioritizing 4-digit 'full') and
            # trim oldest non-full entries first so later partial/digits reads
            # cannot evict an earlier grammar-valid 'full' read.
            keep_full4 = full4_idx[-15:]
            rem_full = 15 - len(keep_full4)
            keep_full3 = full3_idx[-rem_full:] if rem_full > 0 else []
            keep = set(keep_full4) | set(keep_full3)

            rem_slots = 30 - len(keep)
            if rem_slots > 0:
                keep_other = other_idx[-rem_slots:]
                keep.update(keep_other)
                rem_slots -= len(keep_other)
            if rem_slots > 0:
                extra_full4 = [i for i in full4_idx if i not in keep][-rem_slots:]
                keep.update(extra_full4)
                rem_slots -= len(extra_full4)
            if rem_slots > 0:
                extra_full3 = [i for i in full3_idx if i not in keep][-rem_slots:]
                keep.update(extra_full3)

            self.plate_history = [
                item for idx, item in enumerate(self.plate_history) if idx in keep
            ]

        # When one or more grammar-valid ("full") reads exist in history,
        # rank competing full candidates directly instead of right-aligning
        # them with shorter partial/digits-only reads (which otherwise
        # shifts characters when a digit was dropped or chops off the
        # leading zone prefix once several digits-only votes accumulate).
        # Strictly prefer 4-digit "full" candidates over 3-digit "full"
        # candidates whenever any 4-digit "full" read exists in history.
        # Trailing-digit matches from partial/digits reads reinforce the
        # matching 4-digit full plate candidate.
        full4_scores = defaultdict(float)
        full3_scores = defaultdict(float)
        tail_counts = defaultdict(int)
        for r, conf, _ in self.plate_history:
            q = classify_plate_read(r)
            if q == "full":
                if len(r) >= 4 and r[-4:].isdigit():
                    full4_scores[r] += conf * 4.0
                else:
                    full3_scores[r] += conf * 2.0
            elif len(r) >= 4 and r[-4:].isdigit():
                tail_counts[r[-4:]] += 1

        if full4_scores:
            for fp in list(full4_scores.keys()):
                full4_scores[fp] += 0.5 * tail_counts.get(fp[-4:], 0)
            cleaned_consensus = clean_consensus_reading(
                max(full4_scores.items(), key=lambda x: x[1])[0]
            )
        elif full3_scores:
            cleaned_consensus = clean_consensus_reading(
                max(full3_scores.items(), key=lambda x: x[1])[0]
            )
        else:
            # Find max length of cleaned readings in history
            max_len = max(len(r) for r, _, _ in self.plate_history)

            # Votes are aligned from the RIGHT (registration digits are the
            # most stable zone).
            position_best = []    # best char per position, right to left
            position_total = []   # total vote weight per position
            for i in range(1, max_len + 1):
                char_weights = defaultdict(float)
                for r, conf, _ in self.plate_history:
                    if len(r) >= i:
                        char_weights[r[-i]] += conf
                if not char_weights:
                    break
                position_best.append(
                    max(char_weights.items(), key=lambda x: x[1])[0]
                )
                position_total.append(sum(char_weights.values()))

            strongest = position_total[0] if position_total else 0.0
            consensus_chars = []
            for ch, total in zip(position_best, position_total):
                if total < 0.25 * strongest:
                    break
                consensus_chars.append(ch)

            consensus = "".join(reversed(consensus_chars))
            cleaned_consensus = clean_consensus_reading(consensus)

        # Full, digits, and partial reads with digits confirm cleanly per
        # PLATE_MIN_VOTES_TO_CONFIRM and upgrade automatically as sharper reads arrive.
        # 0-digit partial reads always require at least 2 votes.
        tier = {"partial": 0, "digits": 1, "full": 2}
        in_q = classify_plate_read(plate_text)
        in_rank = (tier.get(in_q, 0), 1 if _is_4digit_full(plate_text, in_q) else 0)

        new_q = classify_plate_read(cleaned_consensus)
        new_rank = (tier.get(new_q, 0), 1 if _is_4digit_full(cleaned_consensus, new_q) else 0)

        has_digits = any(ch.isdigit() for ch in cleaned_consensus)
        cfg_min_votes = getattr(config, "PLATE_MIN_VOTES_TO_CONFIRM", 2)
        min_votes = (
            1
            if (
                new_q == "full"
                or (new_q == "digits" and confidence >= 0.25)
                or (has_digits and cfg_min_votes <= 1)
            )
            else (cfg_min_votes if has_digits else max(2, cfg_min_votes))
        )
        prev_rank = (-1, 0)
        if self.best_plate_text:
            prev_q0 = classify_plate_read(self.best_plate_text)
            prev_rank = (
                tier.get(prev_q0, 0),
                1 if _is_4digit_full(self.best_plate_text, prev_q0) else 0,
            )

        if not self.logged:
            # Never overwrite or log a lower-rank read over a stronger unconfirmed
            # candidate (e.g. unconfirmed 'digits' overwritten by high-conf 0-digit 'partial').
            if self.best_plate_text and new_rank < prev_rank:
                self.pending_consensus = None
                return False
            if len(self.plate_history) < min_votes:
                if new_rank > prev_rank and in_rank == new_rank:
                    self.best_confidence = confidence
                else:
                    self.best_confidence = max(self.best_confidence, confidence)
                self.best_plate_text = cleaned_consensus
                if plate_bbox:
                    self.plate_bbox = plate_bbox
                self.pending_consensus = None
                return False
            self.logged = True
            if new_rank > prev_rank and in_rank == new_rank:
                self.best_confidence = confidence
            else:
                self.best_confidence = max(self.best_confidence, confidence)
            self.best_plate_text = cleaned_consensus
            if plate_bbox:
                self.plate_bbox = plate_bbox
            self.pending_consensus = None
            return True

        # Already logged once. Never downgrade a grammar-valid "full" plate
        # back to "digits" or "partial", nor a 4-digit full plate to a 3-digit one.
        prev_q = classify_plate_read(self.best_plate_text or "")
        prev_rank = (
            tier.get(prev_q, 0),
            1 if _is_4digit_full(self.best_plate_text, prev_q) else 0,
        )
        if new_rank < prev_rank:
            self.pending_consensus = None
            return False

        if cleaned_consensus == self.best_plate_text:
            # Update confidence/bbox only when the incoming read is at least as
            # strong as the current best tier/completeness (never from rejected
            # lower-tier reads such as high-confidence digits-only reads).
            if in_rank >= prev_rank and (
                prev_q != "full" or clean_consensus_reading(plate_text) == self.best_plate_text
            ):
                self.best_confidence = max(self.best_confidence, confidence)
                if plate_bbox:
                    self.plate_bbox = plate_bbox
            self.pending_consensus = None
            return False

        # Allow a newly stabilized stronger tier (partial -> digits -> 3-digit
        # full -> 4-digit full) to upgrade a previously logged read immediately.
        if new_rank > prev_rank:
            self.best_plate_text = cleaned_consensus
            self.best_confidence = max(
                (
                    c
                    for r, c, _ in self.plate_history
                    if clean_consensus_reading(r) == cleaned_consensus
                ),
                default=confidence,
            )
            if plate_bbox:
                self.plate_bbox = plate_bbox
            self.pending_consensus = None
            return True

        if cleaned_consensus == self.pending_consensus:
            self.best_plate_text = cleaned_consensus
            self.best_confidence = max(
                (
                    c
                    for r, c, _ in self.plate_history
                    if clean_consensus_reading(r) == cleaned_consensus
                ),
                default=confidence,
            )
            if plate_bbox:
                self.plate_bbox = plate_bbox
            self.pending_consensus = None
            return True

        self.pending_consensus = cleaned_consensus
        return False

    def update_position(self, bbox: tuple):
        """Update the vehicle's last known position."""
        self.last_bbox = bbox
        self.frames_seen += 1

    @property
    def has_plate(self) -> bool:
        """Whether a plate has been successfully read."""
        return self.best_plate_text is not None

    @property
    def plate_quality(self) -> str:
        """
        Read-completeness label for the current consensus text:
        "full" (grammar-valid zonal plate), "digits" (registration
        digits solid, letters uncertain), or "partial". A label, not a
        gate — the vehicle is counted either way.
        """
        return classify_plate_read(self.best_plate_text or "")

    # ── Relative plate position caching ──────────────────────────
    # Once a vehicle's plate has been successfully read at high confidence,
    # we store where the plate sits relative to the vehicle bbox so we can
    # project it onto future frames without running the plate detector.

    def cache_relative_plate_pos(self, plate_bbox: tuple, vehicle_bbox: tuple):
        """Store plate position as fractions of the vehicle bbox dimensions."""
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vw = max(1, vx2 - vx1)
        vh = max(1, vy2 - vy1)
        px1, py1, px2, py2 = plate_bbox
        self._rel_plate = (
            (px1 - vx1) / vw,
            (py1 - vy1) / vh,
            (px2 - vx1) / vw,
            (py2 - vy1) / vh,
        )

    def project_plate_bbox(self, vehicle_bbox: tuple):
        """Return the cached plate bbox projected onto the current vehicle bbox, or None."""
        rel = getattr(self, "_rel_plate", None)
        if rel is None:
            return None
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vw = vx2 - vx1
        vh = vy2 - vy1
        return (
            int(vx1 + rel[0] * vw),
            int(vy1 + rel[1] * vh),
            int(vx1 + rel[2] * vw),
            int(vy1 + rel[3] * vh),
        )

