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

        # Find max length of cleaned readings in history
        max_len = max(len(r) for r, _, _ in self.plate_history)

        # Votes are aligned from the RIGHT (registration digits are the
        # most stable zone). Grammar-valid ("full") reads carry 2.5x
        # vote weight so one crisp read outvotes noisy partial reads.
        position_best = []    # best char per position, right to left
        position_total = []   # total vote weight per position
        for i in range(1, max_len + 1):
            char_weights = defaultdict(float)
            for r, conf, _ in self.plate_history:
                if len(r) >= i:
                    w = conf * (2.5 if classify_plate_read(r) == "full" else 1.0)
                    char_weights[r[-i]] += w
            if not char_weights:
                break
            position_best.append(
                max(char_weights.items(), key=lambda x: x[1])[0]
            )
            position_total.append(sum(char_weights.values()))

        # Trim weakly-supported leading positions: totals are
        # non-increasing right-to-left (every read votes its own length
        # of trailing positions), so a lone long garbage read otherwise
        # extends the consensus with its prefix ('80DHA0' turning
        # '4050' into '804050'). Keep positions carrying at least 25%
        # of the strongest position's weight.
        strongest = position_total[0] if position_total else 0.0
        consensus_chars = []
        for ch, total in zip(position_best, position_total):
            if total < 0.25 * strongest:
                break
            consensus_chars.append(ch)

        consensus = "".join(reversed(consensus_chars))

        # Normalize Devanagari numerals and strip punctuation/whitespace
        cleaned_consensus = clean_consensus_reading(consensus)

        self.best_confidence = max(self.best_confidence, confidence)
        if plate_bbox:
            self.plate_bbox = plate_bbox

        # Full, digits, and partial reads with digits confirm cleanly per
        # PLATE_MIN_VOTES_TO_CONFIRM and upgrade automatically as sharper reads arrive.
        new_q = classify_plate_read(cleaned_consensus)
        has_digits = any(ch.isdigit() for ch in cleaned_consensus)
        min_votes = (
            1
            if (
                new_q == "full"
                or (new_q == "digits" and confidence >= 0.25)
                or (has_digits and getattr(config, "PLATE_MIN_VOTES_TO_CONFIRM", 2) <= 1)
            )
            else getattr(config, "PLATE_MIN_VOTES_TO_CONFIRM", 2)
        )
        if len(self.plate_history) < min_votes:
            self.best_plate_text = cleaned_consensus
            self.pending_consensus = None
            return False

        if not self.logged:
            self.logged = True
            self.best_plate_text = cleaned_consensus
            self.pending_consensus = None
            return True

        # Already logged once. A single new vote that disagrees with the
        # stored reading is often just noise from a fresh OCR angle, not
        # a genuine correction — only accept the change once the same
        # new value shows up on two consecutive votes.
        if cleaned_consensus == self.best_plate_text:
            self.pending_consensus = None
            return False

        # Allow a newly stabilized stronger tier (partial -> digits -> full)
        # to upgrade a previously logged read immediately.
        prev_q = classify_plate_read(self.best_plate_text or "")
        tier = {"partial": 0, "digits": 1, "full": 2}
        if tier.get(new_q, 0) > tier.get(prev_q, 0):
            self.best_plate_text = cleaned_consensus
            self.pending_consensus = None
            return True

        if cleaned_consensus == self.pending_consensus:
            self.best_plate_text = cleaned_consensus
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

