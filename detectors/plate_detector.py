"""
License Plate Detector — YOLO-based with contour fallback.

Primary: Uses a custom-trained YOLO model for plate detection.
Fallback: If no YOLO plate model is available, uses OpenCV contour-based
          heuristics to locate rectangular plate-like regions.
"""

import logging
import os
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

import config
from utils.device import resolve_device

logger = logging.getLogger(__name__)


@dataclass
class PlateDetection:
    """A detected license plate region."""
    bbox: tuple          # (x1, y1, x2, y2) in FRAME coordinates
    confidence: float
    crop: np.ndarray     # Cropped plate image for OCR


def _pad_bbox(x1: int, y1: int, x2: int, y2: int,
              frame_w: int, frame_h: int) -> tuple:
    """
    Expand a plate bbox by PLATE_BBOX_PAD per side, clamped to the
    frame. YOLO's tight boxes clip the leading zone letters off real
    plates; OCR's ink-tightening re-trims any extra margin, so padding
    costs nothing on well-boxed plates.
    """
    pad = getattr(config, "PLATE_BBOX_PAD", 0.0)
    if pad <= 0:
        return x1, y1, x2, y2
    dx = int((x2 - x1) * pad)
    dy = int((y2 - y1) * pad)
    return (
        max(0, x1 - dx), max(0, y1 - dy),
        min(frame_w, x2 + dx), min(frame_h, y2 + dy),
    )


class PlateDetector:
    """
    Detects license plates within a vehicle's bounding box region.

    Attempts YOLO-based detection first. Falls back to contour-based
    detection if no YOLO plate model is available.
    """

    def __init__(
        self,
        model_path: str = config.PLATE_MODEL_PATH,
        confidence: float = config.PLATE_CONFIDENCE,
    ):
        """
        Initialize the plate detector.

        Args:
            model_path: Path to trained YOLO plate detection model.
            confidence: Minimum confidence for plate detections.
        """
        self.confidence = confidence
        self.model = None
        self.use_yolo = False
        self.device = "cpu"
        self.half = False

        # Try to load YOLO plate model
        if os.path.exists(model_path):
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                self.device = resolve_device("PlateDetector")
                self.model.to(self.device)
                self.half = self.device == "cuda" and getattr(config, "USE_FP16_ON_GPU", False)
                self.model(
                    np.zeros((128, 256, 3), dtype=np.uint8),
                    conf=self.confidence,
                    device=self.device,
                    quantize=16 if self.half else None,
                    verbose=False,
                )
                self.use_yolo = True
                logger.info(f"Plate detection YOLO model loaded: {model_path}")
            except Exception as e:
                logger.warning(
                    f"Failed to load plate YOLO model: {e}. "
                    "Falling back to contour-based detection."
                )
        else:
            logger.info(
                f"No plate model found at '{model_path}'. "
                "Using contour-based fallback for plate detection."
            )

    def detect_in_roi(
        self,
        frame: np.ndarray,
        vehicle_bbox: tuple,
    ) -> list[PlateDetection]:
        """
        Detect candidate license plates within a vehicle's bounding box.

        Args:
            frame: Full BGR frame.
            vehicle_bbox: (x1, y1, x2, y2) of the vehicle in frame coords.

        Returns:
            List of PlateDetection candidates, sorted by score.
        """
        vx1, vy1, vx2, vy2 = [int(v) for v in vehicle_bbox]
        h, w = frame.shape[:2]

        # Clamp to frame boundaries
        vx1 = max(0, vx1)
        vy1 = max(0, vy1)
        vx2 = min(w, vx2)
        vy2 = min(h, vy2)

        if vx2 - vx1 < 20 or vy2 - vy1 < 20:
            return []

        vehicle_crop = frame[vy1:vy2, vx1:vx2]

        if self.use_yolo:
            return self._detect_yolo(frame, vehicle_crop, vx1, vy1)
        else:
            return self._detect_contour(frame, vehicle_crop, vx1, vy1)

    # ── Batched detection (multiple vehicles in one YOLO call) ──────

    def detect_in_rois_batch(
        self,
        frame: np.ndarray,
        vehicle_bboxes: List[tuple],
    ) -> List[List[PlateDetection]]:
        """
        Batch-detect plates for multiple vehicle bounding boxes in a
        single YOLO inference call.

        Falls back to sequential per-vehicle calls for the contour path
        or when the batch is empty.

        Args:
            frame: Full BGR frame.
            vehicle_bboxes: List of (x1, y1, x2, y2) vehicle boxes.

        Returns:
            List of PlateDetection lists, one per input vehicle bbox
            (same order).
        """
        if not vehicle_bboxes:
            return []

        # Contour path doesn't benefit from batching — just loop.
        if not self.use_yolo:
            return [self.detect_in_roi(frame, bbox) for bbox in vehicle_bboxes]

        h, w = frame.shape[:2]
        crops = []
        offsets = []       # (offset_x, offset_y) per valid crop
        idx_map = []       # Maps each crop position back to the bbox index

        for i, bbox in enumerate(vehicle_bboxes):
            vx1, vy1, vx2, vy2 = [int(v) for v in bbox]
            vx1 = max(0, vx1)
            vy1 = max(0, vy1)
            vx2 = min(w, vx2)
            vy2 = min(h, vy2)
            if vx2 - vx1 < 20 or vy2 - vy1 < 20:
                continue
            crops.append(frame[vy1:vy2, vx1:vx2])
            offsets.append((vx1, vy1))
            idx_map.append(i)

        # Prepare result list (one entry per input bbox).
        results: List[List[PlateDetection]] = [[] for _ in vehicle_bboxes]

        if not crops:
            return results

        try:
            yolo_results = self.model(
                crops,
                conf=self.confidence,
                device=self.device,
                quantize=16 if self.half else None,
                verbose=False,
            )

            for j, res in enumerate(yolo_results):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                ox, oy = offsets[j]
                bbox_idx = idx_map[j]
                for k in range(len(res.boxes)):
                    b = res.boxes.xyxy[k].cpu().numpy().astype(int)
                    conf = float(res.boxes.conf[k].cpu().numpy())
                    px1, py1, px2, py2 = _pad_bbox(
                        b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy,
                        w, h,
                    )
                    plate_crop = frame[py1:py2, px1:px2]
                    if plate_crop.size > 0:
                        results[bbox_idx].append(PlateDetection(
                            bbox=(px1, py1, px2, py2),
                            confidence=conf,
                            crop=plate_crop,
                        ))
                # Sort by confidence descending for this vehicle.
                results[bbox_idx].sort(key=lambda d: d.confidence, reverse=True)

        except Exception as e:
            logger.debug(f"Batched YOLO plate detection failed: {e}")

        return results

    def detect_in_crops_batch(
        self,
        crops: List[np.ndarray],
    ) -> List[List[PlateDetection]]:
        """
        Batch-detect plates across already-sliced vehicle ROI crops in a
        single YOLO inference call. Returned bboxes are in each crop's
        local pixel coordinates.
        """
        if not crops:
            return []

        if not self.use_yolo:
            return [
                self.detect_in_roi(crop, (0, 0, crop.shape[1], crop.shape[0]))
                for crop in crops
            ]

        results: List[List[PlateDetection]] = [[] for _ in crops]
        valid_crops = []
        idx_map = []
        for i, crop in enumerate(crops):
            if crop is not None and crop.size > 0 and crop.shape[0] >= 20 and crop.shape[1] >= 20:
                valid_crops.append(crop)
                idx_map.append(i)

        if not valid_crops:
            return results

        try:
            yolo_results = self.model(
                valid_crops,
                conf=self.confidence,
                device=self.device,
                quantize=16 if self.half else None,
                verbose=False,
            )
            for j, res in enumerate(yolo_results):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                crop = valid_crops[j]
                ch, cw = crop.shape[:2]
                orig_idx = idx_map[j]
                for k in range(len(res.boxes)):
                    b = res.boxes.xyxy[k].cpu().numpy().astype(int)
                    conf = float(res.boxes.conf[k].cpu().numpy())
                    px1, py1, px2, py2 = _pad_bbox(b[0], b[1], b[2], b[3], cw, ch)
                    plate_crop = crop[py1:py2, px1:px2]
                    if plate_crop.size > 0:
                        results[orig_idx].append(
                            PlateDetection(
                                bbox=(px1, py1, px2, py2),
                                confidence=conf,
                                crop=plate_crop,
                            )
                        )
                results[orig_idx].sort(key=lambda d: d.confidence, reverse=True)
        except Exception as e:
            logger.debug(f"Batched crop YOLO plate detection failed: {e}")

        return results

    def _detect_yolo(
        self,
        frame: np.ndarray,
        vehicle_crop: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> list[PlateDetection]:
        """Detect plate using YOLO model within vehicle crop."""
        detections = []
        try:
            results = self.model(
                vehicle_crop,
                conf=self.confidence,
                device=self.device,
                quantize=16 if self.half else None,
                verbose=False,
            )

            if not results or len(results) == 0:
                return []

            result = results[0]
            if result.boxes is None or len(result.boxes) == 0:
                return []

            boxes = result.boxes
            fh, fw = frame.shape[:2]
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().astype(int)
                conf = float(boxes.conf[i].cpu().numpy())

                # Convert crop-relative coords to frame coords, padded
                px1, py1, px2, py2 = _pad_bbox(
                    bbox[0] + offset_x, bbox[1] + offset_y,
                    bbox[2] + offset_x, bbox[3] + offset_y,
                    fw, fh,
                )

                plate_crop = frame[py1:py2, px1:px2]

                if plate_crop.size > 0:
                    detections.append(PlateDetection(
                        bbox=(px1, py1, px2, py2),
                        confidence=conf,
                        crop=plate_crop,
                    ))

            # Sort by confidence descending
            detections = sorted(detections, key=lambda x: x.confidence, reverse=True)
            logger.debug(
                f"YOLO plate detection: {len(detections)} candidate(s) in "
                f"{vehicle_crop.shape[1]}x{vehicle_crop.shape[0]} ROI "
                f"(conf >= {self.confidence})"
            )
            return detections

        except Exception as e:
            logger.warning(f"YOLO plate detection failed: {e}")
            return []

    def _detect_contour(
        self,
        frame: np.ndarray,
        vehicle_crop: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> list[PlateDetection]:
        """
        Fallback: detect plate-like rectangles using contour analysis.

        Uses multiple strategies (edge-based + morphological) and scans
        both the lower portion and full vehicle crop to maximize recall.
        Works on low-resolution video by upscaling small crops.
        """
        detections = []
        seen_bboxes = set()

        try:
            orig_crop_h, orig_crop_w = vehicle_crop.shape[:2]
            vehicle_area = orig_crop_h * orig_crop_w

            # Always upscale the vehicle crop 3.0x for detailed contour analysis
            scale = 3.0
            work_crop = cv2.resize(
                vehicle_crop, None,
                fx=scale, fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )
            crop_h, crop_w = work_crop.shape[:2]

            # Max plate area: 35% of vehicle crop (plates are small)
            max_plate_area = vehicle_area * 0.35

            # Try two search regions: lower 50%, then full crop
            search_regions = [
                (int(crop_h * 0.3), crop_h, "lower"),
                (0, crop_h, "full"),
            ]

            all_candidates = []

            for region_start, region_end, region_name in search_regions:
                region = work_crop[region_start:region_end, :]
                if region.size == 0:
                    continue

                # Try multiple detection strategies
                all_candidates.extend(
                    self._edge_contours(region, region_start, scale)
                )
                all_candidates.extend(
                    self._morph_contours(region, region_start, scale)
                )

            # Sort candidates by score descending
            all_candidates = sorted(all_candidates, key=lambda x: x[4], reverse=True)

            for (x, y, w, h, score) in all_candidates:
                # Convert back to original scale + frame coords
                ox = int(x / scale) + offset_x
                oy = int(y / scale) + offset_y
                ow = max(int(w / scale), 1)
                oh = max(int(h / scale), 1)

                bbox_key = (ox, oy, ow, oh)
                if bbox_key in seen_bboxes:
                    continue
                seen_bboxes.add(bbox_key)

                # Reject if plate is too large relative to vehicle
                plate_area = ow * oh
                if plate_area > max_plate_area:
                    continue

                px1 = max(0, ox)
                py1 = max(0, oy)
                px2 = min(frame.shape[1], ox + ow)
                py2 = min(frame.shape[0], oy + oh)

                plate_crop = frame[py1:py2, px1:px2]

                if plate_crop.size > 0:
                    detections.append(PlateDetection(
                        bbox=(px1, py1, px2, py2),
                        confidence=score,
                        crop=plate_crop,
                    ))

            logger.debug(
                f"Contour plate detection: {len(all_candidates)} raw "
                f"candidate(s), {len(detections)} kept after area/dedup "
                f"filters in {orig_crop_w}x{orig_crop_h} ROI"
            )
            # Limit to top 5 candidates
            return detections[:5]

        except Exception as e:
            logger.warning(f"Contour plate detection failed: {e}")
            return []

    def _edge_contours(
        self, region: np.ndarray, y_offset: int, scale: float
    ) -> list:
        """Edge-based contour detection (Canny)."""
        candidates = []
        try:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            gray = cv2.bilateralFilter(gray, 11, 17, 17)
            edges = cv2.Canny(gray, 20, 150)

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            edges = cv2.dilate(edges, kernel, iterations=2)

            contours, _ = cv2.findContours(
                edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:
                result = self._evaluate_contour(contour, y_offset)
                if result:
                    candidates.append(result)
        except Exception:
            pass
        return candidates

    def _morph_contours(
        self, region: np.ndarray, y_offset: int, scale: float
    ) -> list:
        """Morphological contour detection (threshold + close)."""
        candidates = []
        try:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

            # CLAHE for contrast enhancement
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)

            # Adaptive threshold
            binary = cv2.adaptiveThreshold(
                enhanced, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 15, 5,
            )

            # Morphological close to merge plate characters into a blob
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 5))
            closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(
                closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:
                result = self._evaluate_contour(contour, y_offset)
                if result:
                    candidates.append(result)
        except Exception:
            pass
        return candidates

    def _evaluate_contour(
        self, contour, y_offset: int
    ) -> Optional[tuple]:
        """
        Evaluate if a contour looks like a license plate.

        Returns (x, y, w, h, score) or None.
        """
        area = cv2.contourArea(contour)
        if area < 100:  # Very permissive for low-res
            return None

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * peri, True)

        if len(approx) < 4 or len(approx) > 12:
            return None

        x, y, w, h = cv2.boundingRect(approx)

        if h == 0 or w == 0:
            return None

        aspect_ratio = w / h

        # Plate aspect ratio: 1.2 to 7.0 — the low end admits two-line
        # Nepali plates (~1.5-2.5, near-square when tightly cropped);
        # the high end covers single-line Euro-style plates.
        # Minimum size: w >= 20px, h >= 8px (after potential upscaling)
        # Maximum area: 30000px^2 in the 3x-upscaled space (~58x58px at
        # original scale). The previous 8000 cap (~30x30px original)
        # rejected every close vehicle's plate outright.
        if 1.2 <= aspect_ratio <= 7.0 and w >= 20 and h >= 8 and area < 30000:
            # Score: prefer medium-sized, rectangular shapes with plate-like AR
            rect_score = area / (w * h)  # How rectangular (0 to 1)
            # Penalize very large detections (likely not plates)
            size_score = min(area / 1500.0, 1.0) * (1.0 - min(area / 30000.0, 0.5))
            # Two plate shapes exist: two-line Nepali (~2.0) and
            # single-line (~4.0-4.5). Score by distance to the NEAREST
            # peak so neither format is penalized.
            ar_score = max(
                1.0 - min(abs(aspect_ratio - 2.0) / 1.5, 1.0),
                1.0 - min(abs(aspect_ratio - 4.0) / 3.0, 1.0),
            )
            score = rect_score * 0.3 + size_score * 0.3 + ar_score * 0.4

            return (x, y + y_offset, w, h, score)

        return None
