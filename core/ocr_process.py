"""
Plate-detection + OCR child process.

Runs in its own interpreter (own GIL, own CUDA context), so EasyOCR's
heavy CPU-side work — doubled by the Nepali Devanagari recognizer —
can't steal cycles from the frame loop. The parent sends vehicle-ROI
crops over an input queue and drains recognized plates from an output
queue (see ANPRPipeline._apply_ocr_results).

Protocol:
    in_q   : (track_id, proc_crop, hires_crop, vehicle_bbox, other_bboxes)
             or None to shut down.
    out_q  : ("ready", None) once models are loaded, then
             ("plate", (track_id, text, conf, plate_bbox, vehicle_bbox))

Diagnostics: a stage-funnel counter summary is logged every
config.OCR_STATS_EVERY_N_JOBS jobs, so a dead pipeline is attributable
to a stage (no candidates vs. OCR rejection) from the log alone. With
config.DIAGNOSTIC_MODE, every OCR'd plate crop (accepted and rejected)
is saved to config.DIAG_CROPS_DIR, plus a capped sample of vehicle ROIs
where plate detection found nothing.
"""

import logging
import os
import queue
import sys
from collections import defaultdict


def _bbox_contains(bbox, x: float, y: float) -> bool:
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


class _StageStats:
    """Counters for the plate-work funnel, logged periodically."""

    FIELDS = (
        "jobs", "roi_too_small", "no_candidates", "all_neighbor_owned",
        "ocr_attempted", "ocr_rejected", "accepted",
    )

    def __init__(self, logger, every_n: int):
        self.logger = logger
        self.every_n = max(1, every_n)
        self.counts = dict.fromkeys(self.FIELDS, 0)

    def bump(self, field: str):
        self.counts[field] += 1
        if field == "jobs" and self.counts["jobs"] % self.every_n == 0:
            self.log_summary()

    def log_summary(self):
        c = self.counts
        self.logger.info(
            "Plate funnel: %d jobs → %d no-candidates, %d roi-too-small, "
            "%d neighbor-owned → %d OCR attempts → %d rejected, %d ACCEPTED",
            c["jobs"], c["no_candidates"], c["roi_too_small"],
            c["all_neighbor_owned"], c["ocr_attempted"],
            c["ocr_rejected"], c["accepted"],
        )


def plate_ocr_process_main(
    in_q,
    out_q,
    log_level: int = logging.INFO,
    shared_plate_conf=None,
    shared_ocr_conf=None,
):
    """Entry point for the OCR child process."""
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s │ %(name)-25s │ %(levelname)-7s │ %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("easyocr").setLevel(logging.WARNING)
    logger = logging.getLogger("ocr_process")

    import cv2

    import config
    from core.ml_engine import (
        MLCalibrator,
        MLSampleRecorder,
        configure_full_hardware,
        extract_crop_features,
    )
    from detectors.plate_detector import PlateDetector

    configure_full_hardware()
    ml_recorder = MLSampleRecorder()
    ml_calibrator = MLCalibrator()
    plate_detector = PlateDetector()

    # "fast" = recognition-only EasyOCR + plate-grammar snapping
    # (~5-8x faster per read); "easyocr" = legacy full readtext path.
    engine = getattr(config, "OCR_ENGINE", "fast")
    if engine == "fast":
        from ocr.fast_plate_ocr import FastPlateReader
        plate_reader = FastPlateReader()
    else:
        from ocr.plate_reader import PlateReader
        plate_reader = PlateReader()

    stats = _StageStats(logger, getattr(config, "OCR_STATS_EVERY_N_JOBS", 200))

    diag = getattr(config, "DIAGNOSTIC_MODE", False)
    diag_dir = getattr(config, "DIAG_CROPS_DIR", "debug_crops")
    empty_roi_cap = getattr(config, "DIAG_MAX_EMPTY_ROIS_PER_TRACK", 3)
    empty_roi_dumps = defaultdict(int)
    if diag:
        os.makedirs(diag_dir, exist_ok=True)
        logger.info(f"DIAGNOSTIC MODE: saving plate crops to {diag_dir}")

    def _dump(img, name):
        try:
            cv2.imwrite(os.path.join(diag_dir, name), img)
        except Exception as e:
            logger.warning(f"Failed to save diagnostic crop {name}: {e}")

    out_q.put(("ready", None))
    logger.info("OCR process ready.")

    def _apply_cfg(cfg):
        cfg = cfg or {}
        if "plate_conf" in cfg and cfg["plate_conf"] is not None:
            plate_detector.confidence = float(cfg["plate_conf"])
        if "ocr_conf" in cfg and cfg["ocr_conf"] is not None:
            plate_reader.conf_threshold = float(cfg["ocr_conf"])

    stop_requested = False
    while not stop_requested:
        first = in_q.get()
        if first is None:
            break
        if isinstance(first, tuple) and len(first) == 2 and first[0] == "__config__":
            _apply_cfg(first[1])
            continue

        raw_batch = [first]
        while len(raw_batch) < 8:
            try:
                nxt = in_q.get_nowait()
            except queue.Empty:
                break
            if nxt is None:
                stop_requested = True
                break
            if isinstance(nxt, tuple) and len(nxt) == 2 and nxt[0] == "__config__":
                _apply_cfg(nxt[1])
                continue
            raw_batch.append(nxt)

        if shared_plate_conf is not None:
            plate_detector.confidence = float(shared_plate_conf.value)
        if shared_ocr_conf is not None:
            plate_reader.conf_threshold = float(shared_ocr_conf.value)

        prepared = []
        det_imgs = []
        for item in raw_batch:
            track_id, proc_info, hires_crop, vehicle_bbox, other_bboxes = item[:5]
            session_seq = item[5] if len(item) > 5 else 0
            stats.bump("jobs")
            job_no = stats.counts["jobs"]
            if isinstance(proc_info, tuple):
                cw, ch = proc_info
            elif proc_info is not None:
                ch, cw = proc_info.shape[:2]
            else:
                cw = ch = 0

            if cw < 20 or ch < 20:
                stats.bump("roi_too_small")
                continue

            det_img = (
                hires_crop
                if (hires_crop is not None and hires_crop.size > 0)
                else proc_info
            )
            if det_img is None or not hasattr(det_img, "shape") or det_img.size == 0:
                stats.bump("roi_too_small")
                continue

            prepared.append((track_id, cw, ch, det_img, vehicle_bbox, other_bboxes, job_no, session_seq))
            det_imgs.append(det_img)

        if not det_imgs:
            continue

        batch_candidates = plate_detector.detect_in_crops_batch(det_imgs)

        for (track_id, cw, ch, det_img, vehicle_bbox, other_bboxes, job_no, session_seq), candidates in zip(
            prepared, batch_candidates
        ):
            try:
                dh, dw = det_img.shape[:2]
                if not candidates:
                    stats.bump("no_candidates")
                    logger.debug(
                        f"track {track_id}: no plate candidates in "
                        f"{dw}x{dh} vehicle ROI"
                    )
                    if diag and empty_roi_dumps[track_id] < empty_roi_cap:
                        empty_roi_dumps[track_id] += 1
                        _dump(det_img, f"t{track_id}_j{job_no}_roi_nocand.png")
                    continue

                logger.debug(
                    f"track {track_id}: {len(candidates)} plate candidate(s), "
                    f"conf={[f'{c.confidence:.2f}' for c in candidates]}"
                )

                vx1, vy1 = vehicle_bbox[0], vehicle_bbox[1]
                inv_sx = cw / max(1, dw)
                inv_sy = ch / max(1, dh)

                valid_cands = []
                for c in candidates:
                    fb = (
                        int(c.bbox[0] * inv_sx) + vx1,
                        int(c.bbox[1] * inv_sy) + vy1,
                        int(c.bbox[2] * inv_sx) + vx1,
                        int(c.bbox[3] * inv_sy) + vy1,
                    )
                    cx, cy = (fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2
                    if not _bbox_contains(vehicle_bbox, cx, cy) and any(
                        _bbox_contains(ob, cx, cy) for ob in other_bboxes
                    ):
                        continue
                    valid_cands.append((c, fb))
                    if len(valid_cands) >= 2:
                        break

                if len(valid_cands) == 2 and valid_cands[1][0].confidence < 0.35:
                    valid_cands = [valid_cands[0]]

                if not valid_cands:
                    stats.bump("all_neighbor_owned")
                    logger.debug(
                        f"track {track_id}: all candidates rejected as "
                        "neighbor-owned"
                    )
                    continue

                if job_no % 50 == 0:
                    ml_calibrator.reload_if_updated()

                accepted_result = None
                for cand_idx, (cand, plate_bbox) in enumerate(valid_cands):
                    ocr_crop = cand.crop
                    stats.bump("ocr_attempted")
                    feats = extract_crop_features(ocr_crop, det_conf=cand.confidence)
                    ml_prob = ml_calibrator.score(feats)
                    allow_heavy = (
                        cand_idx == 0
                        and (ml_prob is None or ml_prob >= max(0.22, ml_calibrator.threshold * 0.50))
                    )

                    try:
                        ocr_result = plate_reader.read(
                            ocr_crop, det_conf=cand.confidence, allow_heavy=allow_heavy
                        )
                    except TypeError:
                        try:
                            ocr_result = plate_reader.read(ocr_crop, det_conf=cand.confidence)
                        except TypeError:
                            ocr_result = plate_reader.read(ocr_crop)

                    if ocr_result is None:
                        stats.bump("ocr_rejected")
                        if job_no % 3 == 0:
                            ml_recorder.record_ocr_sample(feats, label=0, quality="rej", plate_text="")
                        logger.debug(
                            f"track {track_id}: OCR rejected "
                            f"{ocr_crop.shape[1]}x{ocr_crop.shape[0]} plate crop "
                            f"(det conf {cand.confidence:.2f})"
                        )
                        if diag:
                            _dump(ocr_crop, f"t{track_id}_j{job_no}_rej.png")
                        continue

                    accepted_result = (cand, plate_bbox, ocr_crop, feats, ml_prob, ocr_result)
                    break

                if accepted_result is None:
                    continue

                cand, plate_bbox, ocr_crop, feats, ml_prob, ocr_result = accepted_result
                plate_text, confidence = ocr_result
                if ml_prob is not None:
                    confidence = round(min(1.0, 0.75 * confidence + 0.25 * ml_prob), 4)

                from ocr.fast_plate_ocr import classify_plate_read
                q_label = classify_plate_read(plate_text)
                if q_label in ("full", "digits"):
                    ml_recorder.record_ocr_sample(feats, label=1, quality=q_label, plate_text=plate_text)
                if q_label == "full":
                    ml_recorder.record_yolo_pseudo_label(det_img, cand.bbox, plate_text)

                stats.bump("accepted")
                logger.debug(
                    f"track {track_id}: OCR accepted '{plate_text}' "
                    f"conf={confidence:.2f}"
                )
                if diag:
                    safe = "".join(ch for ch in plate_text if ch.isalnum())
                    _dump(ocr_crop, f"t{track_id}_j{job_no}_ok_{safe}_{confidence:.2f}.png")
                ok_jpg, jpg_buf = cv2.imencode(
                    ".jpg", ocr_crop, [cv2.IMWRITE_JPEG_QUALITY, 85]
                )
                crop_jpeg = jpg_buf.tobytes() if ok_jpg else None
                out_q.put(
                    ("plate", (track_id, plate_text, confidence, plate_bbox, vehicle_bbox, crop_jpeg, session_seq))
                )
            except Exception as e:
                logger.warning(f"Plate work failed for track {track_id}: {e}")

    stats.log_summary()
    logger.info("OCR process shutting down.")
