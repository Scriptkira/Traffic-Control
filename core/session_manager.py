"""
Live ANPR Session Manager — orchestrates video/camera/RTSP ingestion,
real-time pipeline execution, MJPEG streaming, recording, and DB logging.
"""

import logging
import os
import queue
import threading
import time
import uuid
from datetime import datetime
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import torch

import config
from core.database import PlateDatabase
from core.pipeline import ANPRPipeline
from utils.video_io import FramePrefetcher, VideoCapture, VideoWriter

logger = logging.getLogger(__name__)


class SessionManager:
    """Thread-safe controller for live ANPR sessions."""

    def __init__(self, db: Optional[PlateDatabase] = None):
        os.makedirs(config.DATA_DIR, exist_ok=True)
        os.makedirs(config.SNAPSHOTS_DIR, exist_ok=True)
        os.makedirs(config.RECORDINGS_DIR, exist_ok=True)
        os.makedirs(config.UPLOADS_DIR, exist_ok=True)

        self.db = db or PlateDatabase()
        self._lock = threading.RLock()
        self._frame_cond = threading.Condition()

        self._pipeline: Optional[ANPRPipeline] = None
        self._model_status = "loading"  # loading | ready | error
        self._model_error: Optional[str] = None
        self._model_ready_event = threading.Event()

        # Session state
        self._status = "idle"  # idle | starting | running | paused | reconnecting | error
        self._error_message: Optional[str] = None
        self._session_id: str = ""
        self._source_type: str = "file"
        self._source_raw: str = ""
        self._source_name: str = ""
        self._camera_id: str = config.CAMERA_ID
        self._loop: bool = False
        self._ocr_enabled: bool = True
        self._perf_mode: str = getattr(config, "PERF_MODE", "auto")
        self._effective_stride: int = 1

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()  # set = paused
        self._worker_thread: Optional[threading.Thread] = None
        self._shutdown_flag: bool = False

        # Telemetry
        self._fps: float = 0.0
        self._frames_processed: int = 0
        self._total_frames: int = 0
        self._resolution: str = ""
        self._is_live_stream: bool = False
        self._started_at: Optional[float] = None
        self._recent_plates: List[Dict] = []

        # Recording
        self._recording_enabled: bool = False
        self._video_writer: Optional[VideoWriter] = None
        self._recording_file: Optional[str] = None
        self._writer_size: Optional[tuple] = None
        self._writer_fps: float = config.DEFAULT_FPS

        # MJPEG frame buffer & async JPEG encoder thread (keeps frame loop 60-120 FPS)
        self._latest_frame_bgr: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._active_stream_clients: int = 0
        self._osd_sec: int = -1
        self._osd_time_str: str = ""
        self._stream_pending_bgr: Optional[np.ndarray] = None
        self._stream_lock = threading.Lock()
        self._stream_event = threading.Event()
        self._idle_jpeg: bytes = self._build_standby_frame(
            "NO ACTIVE VIDEO FEED",
            "Select a camera stream, webcam, or video file to begin monitoring.",
        )

        # WebSocket subscribers: list of (loop, asyncio.Queue)
        self._ws_subscribers: List[tuple] = []
        self._ws_lock = threading.Lock()

        # GPU info
        self.gpu_available = torch.cuda.is_available()
        self.gpu_name = (
            torch.cuda.get_device_name(0) if self.gpu_available else "CPU Only"
        )

        # Start async MJPEG encoder + background model warmup
        self._stream_thread = threading.Thread(
            target=self._stream_encode_worker, daemon=True
        )
        self._stream_thread.start()
        self._warmup_thread = threading.Thread(
            target=self._init_pipeline_worker, daemon=True
        )
        self._warmup_thread.start()

    # ── Model Initialization ────────────────────────────────────────

    def _init_pipeline_worker(self):
        try:
            logger.info("Background model warmup started...")
            pipe = ANPRPipeline(
                no_ocr=False,
                include_log_panel=False,
                on_plate_event=self._handle_plate_event,
            )
            with self._lock:
                self._pipeline = pipe
                self._model_status = "ready"
                pipe.no_ocr = not self._ocr_enabled
            self._model_ready_event.set()
            logger.info("AI pipeline models ready.")
            self._broadcast_event({"type": "state", "data": self.get_state()})
        except Exception as e:
            logger.exception(f"Pipeline warmup failed: {e}")
            with self._lock:
                self._model_status = "error"
                self._model_error = str(e)
            self._model_ready_event.set()
            self._broadcast_event({"type": "state", "data": self.get_state()})

    def _handle_plate_event(self, event: Dict):
        """Persist encrypted plate + thumbnail and notify live UI clients."""
        snapshot_file = None
        crop_jpeg = event.pop("crop_jpeg", None)
        if crop_jpeg:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            safe_plate = "".join(c for c in event["plate_text"] if c.isalnum()) or "plate"
            fname = f"{self._session_id[:8]}_t{event['track_id']}_{safe_plate}_{ts}.jpg.enc"
            try:
                self.db.save_snapshot(fname, crop_jpeg, "image/jpeg")
                snapshot_file = fname
            except Exception as e:
                logger.warning(f"Failed to save encrypted plate snapshot: {e}")

        row = self.db.upsert_detection(
            session_id=self._session_id or "default",
            camera_id=event["camera_id"],
            source_name=self._source_name or "unknown",
            track_id=event["track_id"],
            vehicle_class=event.get("vehicle_class", "Vehicle"),
            plate_text=event["plate_text"],
            quality=event["quality"],
            confidence=event["confidence"],
            snapshot_file=snapshot_file,
        )
        bolo_reason = self.db.match_watchlist(event["plate_text"])
        row["watchlist_hit"] = bolo_reason is not None
        row["watchlist_reason"] = bolo_reason or ""
        if bolo_reason:
            self.db.log_audit(
                event["camera_id"],
                "BOLO_WATCHLIST_HIT",
                f"Plate {event['plate_text']} matched watchlist ({bolo_reason})",
            )

        with self._lock:
            self._recent_plates = [
                r for r in self._recent_plates if r["id"] != row["id"]
            ]
            self._recent_plates.insert(0, row)
            self._recent_plates = self._recent_plates[:50]

        self._broadcast_event({"type": "plate", "data": row})

    def read_snapshot_bytes(self, filename: str) -> Optional[tuple]:
        """Return (raw_bytes, media_type) from MongoDB or encrypted disk store."""
        safe = os.path.basename(filename)
        if not safe or safe != filename:
            return None
        res = self.db.read_snapshot(safe)
        if res is not None:
            return res
        fpath = os.path.join(config.SNAPSHOTS_DIR, safe)
        if not os.path.isfile(fpath):
            return None
        with open(fpath, "rb") as f:
            raw = f.read()
        try:
            raw = self.db.cipher.decrypt_bytes(raw)
        except Exception:
            pass
        mime = "image/png" if ".png" in safe.lower() else "image/jpeg"
        return raw, mime

    # ── Session Lifecycle ───────────────────────────────────────────

    def start_session(
        self,
        source_type: str,
        source: str,
        camera_id: str = config.CAMERA_ID,
        loop: bool = False,
        record: bool = False,
    ) -> Dict:
        """Start processing a new video file, webcam, or RTSP stream."""
        # Wait if models are still loading
        if not self._model_ready_event.is_set():
            with self._lock:
                self._status = "starting"
                self._error_message = None
            self._broadcast_event({"type": "state", "data": self.get_state()})
            self._model_ready_event.wait(timeout=300)

        if self._model_status != "ready" or self._pipeline is None:
            raise RuntimeError(
                f"AI models failed to load: {self._model_error or 'unknown error'}"
            )

        # Stop any currently running session first
        self.stop_session()

        resolved_source = self._resolve_source(source_type, source)
        source_name = (
            f"Webcam {resolved_source}"
            if source_type == "webcam"
            else (
                str(source)
                if source_type == "rtsp"
                else os.path.basename(str(resolved_source))
            )
        )

        with self._lock:
            self._session_id = uuid.uuid4().hex[:12]
            self._source_type = source_type
            self._source_raw = str(source)
            self._source_name = source_name
            self._camera_id = (camera_id or config.CAMERA_ID).strip() or config.CAMERA_ID
            self._loop = bool(loop)
            self._recording_enabled = bool(record)
            self._status = "starting"
            self._error_message = None
            self._fps = 0.0
            self._frames_processed = 0
            self._total_frames = 0
            self._resolution = ""
            self._is_live_stream = source_type in ("webcam", "rtsp")
            self._started_at = time.time()
            self._recent_plates = []
            self._stop_event.clear()
            self._pause_event.clear()
            self._pipeline.reset_session(camera_id=self._camera_id)

        self._publish_standby(
            "CONNECTING...",
            f"Opening {source_name}",
        )
        self._broadcast_event({"type": "state", "data": self.get_state()})

        self._worker_thread = threading.Thread(
            target=self._run_loop,
            args=(resolved_source,),
            daemon=True,
        )
        self._worker_thread.start()
        return self.get_state()

    def _resolve_source(self, source_type: str, source: str):
        if source_type == "webcam":
            try:
                return int(str(source).strip())
            except ValueError:
                raise ValueError(f"Invalid webcam index: {source}")
        if source_type == "rtsp":
            url = str(source).strip()
            if not url:
                raise ValueError("Stream URL cannot be empty.")
            return url
        if source_type == "file":
            raw = str(source).strip()
            if not raw:
                raise ValueError("Video file path cannot be empty.")
            if os.path.exists(raw):
                return raw
            in_base = os.path.join(config.BASE_DIR, raw)
            if os.path.exists(in_base):
                return in_base
            in_uploads = os.path.join(config.UPLOADS_DIR, raw)
            if os.path.exists(in_uploads):
                return in_uploads
            raise FileNotFoundError(f"Video file not found: {raw}")
        raise ValueError(f"Unsupported source_type: {source_type}")

    def pause_session(self) -> Dict:
        with self._lock:
            if self._status == "running":
                self._pause_event.set()
                self._status = "paused"
        self._broadcast_event({"type": "state", "data": self.get_state()})
        return self.get_state()

    def resume_session(self) -> Dict:
        with self._lock:
            if self._status == "paused":
                self._pause_event.clear()
                self._status = "running"
        self._broadcast_event({"type": "state", "data": self.get_state()})
        return self.get_state()

    def stop_session(self) -> Dict:
        self._stop_event.set()
        self._pause_event.clear()
        worker = self._worker_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=5.0)
        with self._lock:
            self._worker_thread = None
            self._close_writer()
            self._recording_enabled = False
            self._recording_file = None
            self._status = "idle"
            self._fps = 0.0
            self._publish_jpeg(self._idle_jpeg)
        self._broadcast_event({"type": "state", "data": self.get_state()})
        self._broadcast_event({"type": "recordings", "data": self.list_recordings()})
        return self.get_state()

    def toggle_recording(self, enable: Optional[bool] = None) -> Dict:
        with self._lock:
            target = (not self._recording_enabled) if enable is None else bool(enable)
            self._recording_enabled = target
            if not target:
                self._close_writer()
                self._recording_file = None
            elif self._status in ("running", "paused") and self._writer_size:
                self._open_writer(self._writer_size[0], self._writer_size[1], self._writer_fps)
        self._broadcast_event({"type": "state", "data": self.get_state()})
        self._broadcast_event({"type": "recordings", "data": self.list_recordings()})
        return self.get_state()

    def take_snapshot(self) -> Optional[str]:
        """Save current annotated frame encrypted at rest and return filename."""
        with self._lock:
            frame = None if self._latest_frame_bgr is None else self._latest_frame_bgr.copy()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".png", frame)
        if not ok:
            return None
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        fname = f"frame_{ts}.png.enc"
        self.db.save_snapshot(fname, buf.tobytes(), "image/png")
        return fname

    def update_config(
        self,
        tripwire_y_ratio: Optional[float] = None,
        vehicle_conf: Optional[float] = None,
        plate_conf: Optional[float] = None,
        ocr_conf: Optional[float] = None,
        ocr_enabled: Optional[bool] = None,
        perf_mode: Optional[str] = None,
    ) -> Dict:
        with self._lock:
            if ocr_enabled is not None:
                self._ocr_enabled = bool(ocr_enabled)
            if perf_mode is not None and perf_mode in ("auto", "turbo", "quality"):
                self._perf_mode = perf_mode
                config.PERF_MODE = perf_mode
            if self._pipeline is not None:
                self._pipeline.update_runtime_config(
                    tripwire_y_ratio=tripwire_y_ratio,
                    vehicle_conf=vehicle_conf,
                    plate_conf=plate_conf,
                    ocr_conf=ocr_conf,
                    ocr_enabled=ocr_enabled,
                )
            else:
                if tripwire_y_ratio is not None:
                    config.TRIPWIRE_Y_RATIO = max(0.05, min(0.95, float(tripwire_y_ratio)))
                if vehicle_conf is not None:
                    config.VEHICLE_CONFIDENCE = max(0.05, min(0.95, float(vehicle_conf)))
                if plate_conf is not None:
                    config.PLATE_CONFIDENCE = max(0.05, min(0.95, float(plate_conf)))
                if ocr_conf is not None:
                    config.OCR_CONFIDENCE_THRESHOLD = max(0.05, min(0.95, float(ocr_conf)))
        self._broadcast_event({"type": "state", "data": self.get_state()})
        return self.get_state()

    # ── Worker Loop ─────────────────────────────────────────────────

    def _run_loop(self, resolved_source):
        while not self._stop_event.is_set():
            cap = None
            prefetcher = None
            try:
                cap = VideoCapture(resolved_source)
                proc_w, proc_h = cap.width, cap.height
                proc_scale = 1.0
                max_proc_w = getattr(config, "PROCESS_MAX_WIDTH", None)
                if max_proc_w and cap.width > max_proc_w:
                    proc_scale = max_proc_w / cap.width
                    proc_w = max_proc_w
                    proc_h = int(round(cap.height * proc_scale))

                scale = getattr(config, "OUTPUT_SCALE", 1.0)
                out_w = int(proc_w * scale)
                out_h = int(proc_h * scale)

                with self._lock:
                    self._total_frames = max(0, cap.total_frames)
                    self._resolution = f"{proc_w}x{proc_h}"
                    self._is_live_stream = cap.is_live or self._source_type in ("webcam", "rtsp")
                    if self._is_live_stream or self._perf_mode == "quality":
                        frame_stride = 1
                    elif self._perf_mode == "turbo":
                        frame_stride = 2
                    else:
                        frame_stride = (
                            2
                            if (cap.width > 1280 and (cap.fps or 30.0) >= 45.0)
                            else 1
                        )
                    self._effective_stride = frame_stride
                    self._writer_size = (out_w, out_h)
                    self._writer_fps = cap.fps or config.DEFAULT_FPS
                    if self._recording_enabled and self._video_writer is None:
                        self._open_writer(out_w, out_h, self._writer_fps)
                    self._status = "paused" if self._pause_event.is_set() else "running"
                    self._error_message = None

                self._broadcast_event({"type": "state", "data": self.get_state()})

                prefetcher = FramePrefetcher(
                    cap,
                    proc_size=(proc_w, proc_h) if proc_scale != 1.0 else None,
                    keep_hires=proc_scale != 1.0,
                    depth=6,
                    frame_stride=frame_stride,
                )

                fps_window_start = time.perf_counter()
                fps_window_frames = 0
                session_t0 = fps_window_start
                session_frames = 0
                last_broadcast = fps_window_start

                while not self._stop_event.is_set():
                    if self._pause_event.is_set():
                        time.sleep(0.05)
                        continue

                    ret, frame, hires_frame, step = prefetcher.read_stepped()
                    if not ret:
                        break

                    annotated = self._pipeline.process_frame(
                        frame, hires_frame=hires_frame, copy_frame=False
                    )
                    self._draw_camera_osd(annotated)

                    self._frames_processed += step
                    session_frames += step
                    self._latest_frame_bgr = annotated
                    if self._recording_enabled and self._video_writer is not None:
                        self._video_writer.write(annotated)

                    if self._active_stream_clients > 0:
                        with self._stream_lock:
                            self._stream_pending_bgr = annotated
                        self._stream_event.set()

                    fps_window_frames += step
                    now = time.perf_counter()
                    dt = now - fps_window_start
                    if dt >= 0.5:
                        self._fps = fps_window_frames / dt
                        fps_window_start = now
                        fps_window_frames = 0

                    if now - last_broadcast >= 0.5:
                        last_broadcast = now
                        self._broadcast_event({"type": "state", "data": self.get_state()})

                total_dt = time.perf_counter() - session_t0
                if session_frames > 0 and total_dt > 0 and self._fps <= 0:
                    self._fps = session_frames / total_dt

                if self._stop_event.is_set():
                    break

                # Stream/video ended
                if self._source_type == "file" and self._loop:
                    with self._lock:
                        self._frames_processed = 0
                    self._pipeline.reset_session(camera_id=self._camera_id)
                    continue

                if self._source_type in ("rtsp", "webcam"):
                    with self._lock:
                        self._status = "reconnecting"
                        self._error_message = "Stream interrupted — reconnecting..."
                    self._publish_standby("RECONNECTING...", "Waiting for camera stream...")
                    self._broadcast_event({"type": "state", "data": self.get_state()})
                    time.sleep(2.5)
                    continue

                # Non-looping video finished naturally
                break

            except Exception as e:
                logger.error(f"Session error: {e}")
                if self._source_type in ("rtsp", "webcam") and not self._stop_event.is_set():
                    with self._lock:
                        self._status = "reconnecting"
                        self._error_message = str(e)
                    self._publish_standby("STREAM ERROR", f"Retrying: {e}")
                    self._broadcast_event({"type": "state", "data": self.get_state()})
                    time.sleep(3.0)
                    continue
                with self._lock:
                    self._status = "error"
                    self._error_message = str(e)
                self._publish_standby("SOURCE ERROR", str(e))
                self._broadcast_event({"type": "state", "data": self.get_state()})
                return
            finally:
                if prefetcher is not None:
                    try:
                        prefetcher.stop()
                    except Exception:
                        pass
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        with self._lock:
            self._close_writer()
            self._recording_enabled = False
            self._recording_file = None
            if self._status != "error":
                self._status = "idle"
        self._broadcast_event({"type": "state", "data": self.get_state()})
        self._broadcast_event({"type": "recordings", "data": self.list_recordings()})

    def _open_writer(self, width: int, height: int, fps: float):
        self._close_writer()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"anpr_{ts}.mp4"
        fpath = os.path.join(config.RECORDINGS_DIR, fname)
        try:
            self._video_writer = VideoWriter(
                output_path=fpath,
                width=width,
                height=height,
                fps=fps,
                codec="mp4v",
            )
            self._recording_file = fname
        except Exception as e:
            logger.warning(f"Failed to start mp4v writer ({e}); trying MJPG avi")
            fname = f"anpr_{ts}.avi"
            fpath = os.path.join(config.RECORDINGS_DIR, fname)
            self._video_writer = VideoWriter(
                output_path=fpath,
                width=width,
                height=height,
                fps=fps,
                codec="MJPG",
            )
            self._recording_file = fname

    def _close_writer(self):
        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception as e:
                logger.warning(f"Error closing video writer: {e}")
            self._video_writer = None

    # ── Streaming & State ───────────────────────────────────────────

    def _stream_encode_worker(self):
        """Background JPEG encoder capped to STREAM_MAX_FPS for MJPEG clients."""
        min_interval = 1.0 / max(5.0, float(getattr(config, "STREAM_MAX_FPS", 30.0)))
        last_encode = 0.0
        while not self._shutdown_flag:
            self._stream_event.wait(timeout=0.5)
            self._stream_event.clear()
            if self._shutdown_flag:
                break
            now = time.perf_counter()
            wait_left = min_interval - (now - last_encode)
            if wait_left > 0:
                time.sleep(wait_left)
            if self._active_stream_clients <= 0:
                with self._stream_lock:
                    self._stream_pending_bgr = None
                continue
            with self._stream_lock:
                frame = self._stream_pending_bgr
                self._stream_pending_bgr = None
            if frame is None:
                continue
            h, w = frame.shape[:2]
            if w > 1280:
                scale = 1280 / w
                frame = cv2.resize(
                    frame,
                    (1280, int(round(h * scale))),
                    interpolation=cv2.INTER_NEAREST,
                )
            ok, jpg = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72]
            )
            last_encode = time.perf_counter()
            if ok:
                self._publish_jpeg(jpg.tobytes())

    def _draw_camera_osd(self, frame: np.ndarray):
        """Draw compact CCTV/NVR timestamp & status overlay (top-left)."""
        sec = int(time.time())
        if sec != self._osd_sec:
            self._osd_sec = sec
            self._osd_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        mode = "LIVE" if self._is_live_stream else "PLAYBACK"
        rec_tag = "  [REC]" if self._recording_enabled else ""
        osd = f"{self._camera_id}  |  {mode}  |  {self._osd_time_str}{rec_tag}"
        cv2.rectangle(frame, (10, 10), (470, 38), (12, 16, 24), -1)
        cv2.putText(
            frame,
            osd,
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 242, 250),
            1,
            cv2.LINE_8,
        )
        if self._recording_enabled:
            cv2.circle(frame, (455, 24), 5, (0, 0, 255), -1)

    def _publish_jpeg(self, jpg: bytes):
        with self._frame_cond:
            self._latest_jpeg = jpg
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _publish_standby(self, title: str, subtitle: str):
        self._publish_jpeg(self._build_standby_frame(title, subtitle))

    @staticmethod
    def _build_standby_frame(title: str, subtitle: str) -> bytes:
        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        canvas[:] = (15, 19, 26)
        # Subtle institutional monitor framing
        cv2.rectangle(canvas, (24, 24), (1256, 696), (34, 43, 58), 1)
        cv2.line(canvas, (24, 68), (1256, 68), (34, 43, 58), 1)

        cv2.putText(
            canvas,
            "LPR VIDEO MANAGEMENT CONSOLE  |  CHANNEL STANDBY",
            (48, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (130, 145, 168),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            title,
            (48, 350),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (226, 232, 240),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            subtitle[:92],
            (48, 392),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else b""

    def iter_mjpeg_frames(self):
        """Generator yielding multipart/x-mixed-replace JPEG frames."""
        self._active_stream_clients += 1
        last_seq = -1
        try:
            while not self._shutdown_flag:
                with self._frame_cond:
                    if self._frame_seq == last_seq and not self._shutdown_flag:
                        self._frame_cond.wait(timeout=0.5)
                    if self._shutdown_flag:
                        break
                    frame_bytes = self._latest_jpeg or self._idle_jpeg
                    last_seq = self._frame_seq

                if frame_bytes:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                    )
                else:
                    time.sleep(0.1)
        finally:
            self._active_stream_clients = max(0, self._active_stream_clients - 1)

    def get_state(self) -> Dict:
        with self._lock:
            pipe_stats = (
                self._pipeline.get_stats()
                if self._pipeline is not None
                else {
                    "frames_processed": 0,
                    "total_vehicles_tracked": 0,
                    "plates_detected": 0,
                    "plates_full": 0,
                    "plates_digits": 0,
                    "plates_partial": 0,
                    "active_tracks": 0,
                    "log_entries": 0,
                }
            )
            return {
                "model_status": self._model_status,
                "model_error": self._model_error,
                "gpu_available": self.gpu_available,
                "gpu_name": self.gpu_name,
                "status": self._status,
                "error_message": self._error_message,
                "session_id": self._session_id,
                "source_type": self._source_type,
                "source_raw": self._source_raw,
                "source_name": self._source_name,
                "camera_id": self._camera_id,
                "loop": self._loop,
                "is_live_stream": self._is_live_stream,
                "fps": round(self._fps, 1),
                "frame_stride": self._effective_stride,
                "frames_processed": self._frames_processed,
                "total_frames": self._total_frames,
                "resolution": self._resolution,
                "recording_enabled": self._recording_enabled,
                "recording_file": self._recording_file,
                "stats": pipe_stats,
                "recent_plates": list(self._recent_plates),
                "config": {
                    "tripwire_y_ratio": round(float(config.TRIPWIRE_Y_RATIO), 2),
                    "vehicle_conf": round(float(config.VEHICLE_CONFIDENCE), 2),
                    "plate_conf": round(float(config.PLATE_CONFIDENCE), 2),
                    "ocr_conf": round(float(config.OCR_CONFIDENCE_THRESHOLD), 2),
                    "ocr_enabled": self._ocr_enabled,
                    "perf_mode": self._perf_mode,
                },
            }

    def list_available_videos(self) -> List[Dict]:
        """List video files in workspace root and uploads directory."""
        exts = (".mp4", ".avi", ".mov", ".mkv", ".webm")
        items: List[Dict] = []
        for folder, group in ((config.BASE_DIR, "Workspace"), (config.UPLOADS_DIR, "Uploaded")):
            if not os.path.isdir(folder):
                continue
            for name in sorted(os.listdir(folder)):
                if name.lower().endswith(exts):
                    full = os.path.join(folder, name)
                    if os.path.isfile(full):
                        items.append({
                            "name": name,
                            "path": full,
                            "group": group,
                            "size_mb": round(os.path.getsize(full) / (1024 * 1024), 1),
                        })
        return items

    def list_recordings(self) -> List[Dict]:
        if not os.path.isdir(config.RECORDINGS_DIR):
            return []
        exts = (".mp4", ".avi", ".mkv")
        out = []
        for name in sorted(os.listdir(config.RECORDINGS_DIR), reverse=True):
            if name.lower().endswith(exts):
                full = os.path.join(config.RECORDINGS_DIR, name)
                out.append({
                    "name": name,
                    "size_mb": round(os.path.getsize(full) / (1024 * 1024), 1),
                    "url": f"/recordings/{name}",
                })
        return out

    # ── WebSocket Pub/Sub ───────────────────────────────────────────

    def subscribe_ws(self, loop, q):
        with self._ws_lock:
            self._ws_subscribers.append((loop, q))

    def unsubscribe_ws(self, q):
        with self._ws_lock:
            self._ws_subscribers = [
                (lp, sub_q) for lp, sub_q in self._ws_subscribers if sub_q is not q
            ]

    def _broadcast_event(self, payload: Dict):
        with self._ws_lock:
            subs = list(self._ws_subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._put_drop_oldest, q, payload)
            except Exception:
                pass

    @staticmethod
    def _put_drop_oldest(q, item):
        try:
            q.put_nowait(item)
        except Exception:
            try:
                q.get_nowait()
                q.put_nowait(item)
            except Exception:
                pass

    def shutdown(self):
        """Cleanly stop active session and shut down the OCR child process."""
        self._shutdown_flag = True
        self._stream_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        self.stop_session()
        if self._pipeline is not None:
            self._pipeline.shutdown()
            self._pipeline = None
