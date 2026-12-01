"""
Video I/O — Helpers for video capture and writing.

Wraps OpenCV VideoCapture and VideoWriter with error handling,
progress reporting, and automatic codec/FPS configuration.
"""

import logging
import os
import queue
import threading
from typing import Optional, Tuple

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


class VideoCapture:
    """
    Wraps cv2.VideoCapture with metadata access and error handling.

    Supports video files and webcam indices.
    """

    def __init__(self, source):
        """
        Initialize video capture.

        Args:
            source: File path, RTSP/HTTP stream URL (str), or webcam index (int).
        """
        self.source = source
        src_str = str(source).lower() if isinstance(source, str) else ""
        self._is_stream = isinstance(source, int) or src_str.startswith(
            ("rtsp://", "rtsps://", "http://", "https://")
        )

        if isinstance(source, int):
            logger.info(f"Opening webcam: {source}")
        elif self._is_stream:
            logger.info(f"Opening live stream: {source}")
        else:
            logger.info(f"Opening video file: {source}")

        # Request NVDEC CUDA / multithreaded FFmpeg decode for files & RTSP;
        # avoids OpenCV's generic VIDEO_ACCELERATION_ANY path which caps
        # 1440p decoding at ~37 FPS on Windows (~72 FPS with ffmpeg cuda).
        if isinstance(source, int):
            self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(source)
        else:
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS", "hwaccel;cuda|threads;auto"
            )
            self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if not self.cap.isOpened():
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "threads;auto"
                self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            raise IOError(
                f"Cannot open video source: {source}. "
                "Check the file path, stream URL, or webcam index."
            )

        if self._is_stream:
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

        self._width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._fps = self.cap.get(cv2.CAP_PROP_FPS) or config.DEFAULT_FPS
        if self._fps <= 0 or self._fps > 240:
            self._fps = config.DEFAULT_FPS
        self._total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(
            f"Video properties: {self._width}x{self._height} @ "
            f"{self._fps:.1f} FPS, {self._total_frames} total frames"
        )

    @property
    def is_live(self) -> bool:
        return self._is_stream

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def resolution(self) -> Tuple[int, int]:
        return (self._width, self._height)

    def read(self) -> Tuple[bool, Optional['numpy.ndarray']]:
        """Read the next frame. Returns (success, frame)."""
        if self.cap is None:
            return False, None
        return self.cap.read()

    def grab(self) -> bool:
        """Advance capture by one frame without decoding RGB pixels."""
        if self.cap is None:
            return False
        return bool(self.cap.grab())

    def release(self):
        """Release the video capture resource."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("Video capture released.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __del__(self):
        self.release()


class FramePrefetcher:
    """
    Single-worker background video decoder + pre-allocated ring-buffer resizer.

    Reuses pre-allocated uint8 proc buffers to avoid per-frame VirtualAlloc
    page faults, and supports `frame_stride > 1` (demuxer grab skipping) to
    sustain 60-120+ FPS timeline throughput on 1440p/4K high-FPS video files.
    """

    def __init__(
        self,
        capture: "VideoCapture",
        proc_size: Optional[Tuple[int, int]] = None,
        keep_hires: bool = False,
        depth: int = 6,
        frame_stride: int = 1,
    ):
        self.capture = capture
        self.proc_size = proc_size
        self.keep_hires = keep_hires
        self.frame_stride = max(1, int(frame_stride))
        self._queue: queue.Queue = queue.Queue(maxsize=depth)
        self._stopped = False

        self._ring = None
        self._ring_idx = 0
        if self.proc_size is not None:
            pw, ph = self.proc_size
            pool_n = max(12, depth + 6)
            self._ring = [np.empty((ph, pw, 3), dtype=np.uint8) for _ in range(pool_n)]

        self._worker_thread = threading.Thread(
            target=self._decode_resize_worker, daemon=True
        )
        self._worker_thread.start()

    def _decode_resize_worker(self):
        stride = self.frame_stride
        has_proc = self.proc_size is not None
        pw, ph = self.proc_size if has_proc else (0, 0)
        cap_read = self.capture.read
        cap_grab = self.capture.grab

        while not self._stopped:
            ret, frame = cap_read()
            if not ret:
                self._queue.put((False, None, None, 0))
                break

            step = 1
            for _ in range(stride - 1):
                if self._stopped or not cap_grab():
                    break
                step += 1

            hires = frame if (has_proc and self.keep_hires) else None
            if has_proc:
                dst = self._ring[self._ring_idx]
                self._ring_idx = (self._ring_idx + 1) % len(self._ring)
                interp = cv2.INTER_AREA if frame.shape[1] > pw else cv2.INTER_LINEAR
                cv2.resize(frame, (pw, ph), dst=dst, interpolation=interp)
                proc = dst
            else:
                proc = frame

            self._queue.put((True, proc, hires, step))

    def read(self):
        """Blocking read returning (ret, proc_frame, hires_frame)."""
        ret, proc, hires, _ = self._queue.get()
        return ret, proc, hires

    def read_stepped(self):
        """Blocking read returning (ret, proc_frame, hires_frame, frames_stepped)."""
        return self._queue.get()

    def stop(self):
        """Stop the worker thread cleanly (call before releasing the capture)."""
        self._stopped = True
        while self._worker_thread.is_alive():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._worker_thread.join(timeout=0.05)


class VideoWriter:
    """
    Wraps cv2.VideoWriter with automatic codec and FPS setup.

    Frames are written asynchronously via a background thread so the
    main processing loop isn't blocked by MJPG compression / disk I/O.
    """

    def __init__(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: float = None,
        codec: str = None,
    ):
        """
        Initialize video writer.

        Args:
            output_path: Path for the output video file.
            width: Frame width in pixels.
            height: Frame height in pixels.
            fps: Frames per second (defaults to config).
            codec: FourCC codec string (defaults to config).
        """
        self.output_path = output_path
        fps = fps or config.DEFAULT_FPS
        codec = codec or config.OUTPUT_CODEC

        fourcc = cv2.VideoWriter_fourcc(*codec)

        logger.info(
            f"Creating video writer: {output_path} "
            f"({width}x{height} @ {fps:.1f} FPS, codec={codec})"
        )

        self._writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        if not self._writer.isOpened():
            raise IOError(
                f"Cannot create video writer for: {output_path}. "
                "Check the output path and codec."
            )

        # Async write machinery: bounded queue + daemon worker thread.
        # Cap at 120 frames (~4s @ 30 fps) to keep memory bounded.
        self._queue: queue.Queue = queue.Queue(maxsize=120)
        self._stopped = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        """Background thread: pull frames from the queue and write them."""
        while True:
            frame = self._queue.get()
            if frame is None:  # Poison pill → shut down
                break
            self._writer.write(frame)

    def write(self, frame):
        """Enqueue a frame for async writing."""
        if not self._stopped:
            self._queue.put(frame)

    def release(self):
        """Drain the queue, stop the worker, and release the writer."""
        if self._stopped:
            return
        self._stopped = True

        # Poison pill tells the worker to exit after draining.
        self._queue.put(None)
        self._thread.join()

        self._writer.release()
        logger.info(f"Video saved to: {self.output_path}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __del__(self):
        self.release()

