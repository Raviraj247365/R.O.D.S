import cv2
import time
import threading
from collections import deque
from typing import Union, Tuple, Optional, Dict, Any
import numpy as np
from app.utils.logger import logger

class VideoCaptureEngine:
    """
    High-performance, low-latency video capture engine for R.O.D.S.
    Supports local webcams, IP cameras, and RTSP streams.
    """
    def __init__(
        self,
        source: Union[str, int],
        target_fps: Optional[int] = None,
        target_size: Optional[Tuple[int, int]] = None,  # (width, height)
        reconnect_interval: int = 5
    ):
        """
        Args:
            source (Union[str, int]): Camera index (int) or RTSP/IP stream URL (str).
            target_fps (Optional[int]): Target acquisition frame rate. If None, captures at source FPS.
            target_size (Optional[Tuple[int, int]]): Resize dimensions as (width, height).
            reconnect_interval (int): Time in seconds to wait before attempting reconnection.
        """
        self.source = int(source) if str(source).isdigit() else source
        self.target_fps = target_fps
        self.target_size = target_size
        self.reconnect_interval = reconnect_interval

        # OpenCV VideoCapture instance
        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self.thread: Optional[threading.Thread] = None

        # Thread-safe double buffer of max size 1 to prevent queue build-up and minimize latency
        self.frame_buffer: deque = deque(maxlen=1)
        self._lock = threading.Lock()

        # Telemetry & Performance Metrics
        self.frame_count = 0
        self.fps_measured = 0.0
        self.last_reconnect_time = 0.0
        self.width = 0
        self.height = 0
        self.source_fps = 0.0

    def start(self):
        """Spawns the background capture thread."""
        with self._lock:
            if self.running:
                logger.warning(f"Capture engine for source '{self.source}' is already running.")
                return
            self.running = True

        self.thread = threading.Thread(
            target=self._capture_loop,
            name=f"CapEngine-{self.source}",
            daemon=True
        )
        self.thread.start()
        logger.info(f"Capture engine started for source: {self.source}")

    def stop(self):
        """Halts the capture thread and frees resources."""
        with self._lock:
            if not self.running:
                return
            self.running = False

        if self.thread:
            self.thread.join(timeout=3.0)
            self.thread = None

        self._release_source()
        logger.info(f"Capture engine stopped for source: {self.source}")

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Thread-safe read method. Returns the latest frame from the buffer.
        
        Returns:
            Tuple[bool, Optional[np.ndarray]]: (Success flag, Image Frame)
        """
        if not self.running or len(self.frame_buffer) == 0:
            return False, None
        
        try:
            frame = self.frame_buffer[0]
            return True, frame
        except IndexError:
            return False, None

    def get_metrics(self) -> Dict[str, Any]:
        """Returns runtime performance telemetry."""
        with self._lock:
            return {
                "source": self.source,
                "running": self.running,
                "width": self.width,
                "height": self.height,
                "measured_fps": round(self.fps_measured, 1),
                "source_fps": self.source_fps,
                "frames_captured": self.frame_count
            }

    def _release_source(self):
        """Safely releases the OpenCV VideoCapture device."""
        if self.cap:
            self.cap.release()
            self.cap = None
        self.frame_buffer.clear()

    def _connect(self) -> bool:
        """Initializes VideoCapture and queries source properties."""
        self._release_source()
        
        # Check cooldown to prevent hammering connections
        now = time.time()
        if now - self.last_reconnect_time < self.reconnect_interval:
            time.sleep(0.5)
            return False
            
        self.last_reconnect_time = now
        logger.info(f"Attempting connection to source: {self.source}")

        # Set API backend for low startup latency depending on OS
        # Windows: cv2.CAP_DSHOW or cv2.CAP_MSMF. RTSP: cv2.CAP_FFMPEG
        if isinstance(self.source, int):
            self.cap = cv2.VideoCapture(self.source)
        else:
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)

        if not self.cap or not self.cap.isOpened():
            logger.error(f"Failed to open source: {self.source}")
            return False

        # Configure buffers for low latency
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Retrieve source properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.source_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        
        logger.info(
            f"Connected to camera. Resolution: {self.width}x{self.height} | "
            f"Native FPS: {self.source_fps}"
        )
        return True

    def _capture_loop(self):
        """Worker thread loop reading frames continuously."""
        connected = self._connect()
        fps_timer = time.time()
        fps_frames = 0
        
        # Calculated inter-frame delay if throttling is requested
        frame_delay = 1.0 / self.target_fps if self.target_fps else 0.0

        while self.running:
            start_time = time.time()

            if not connected:
                time.sleep(self.reconnect_interval)
                connected = self._connect()
                continue

            ret, frame = self.cap.read()
            if not ret:
                logger.warning(f"Frame read failure on source '{self.source}'. Reconnecting...")
                connected = False
                continue

            # Process resizing on capture thread
            if self.target_size:
                frame = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)

            # Store the frame in our single-frame deque (drops old frame automatically)
            self.frame_buffer.append(frame)
            
            # Update metrics
            self.frame_count += 1
            fps_frames += 1

            # Calculate FPS every 2 seconds
            now = time.time()
            elapsed_fps = now - fps_timer
            if elapsed_fps >= 2.0:
                with self._lock:
                    self.fps_measured = fps_frames / elapsed_fps
                fps_frames = 0
                fps_timer = now

            # Throttling/FPS control (if requested and we are faster than target)
            if frame_delay > 0.0:
                elapsed = time.time() - start_time
                sleep_time = max(0.001, frame_delay - elapsed)
                time.sleep(sleep_time)

        self._release_source()
