import os
import cv2
import time
import json
import numpy as np
import threading
import asyncio
from datetime import datetime
from typing import Dict, List, Set
from app.config import settings
from app.utils.logger import logger
from app.database import AsyncSessionLocal
from app.services.detector import YOLODetector
from app.services.recognizer import FaceRecognizer
from app.services.capture import VideoCaptureEngine

class CameraStream:
    def __init__(
        self,
        camera_id: int,
        name: str,
        stream_url: str,
        detector: YOLODetector,
        recognizer: FaceRecognizer,
        alert_callback=None
    ):
        self.camera_id = camera_id
        self.name = name
        self.stream_url = stream_url
        self.detector = detector
        self.recognizer = recognizer
        self.alert_callback = alert_callback

        self.processed_frame = None
        self.is_running = False
        self.process_thread = None

        # Instantiate modular low-latency capture engine
        self.engine = VideoCaptureEngine(
            source=stream_url,
            target_fps=settings.STREAM_FPS
        )

        # Cooldown management: key = identity_id (or "unknown"), value = last alert timestamp
        self.last_alerts: Dict[str, datetime] = {}
        self._lock = threading.Lock()

    def start(self):
        """Starts the capture engine and processing thread."""
        with self._lock:
            if self.is_running:
                return
            self.is_running = True

        logger.info(f"Starting camera stream '{self.name}' (ID: {self.camera_id})...")
        
        # Start modular capture engine
        self.engine.start()

        # Start process thread
        self.process_thread = threading.Thread(
            target=self._process_loop,
            name=f"Process-{self.name}-{self.camera_id}",
            daemon=True
        )
        self.process_thread.start()

    def stop(self):
        """Stops capture engine and processing thread."""
        with self._lock:
            if not self.is_running:
                return
            self.is_running = False

        logger.info(f"Stopping camera stream '{self.name}' (ID: {self.camera_id})...")
        
        # Stop capture engine
        self.engine.stop()

        if self.process_thread:
            self.process_thread.join(timeout=2.0)
            self.process_thread = None

        self.processed_frame = None

    def _process_loop(self):
        delay = 1.0 / settings.STREAM_FPS
        last_face_sync = 0.0
        enrolled_faces = []

        while self.is_running:
            start_time = time.time()

            # Retrieve frame from Video Capture Engine
            ret, frame = self.engine.read_frame()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            # Thread-safe copy for annotating
            frame = frame.copy()

            # Periodically sync faces from database (every 10 seconds)
            if time.time() - last_face_sync > 10.0:
                enrolled_faces = self._sync_enrolled_faces()
                last_face_sync = time.time()

            # 1. Run Object Detection
            detections = self.detector.detect(frame)

            # 2. Run Face Recognition on detected target crops
            annotated_frame = frame.copy()
            h, w, _ = frame.shape

            for det in detections:
                bbox = det["bbox"]  # [xmin, ymin, xmax, ymax]
                label = det["label"]
                conf = det["confidence"]

                # Crop person segment with slight margin
                xmin, ymin, xmax, ymax = bbox
                pad_y = int((ymax - ymin) * 0.1)
                pad_x = int((xmax - xmin) * 0.1)

                crop_ymin = max(0, ymin - pad_y)
                crop_ymax = min(h, ymax + pad_y)
                crop_xmin = max(0, xmin - pad_x)
                crop_xmax = min(w, xmax + pad_x)

                person_crop = frame[crop_ymin:crop_ymax, crop_xmin:crop_xmax]

                matched_id = None
                matched_name = "unknown"
                sim_score = 0.0

                if person_crop.size > 0:
                    face = self.recognizer.extract_face(person_crop)
                    if face is not None and hasattr(face, "embedding"):
                        matched_id, matched_name, sim_score = self.recognizer.recognize(
                            face.embedding, enrolled_faces
                        )

                # Process Alert Cooldown & DB Save
                final_label = matched_name
                final_conf = sim_score if matched_name != "unknown" else conf
                self._handle_alert(matched_id, final_label, final_conf, bbox)

                # Visual Overlays
                color = (0, 0, 255) if final_label == "unknown" else (0, 255, 0)
                cv2.rectangle(annotated_frame, (xmin, ymin), (xmax, ymax), color, 2)
                
                text = f"{final_label} ({final_conf:.2f})"
                cv2.putText(
                    annotated_frame,
                    text,
                    (xmin, ymin - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            self.processed_frame = annotated_frame

            # Throttle processing loop to target FPS
            elapsed = time.time() - start_time
            sleep_time = max(0.001, delay - elapsed)
            time.sleep(sleep_time)

    def _sync_enrolled_faces(self) -> List[tuple]:
        """Loads and parses enrolled identities from database in a localized loop."""
        async def _async_sync():
            from sqlalchemy import select
            from app.models.identity import Identity
            
            async with AsyncSessionLocal() as session:
                result = await session.execute(select(Identity.id, Identity.name, Identity.embedding))
                rows = result.all()
                faces = []
                for row in rows:
                    emb = np.frombuffer(row.embedding, dtype=np.float32)
                    faces.append((row.id, row.name, emb))
                return faces

        try:
            loop = asyncio.new_event_loop()
            faces = loop.run_until_complete(_async_sync())
            loop.close()
            return faces
        except Exception as e:
            logger.error(f"Error syncing faces for camera {self.name}: {e}")
            return []

    def _handle_alert(self, identity_id: int | None, label: str, confidence: float, bbox: List[int]):
        """Evaluates cooldown and registers alerts asynchronously."""
        now = datetime.utcnow()
        cache_key = f"id_{identity_id}" if identity_id else f"unknown_{label}"

        # Cooldown check
        if cache_key in self.last_alerts:
            elapsed = (now - self.last_alerts[cache_key]).total_seconds()
            if elapsed < settings.ALERT_COOLDOWN_SECONDS:
                return

        self.last_alerts[cache_key] = now
        logger.info(f"ALERT: Camera '{self.name}' detected '{label}' (conf: {confidence:.2f})")

        async def _async_save():
            from app.models.alert import Alert
            from app.schemas.alert import AlertResponse

            async with AsyncSessionLocal() as session:
                alert = Alert(
                    camera_id=self.camera_id,
                    identity_id=identity_id,
                    label=label,
                    confidence=confidence,
                    bbox=json.dumps(bbox)
                )
                session.add(alert)
                await session.commit()
                await session.refresh(alert)
                
                # Fetch full relationships for websocket serializing
                from sqlalchemy.orm import selectinload
                from sqlalchemy import select
                stmt = select(Alert).where(Alert.id == alert.id).options(
                    selectinload(Alert.camera),
                    selectinload(Alert.identity)
                )
                res = await session.execute(stmt)
                full_alert = res.scalar_one()

                if self.alert_callback:
                    # Parse to schema Response format
                    response_schema = AlertResponse.model_validate(full_alert)
                    await self.alert_callback(response_schema)

        try:
            loop = asyncio.new_event_loop()
            loop.run_until_complete(_async_save())
            loop.close()
        except Exception as e:
            logger.error(f"Error creating alert record: {e}")


class VideoManager:
    def __init__(self):
        self.detector = None
        self.recognizer = None
        self.streams: Dict[int, CameraStream] = {}
        self.websocket_clients: Set[Any] = set()
        self._lock = threading.Lock()

    def initialize_services(self):
        """Pre-initializes the resource-heavy YOLO and InsightFace singletons."""
        if not self.detector:
            self.detector = YOLODetector()
        if not self.recognizer:
            self.recognizer = FaceRecognizer()

    def start_camera(self, camera_id: int, name: str, stream_url: str):
        """Registers and runs a camera stream."""
        self.initialize_services()
        with self._lock:
            if camera_id in self.streams:
                self.streams[camera_id].stop()

            stream = CameraStream(
                camera_id=camera_id,
                name=name,
                stream_url=stream_url,
                detector=self.detector,
                recognizer=self.recognizer,
                alert_callback=self.broadcast_alert
            )
            self.streams[camera_id] = stream
            stream.start()

    def stop_camera(self, camera_id: int):
        """Stops a registered camera stream."""
        with self._lock:
            if camera_id in self.streams:
                self.streams[camera_id].stop()
                del self.streams[camera_id]

    def stop_all(self):
        """Shutdown helper for FastAPI shutdown lifespan hook."""
        with self._lock:
            for stream in list(self.streams.values()):
                stream.stop()
            self.streams.clear()

    def get_processed_frame(self, camera_id: int) -> np.ndarray | None:
        """Returns the annotated image frame for the live stream endpoints."""
        stream = self.streams.get(camera_id)
        if stream:
            return stream.processed_frame
        return None

    async def register_websocket(self, websocket):
        """Registers a real-time listening frontend client."""
        self.websocket_clients.add(websocket)

    async def unregister_websocket(self, websocket):
        """Cleans up a closed websocket client."""
        self.websocket_clients.discard(websocket)

    async def broadcast_alert(self, alert_schema):
        """Sends new alert JSON frames to all connected websockets."""
        if not self.websocket_clients:
            return
        
        message = alert_schema.model_dump_json()
        disconnected = set()

        for client in self.websocket_clients:
            try:
                await client.send_text(message)
            except Exception:
                disconnected.add(client)

        for client in disconnected:
            self.websocket_clients.discard(client)

# Global VideoManager instance
video_manager = VideoManager()
