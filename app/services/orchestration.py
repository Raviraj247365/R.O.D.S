import cv2
import asyncio
from typing import AsyncGenerator
from loguru import logger

from app.services.detection import DetectionEngine
from app.services.face_encoding import FaceEncoder
from app.services.face_matching import FaceMatcher
from app.services.alerting import AlertEngine
from app.database import AsyncSessionLocal


class CameraOrchestrator:
    """
    Central orchestration loop.
    Reads frames from a video source, processes them through the detection,
    encoding, matching, and alerting engines, and yields a JPEG stream.
    """
    def __init__(
        self,
        camera_id: int,
        source: str,
        detection_engine: DetectionEngine,
        face_encoder: FaceEncoder,
        face_matcher: FaceMatcher,
        alert_engine: AlertEngine
    ):
        self.camera_id = camera_id
        # Convert numeric strings to int for local webcams (e.g. "0" -> 0)
        self.source = int(source) if source.isdigit() else source
        self.detection_engine = detection_engine
        self.face_encoder = face_encoder
        self.face_matcher = face_matcher
        self.alert_engine = alert_engine
        
        self.is_running = False

    async def stream(self) -> AsyncGenerator[bytes, None]:
        """
        Main generator loop that yields multipart JPEG frames.
        """
        logger.info(f"Starting camera stream for Camera ID: {self.camera_id} from {self.source}")
        cap = cv2.VideoCapture(self.source)
        
        if not cap.isOpened():
            logger.error(f"Failed to open video source: {self.source}")
            return

        self.is_running = True

        try:
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Failed to grab frame. Reconnecting...")
                    await asyncio.sleep(1)
                    # Attempt to reconnect
                    cap.release()
                    cap = cv2.VideoCapture(self.source)
                    continue

                # 1. Object Detection (Persons, Weapons, Vehicles)
                detection_result = self.detection_engine.process_frame(frame)
                
                # We can draw the detection bboxes first
                annotated_frame = self.detection_engine.draw_detections(frame, detection_result)
                
                # 2. Face Encoding & Matching
                # InsightFace runs its own face detection under the hood in the generate_embeddings step,
                # but we can pass the raw frame for it to find and encode all faces.
                encoding_result = self.face_encoder.generate_embeddings(frame)
                
                # We need a DB session for the AlertEngine to log events
                async with AsyncSessionLocal() as db:
                    for face_enc in encoding_result.encodings:
                        # 3. Face Matching
                        match_result = self.face_matcher.match_face(face_enc.embedding)
                        
                        # Draw Face Bounding Box and Match Result
                        x1, y1, x2, y2 = map(int, face_enc.bbox)
                        color = (0, 255, 0) if match_result.is_match else (0, 0, 255)
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                        
                        label = f"{match_result.name} ({match_result.confidence:.2f})"
                        cv2.putText(annotated_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        
                        # 4. Alert Engine Evaluation
                        await self.alert_engine.evaluate_match(
                            db=db,
                            match=match_result,
                            frame=frame, # Original clean frame for evidence
                            bbox=face_enc.bbox,
                            camera_id=self.camera_id
                        )

                # 5. Yield JPEG for multipart streaming
                ret, buffer = cv2.imencode('.jpg', annotated_frame)
                if ret:
                    # Multipart stream format
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                
                # Yield control to event loop to avoid blocking FastAPI
                await asyncio.sleep(0.001)
                
        except Exception as e:
            logger.error(f"Error in camera orchestrator stream: {e}")
        finally:
            cap.release()
            self.is_running = False
            logger.info(f"Camera stream for Camera ID: {self.camera_id} stopped.")

    def stop(self):
        self.is_running = False
