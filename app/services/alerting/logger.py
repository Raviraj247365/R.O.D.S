import os
import cv2
import json
import numpy as np
from datetime import datetime
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.alert import Alert
from loguru import logger

class EventLogger:
    """
    Handles logging security events to the database and saving evidence frames to disk.
    """
    def __init__(self, evidence_dir: str = "data/evidence"):
        self.evidence_dir = evidence_dir
        os.makedirs(self.evidence_dir, exist_ok=True)

    def save_evidence_frame(self, frame: np.ndarray, camera_id: int, label: str) -> str:
        """
        Saves a NumPy frame to the evidence directory.
        Returns the saved file path.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_label = "".join([c if c.isalnum() else "_" for c in label])
        filename = f"cam_{camera_id}_{safe_label}_{timestamp}.jpg"
        filepath = os.path.join(self.evidence_dir, filename)
        
        try:
            cv2.imwrite(filepath, frame)
            return filepath
        except Exception as e:
            logger.error(f"Failed to save evidence frame to {filepath}: {e}")
            return ""

    async def log_event(self, db: AsyncSession, camera_id: int, identity_id: int, label: str, confidence: float, bbox: tuple, image_path: str = "") -> Alert:
        """
        Logs an alert event into the PostgreSQL/SQLite database.
        """
        try:
            alert = Alert(
                camera_id=camera_id,
                identity_id=identity_id,
                label=label,
                confidence=confidence,
                bbox=json.dumps(list(bbox)), # Convert to string representation
            )
            
            db.add(alert)
            await db.commit()
            await db.refresh(alert)
            logger.info(f"Event logged in DB for '{label}' on camera {camera_id}.")
            return alert
            
        except Exception as e:
            await db.rollback()
            logger.error(f"Failed to log event to database: {e}")
            return None
