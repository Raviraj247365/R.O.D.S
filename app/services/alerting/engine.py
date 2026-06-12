import time
import asyncio
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Dict, Any
from loguru import logger

from app.services.face_matching.schemas import MatchResult
from .logger import EventLogger
from .notifications import BaseNotifier

class AlertEngine:
    """
    Evaluates matches and detections to trigger alerts.
    Implements debouncing to prevent spamming notifications for the same event.
    """
    def __init__(self, notifiers: List[BaseNotifier], debounce_seconds: int = 15):
        self.notifiers = notifiers
        self.debounce_seconds = debounce_seconds
        self.event_logger = EventLogger()
        
        # Track last alert times per identity/label to prevent spam
        # format: {"Unknown": 1690000000.0, "Blacklist_5": 1690000050.0}
        self.last_alerts: Dict[str, float] = {}

    def _should_trigger_alert(self, label_key: str) -> bool:
        """Checks if enough time has passed since the last alert for this specific label."""
        current_time = time.time()
        last_time = self.last_alerts.get(label_key, 0.0)
        
        if (current_time - last_time) >= self.debounce_seconds:
            self.last_alerts[label_key] = current_time
            return True
        return False

    async def evaluate_match(self, db: AsyncSession, match: MatchResult, frame: np.ndarray, bbox: tuple, camera_id: int):
        """
        Evaluates a Face MatchResult. Triggers if the person is Unknown or on a Blacklist.
        """
        is_alert = False
        message = ""
        label_key = ""
        
        if not match.is_match or match.name == "Unknown":
            is_alert = True
            label_key = f"Unknown_Cam{camera_id}"
            message = f"🚨 SECURITY ALERT: Unauthorized/Unknown person detected on Camera {camera_id}!"
            
        elif match.role.lower() in ["blacklist", "banned", "suspect"]:
            is_alert = True
            label_key = f"Blacklist_{match.identity_id}_Cam{camera_id}"
            message = f"🚨 CRITICAL ALERT: Blacklisted individual '{match.name}' detected on Camera {camera_id}!"
            
        if is_alert and self._should_trigger_alert(label_key):
            # 1. Save evidence frame
            image_path = self.event_logger.save_evidence_frame(frame, camera_id, label=match.name)
            
            # 2. Log to database
            await self.event_logger.log_event(
                db=db,
                camera_id=camera_id,
                identity_id=match.identity_id,
                label=match.name,
                confidence=match.confidence,
                bbox=bbox,
                image_path=image_path
            )
            
            # 3. Fire notifications concurrently
            notification_tasks = []
            for notifier in self.notifiers:
                notification_tasks.append(notifier.notify(message=message, image_path=image_path))
                
            if notification_tasks:
                asyncio.create_task(asyncio.gather(*notification_tasks))
                
            logger.warning(message)
