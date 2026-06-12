import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import numpy as np
import torch
from ultralytics import YOLO
from app.config import settings
from app.utils.logger import logger



class YOLODetector:
    def __init__(self):
        self.model_path = settings.YOLO_MODEL_PATH
        logger.info(f"Initializing YOLO model from {self.model_path}...")

        # Ensure model directory exists
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)

        try:
            # Ultralytics auto-downloads if not found
            self.model = YOLO(self.model_path)
            logger.info("YOLO model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise e

    def detect(self, frame: np.ndarray):
        """
        Runs object detection on a single frame.
        
        Args:
            frame (np.ndarray): OpenCV image frame.
            
        Returns:
            List[dict]: Detections with keys: bbox (list of [xmin, ymin, xmax, ymax]), confidence (float), label (str), class_id (int)
        """
        if frame is None or frame.size == 0:
            return []

        try:
            results = self.model.predict(
                frame,
                conf=settings.DETECTION_CONFIDENCE,
                iou=settings.DETECTION_IOU,
                verbose=False
            )
        except Exception as e:
            logger.error(f"YOLO inference error: {e}")
            return []

        detections = []
        detect_classes = settings.parsed_detect_classes

        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0].item())

                # Filter by configured class IDs (e.g., person only = 0)
                if detect_classes and class_id not in detect_classes:
                    continue

                bbox_coords = box.xyxy[0].cpu().numpy().tolist()  # [xmin, ymin, xmax, ymax]
                confidence = float(box.conf[0].item())
                label = self.model.names[class_id]

                detections.append({
                    "bbox": [int(coord) for coord in bbox_coords],
                    "confidence": confidence,
                    "class_id": class_id,
                    "label": label
                })

        return detections
