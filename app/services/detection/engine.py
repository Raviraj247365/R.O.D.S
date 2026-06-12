import time
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import cv2

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from loguru import logger
from .schemas import DetectionResult, FrameResult


class DetectionEngine:
    """
    Real-time Object Detection Engine using YOLOv8.
    Supports person, vehicle, and weapon detection (with appropriate model weights).
    """

    def __init__(
        self,
        model_path: str = "yolov8s.pt",
        confidence_threshold: float = 0.5,
        target_classes: Optional[List[int]] = None,
        use_tracking: bool = True,
        tracker_type: str = "botsort.yaml"
    ):
        """
        Args:
            model_path: Path to the YOLOv8 model weights (.pt file).
            confidence_threshold: Minimum confidence score for detections.
            target_classes: List of class IDs to filter. If None, all are kept.
                            (e.g., COCO: 0=person, 2=car, 3=motorcycle, 7=truck)
            use_tracking: Whether to enable object tracking across frames.
            tracker_type: The tracking algorithm to use (e.g., 'botsort.yaml' or 'bytetrack.yaml').
        """
        if YOLO is None:
            raise ImportError("Ultralytics package is not installed. Please install it using 'pip install ultralytics'.")

        self.model_path = model_path
        self.conf_threshold = confidence_threshold
        self.target_classes = target_classes
        self.use_tracking = use_tracking
        self.tracker_type = tracker_type

        logger.info(f"Loading YOLOv8 model from {model_path}...")
        self.model = YOLO(model_path)
        logger.info("YOLOv8 model loaded successfully.")

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """
        Run detection and (optionally) tracking on a single frame.
        
        Args:
            frame: OpenCV image array (BGR format).
            
        Returns:
            FrameResult containing the list of detected objects and processing latency.
        """
        start_time = time.time()
        
        if self.use_tracking:
            # Run inference with tracking
            results = self.model.track(
                source=frame,
                conf=self.conf_threshold,
                classes=self.target_classes,
                tracker=self.tracker_type,
                verbose=False,
                persist=True
            )
        else:
            # Run inference without tracking
            results = self.model.predict(
                source=frame,
                conf=self.conf_threshold,
                classes=self.target_classes,
                verbose=False
            )

        detections = []
        result = results[0]  # We only passed a single frame

        if result.boxes:
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            
            # Extract tracking IDs if available
            track_ids = None
            if self.use_tracking and result.boxes.id is not None:
                track_ids = result.boxes.id.cpu().numpy().astype(int)

            for i in range(len(boxes)):
                class_id = classes[i]
                class_name = self.model.names.get(class_id, "unknown")
                conf = float(confs[i])
                bbox = tuple(boxes[i].tolist())
                track_id = int(track_ids[i]) if track_ids is not None else None

                detection = DetectionResult(
                    class_name=class_name,
                    class_id=class_id,
                    confidence=conf,
                    bbox=bbox,
                    track_id=track_id
                )
                detections.append(detection)

        latency_ms = (time.time() - start_time) * 1000
        return FrameResult(detections=detections, latency_ms=latency_ms)

    def draw_detections(self, frame: np.ndarray, frame_result: FrameResult) -> np.ndarray:
        """
        Draw bounding boxes, labels, and tracking IDs on the frame.
        
        Args:
            frame: Original OpenCV image array.
            frame_result: The FrameResult obtained from process_frame.
            
        Returns:
            A new frame with annotations drawn.
        """
        annotated_frame = frame.copy()
        
        for det in frame_result.detections:
            x1, y1, x2, y2 = map(int, det.bbox)
            
            # Determine color based on class (simple hash for consistent colors)
            color = ((det.class_id * 50) % 255, (det.class_id * 100) % 255, (det.class_id * 150) % 255)
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label text
            label = f"{det.class_name} {det.confidence:.2f}"
            if det.track_id is not None:
                label += f" ID:{det.track_id}"
                
            # Draw label background and text
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated_frame, (x1, y1 - text_height - baseline), (x1 + text_width, y1), color, -1)
            cv2.putText(annotated_frame, label, (x1, y1 - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return annotated_frame
