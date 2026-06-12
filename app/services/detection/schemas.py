from pydantic import BaseModel
from typing import List, Optional, Tuple


class DetectionResult(BaseModel):
    """Represents a single object detected by the engine."""
    class_name: str
    class_id: int
    confidence: float
    bbox: Tuple[float, float, float, float]  # [x1, y1, x2, y2]
    track_id: Optional[int] = None


class FrameResult(BaseModel):
    """Represents the complete detection result for a single frame."""
    detections: List[DetectionResult]
    latency_ms: float
