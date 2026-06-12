from pydantic import BaseModel
from typing import List, Tuple, Optional


class FaceEncodingResult(BaseModel):
    """
    Represents the output from the Face Encoder for a single face.
    """
    # The normalized 512-dimensional embedding vector
    embedding: List[float]
    
    # Bounding box of the detected face [x1, y1, x2, y2]
    bbox: Tuple[float, float, float, float]
    
    # The 5 facial landmarks used for alignment (eyes, nose, mouth corners)
    landmarks: List[Tuple[float, float]]
    
    # Detection confidence score
    confidence: float


class FrameEncodingResult(BaseModel):
    """
    Represents all face encodings extracted from a single frame.
    """
    encodings: List[FaceEncodingResult]
    latency_ms: float
