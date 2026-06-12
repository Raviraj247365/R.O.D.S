from pydantic import BaseModel
from typing import List, Tuple


class FaceLandmarkResult(BaseModel):
    """
    Represents the extracted landmarks for a single face.
    Contains coordinates for the 468 points of the MediaPipe Face Mesh.
    """
    # Normalized coordinates [0.0, 1.0] as (x, y, z)
    normalized_landmarks: List[Tuple[float, float, float]]
    
    # Pixel coordinates based on the original image dimensions as (x, y)
    pixel_landmarks: List[Tuple[int, int]]


class FaceLandmarkFrameResult(BaseModel):
    """
    Represents the complete facial landmark detection result for a single frame.
    """
    faces: List[FaceLandmarkResult]
    latency_ms: float
