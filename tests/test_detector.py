import numpy as np
import pytest
from app.services.detector import YOLODetector

def test_yolo_detector_invalid_input():
    """Verify that detector returns empty list on invalid input frames."""
    detector = YOLODetector()
    
    # Test None frame
    assert detector.detect(None) == []
    
    # Test empty frame
    empty_frame = np.array([], dtype=np.uint8)
    assert detector.detect(empty_frame) == []

def test_yolo_detector_inference():
    """Verify detector runs on a valid blank input without throwing exceptions."""
    detector = YOLODetector()
    
    # Blank 3-channel image
    blank_frame = np.zeros((300, 300, 3), dtype=np.uint8)
    results = detector.detect(blank_frame)
    
    assert isinstance(results, list)
