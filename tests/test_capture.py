import pytest
import numpy as np
from app.services.capture import VideoCaptureEngine

def test_capture_engine_initialization():
    """Verify that configuration settings are stored correctly upon initialization."""
    engine = VideoCaptureEngine(source="0", target_fps=10, target_size=(320, 240))
    assert engine.source == 0  # Should auto-cast string digit to integer index
    assert engine.target_fps == 10
    assert engine.target_size == (320, 240)
    assert not engine.running
    assert len(engine.frame_buffer) == 0

def test_capture_engine_read_unstarted():
    """Verify engine returns failure codes if queried when not running."""
    engine = VideoCaptureEngine(source="rtsp://invalid_stream_for_testing")
    ret, frame = engine.read_frame()
    assert not ret
    assert frame is None

def test_capture_engine_metrics():
    """Verify metrics initialization values."""
    engine = VideoCaptureEngine(source=0)
    metrics = engine.get_metrics()
    assert metrics["source"] == 0
    assert not metrics["running"]
    assert metrics["frames_captured"] == 0
