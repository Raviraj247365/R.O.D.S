from app.config import settings

def test_settings_load():
    """Verify that settings are loaded with correct defaults and computed properties."""
    assert settings.APP_NAME == "RODS"
    assert settings.APP_PORT == 8000
    assert isinstance(settings.parsed_detect_classes, list)
    assert 0 in settings.parsed_detect_classes  # Class 0 is person (default COCO class)
    assert isinstance(settings.parsed_cors_origins, list)
    assert len(settings.parsed_cors_origins) > 0
