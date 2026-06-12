from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List
import os

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    APP_NAME: str = "RODS"
    APP_ENV: str = "development"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    DEBUG: bool = True

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/rods.db"

    # Detection
    YOLO_MODEL_PATH: str = "data/models/yolov8n.pt"
    DETECTION_CONFIDENCE: float = 0.5
    DETECTION_IOU: float = 0.45
    DETECT_CLASSES: str = "0"  # default to person only (class 0 in COCO)

    # Face Recognition
    FACE_MODEL_NAME: str = "buffalo_l"
    FACE_SIMILARITY_THRESHOLD: float = 0.55
    FACE_MIN_SIZE: int = 20

    # Camera settings
    DEFAULT_CAMERA_INDEX: int = 0
    MAX_CAMERAS: int = 8
    STREAM_FPS: int = 15

    # Alerts
    ALERT_COOLDOWN_SECONDS: int = 30
    MAX_ALERT_HISTORY: int = 10000

    # Storage paths
    FACE_IMAGES_DIR: str = "data/faces"
    MODELS_DIR: str = "data/models"

    # CORS origins
    CORS_ORIGINS: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:8000"

    @property
    def parsed_detect_classes(self) -> List[int]:
        if not self.DETECT_CLASSES:
            return []
        return [int(c.strip()) for c in self.DETECT_CLASSES.split(",") if c.strip().strip().isdigit()]

    @property
    def parsed_cors_origins(self) -> List[str]:
        if not self.CORS_ORIGINS:
            return []
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]

settings = Settings()

# Ensure directories exist upon import
os.makedirs(settings.FACE_IMAGES_DIR, exist_ok=True)
os.makedirs(settings.MODELS_DIR, exist_ok=True)

# Parse SQLite filepath to ensure directory structure exists
if settings.DATABASE_URL.startswith("sqlite+aiosqlite:///"):
    db_path = settings.DATABASE_URL.replace("sqlite+aiosqlite:///", "")
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
