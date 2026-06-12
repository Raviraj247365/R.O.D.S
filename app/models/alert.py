from datetime import datetime
from sqlalchemy import Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base

class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    camera_id: Mapped[int] = mapped_column(Integer, ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False)
    identity_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("identities.id", ondelete="SET NULL"), nullable=True)
    label: Mapped[str] = mapped_column(String(100), nullable=False)        # E.g. "unknown", "person", "Subject A"
    confidence: Mapped[float] = mapped_column(Float, nullable=False)        # YOLO detection confidence or Face similarity score
    bbox: Mapped[str] = mapped_column(String(100), nullable=False)          # JSON array format: "[x_min, y_min, x_max, y_max]"
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # Relationships
    camera = relationship("Camera", back_populates="alerts")
    identity = relationship("Identity", back_populates="alerts")
