from datetime import datetime
from sqlalchemy import Integer, String, DateTime, JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base

class Identity(Base):
    __tablename__ = "identities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    role: Mapped[str] = mapped_column(String(50), nullable=False, default="Unknown")
    
    # Store the 512-dimensional vector as a JSON array for SQLite compatibility
    # Can be migrated to JSONB or ARRAY for PostgreSQL later.
    embeddings: Mapped[list[float]] = mapped_column(JSON, nullable=False, default=list)
    
    # Store multiple image references
    image_refs: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    
    # Extra metadata
    metadata_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    alerts = relationship("Alert", back_populates="identity")
