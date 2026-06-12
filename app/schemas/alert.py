from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional
from app.schemas.camera import CameraResponse
from app.schemas.identity import IdentityResponse

class AlertBase(BaseModel):
    camera_id: int
    identity_id: Optional[int] = None
    label: str = Field(..., max_length=100, examples=["unknown", "John Doe"])
    confidence: float = Field(..., description="Detection or similarity score")
    bbox: str = Field(..., description="JSON serialized array of bounding box coordinates [x_min, y_min, x_max, y_max]")

class AlertCreate(AlertBase):
    pass

class AlertResponse(AlertBase):
    id: int
    created_at: datetime
    camera: Optional[CameraResponse] = None
    identity: Optional[IdentityResponse] = None

    class Config:
        from_attributes = True
