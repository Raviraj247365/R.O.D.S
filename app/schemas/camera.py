from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional

class CameraBase(BaseModel):
    name: str = Field(..., max_length=100, examples=["Main Entrance"])
    stream_url: str = Field(..., max_length=255, examples=["0", "rtsp://admin:pass@192.168.1.100:554/stream1"])
    is_active: bool = Field(True)

class CameraCreate(CameraBase):
    pass

class CameraUpdate(BaseModel):
    name: Optional[str] = Field(None, max_length=100)
    stream_url: Optional[str] = Field(None, max_length=255)
    is_active: Optional[bool] = None

class CameraResponse(CameraBase):
    id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True
