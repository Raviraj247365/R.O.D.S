from pydantic import BaseModel, Field
from datetime import datetime
from typing import List, Dict, Optional, Any

class IdentityBase(BaseModel):
    name: str = Field(..., max_length=100, examples=["John Doe"])
    role: str = Field(default="Unknown", max_length=50, examples=["Admin", "Employee"])
    metadata_json: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary metadata for the person")

class IdentityCreate(IdentityBase):
    embeddings: List[float] = Field(..., description="512-dimensional facial embedding vector")
    image_refs: List[str] = Field(default_factory=list, description="List of image paths/urls")

class IdentityUpdate(BaseModel):
    name: Optional[str] = None
    role: Optional[str] = None
    embeddings: Optional[List[float]] = None
    image_refs: Optional[List[str]] = None
    metadata_json: Optional[Dict[str, Any]] = None

class IdentityResponse(IdentityBase):
    id: int
    embeddings: List[float]
    image_refs: List[str]
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

