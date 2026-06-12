import os
import cv2
import uuid
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List
from app.database import get_db
from app.models.identity import Identity
from app.schemas.identity import IdentityResponse
from app.services.video import video_manager
from app.config import settings
from app.utils.logger import logger

router = APIRouter(prefix="/api/identities", tags=["Identities"])

@router.get("/", response_model=List[IdentityResponse])
async def list_identities(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Identity))
    return result.scalars().all()

@router.post("/enroll", response_model=IdentityResponse, status_code=status.HTTP_201_CREATED)
async def enroll_identity(
    name: str = Form(...),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db)
):
    # Read the file upload
    file_bytes = await file.read()
    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupt image file.")

    # Initialize AI models if not already initialized
    video_manager.initialize_services()
    recognizer = video_manager.recognizer

    # Extract Face metadata
    face = recognizer.extract_face(image)
    if face is None or not hasattr(face, "embedding"):
        raise HTTPException(
            status_code=400, 
            detail="No face detected in the image. Please use a clear, frontal headshot."
        )

    # Crop the face region to save as a thumbnail reference
    h, w, _ = image.shape
    bbox = [int(coord) for coord in face.bbox]
    xmin, ymin, xmax, ymax = bbox
    
    # Boundary validation
    xmin, ymin = max(0, xmin), max(0, ymin)
    xmax, ymax = min(w, xmax), min(h, ymax)
    
    face_crop = image[ymin:ymax, xmin:xmax]

    # Save thumbnail file
    filename = f"{uuid.uuid4()}.jpg"
    filepath = os.path.join(settings.FACE_IMAGES_DIR, filename)
    cv2.imwrite(filepath, face_crop)

    # Save identity record
    embedding_bytes = face.embedding.astype(np.float32).tobytes()
    identity = Identity(
        name=name,
        embedding=embedding_bytes,
        image_path=filepath
    )
    
    db.add(identity)
    await db.commit()
    await db.refresh(identity)

    return identity

@router.delete("/{id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_identity(id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Identity).where(Identity.id == id))
    identity = result.scalar_one_or_none()
    if not identity:
        raise HTTPException(status_code=404, detail="Identity not found")

    # Delete local crop thumbnail
    if os.path.exists(identity.image_path):
        try:
            os.remove(identity.image_path)
        except Exception as e:
            logger.error(f"Error deleting file {identity.image_path}: {e}")

    await db.delete(identity)
    await db.commit()
    return None
