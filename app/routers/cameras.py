from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List
from app.database import get_db
from app.models.camera import Camera
from app.schemas.camera import CameraCreate, CameraUpdate, CameraResponse
from app.services.video import video_manager

router = APIRouter(prefix="/api/cameras", tags=["Cameras"])

@router.get("/", response_model=List[CameraResponse])
async def list_cameras(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Camera))
    return result.scalars().all()

@router.post("/", response_model=CameraResponse, status_code=status.HTTP_201_CREATED)
async def create_camera(payload: CameraCreate, db: AsyncSession = Depends(get_db)):
    camera = Camera(**payload.model_dump())
    db.add(camera)
    await db.commit()
    await db.refresh(camera)

    if camera.is_active:
        video_manager.start_camera(camera.id, camera.name, camera.stream_url)

    return camera

@router.get("/{id}", response_model=CameraResponse)
async def get_camera(id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Camera).where(Camera.id == id))
    camera = result.scalar_one_or_none()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    return camera

@router.put("/{id}", response_model=CameraResponse)
async def update_camera(id: int, payload: CameraUpdate, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Camera).where(Camera.id == id))
    camera = result.scalar_one_or_none()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")

    old_url = camera.stream_url
    old_active = camera.is_active

    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(camera, field, value)

    await db.commit()
    await db.refresh(camera)

    # Sync streaming thread status
    if not camera.is_active and old_active:
        video_manager.stop_camera(camera.id)
    elif camera.is_active:
        if old_url != camera.stream_url or not old_active:
            video_manager.start_camera(camera.id, camera.name, camera.stream_url)

    return camera

@router.delete("/{id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_camera(id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Camera).where(Camera.id == id))
    camera = result.scalar_one_or_none()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")

    video_manager.stop_camera(camera.id)
    await db.delete(camera)
    await db.commit()
    return None

@router.post("/{id}/start")
async def start_stream(id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Camera).where(Camera.id == id))
    camera = result.scalar_one_or_none()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")

    camera.is_active = True
    await db.commit()
    video_manager.start_camera(camera.id, camera.name, camera.stream_url)
    return {"message": f"Stream started for camera '{camera.name}'"}

@router.post("/{id}/stop")
async def stop_stream(id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Camera).where(Camera.id == id))
    camera = result.scalar_one_or_none()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")

    camera.is_active = False
    await db.commit()
    video_manager.stop_camera(camera.id)
    return {"message": f"Stream stopped for camera '{camera.name}'"}
