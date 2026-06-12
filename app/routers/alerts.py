import time
import asyncio
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy import select, desc
from typing import List, Optional
from datetime import datetime
from app.database import get_db
from app.models.alert import Alert
from app.schemas.alert import AlertResponse
from app.services.video import video_manager
from app.config import settings
from app.utils.logger import logger

router = APIRouter(prefix="/api/alerts", tags=["Alerts"])

@router.get("/", response_model=List[AlertResponse])
async def list_alerts(
    camera_id: Optional[int] = Query(None),
    label: Optional[str] = Query(None),
    start_date: Optional[datetime] = Query(None),
    end_date: Optional[datetime] = Query(None),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db)
):
    stmt = select(Alert).options(
        selectinload(Alert.camera),
        selectinload(Alert.identity)
    )

    if camera_id is not None:
        stmt = stmt.where(Alert.camera_id == camera_id)
    if label is not None:
        stmt = stmt.where(Alert.label == label)
    if start_date is not None:
        stmt = stmt.where(Alert.created_at >= start_date)
    if end_date is not None:
        stmt = stmt.where(Alert.created_at <= end_date)

    stmt = stmt.order_by(desc(Alert.created_at)).limit(limit).offset(offset)
    result = await db.execute(stmt)
    return result.scalars().all()


@router.websocket("/ws")
async def alerts_websocket(websocket: WebSocket):
    """WebSocket route for streaming real-time alerts."""
    await websocket.accept()
    await video_manager.register_websocket(websocket)
    logger.info("New WebSocket connection registered for real-time alerts.")

    try:
        while True:
            # Keeps the WebSocket open; handles incoming ping/pong and disconnects
            await websocket.receive_text()
    except WebSocketDisconnect:
        logger.info("WebSocket connection closed by client.")
    except Exception as e:
        logger.error(f"WebSocket processing error: {e}")
    finally:
        await video_manager.unregister_websocket(websocket)


def generate_mjpeg_stream(camera_id: int):
    """Generator yielding boundary-separated JPEG frames for camera streams."""
    delay = 1.0 / settings.STREAM_FPS
    while True:
        frame = video_manager.get_processed_frame(camera_id)
        if frame is None:
            # Return placeholder frame if camera capture is starting up
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                placeholder, 
                "Connecting Stream...", 
                (180, 240), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, 
                (255, 255, 255), 
                2
            )
            _, jpeg_bytes = cv2.imencode(".jpg", placeholder)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes.tobytes() + b"\r\n")
            time.sleep(0.5)
            continue

        _, jpeg_bytes = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes.tobytes() + b"\r\n")
        time.sleep(delay)


@router.get("/streams/{camera_id}")
async def get_stream(camera_id: int):
    """Delivers live camera MJPEG feed."""
    # Ensure camera stream is registered and running
    if camera_id not in video_manager.streams:
        # Check if the camera exists in DB to auto-start it
        async with AsyncSessionLocal() as session:
            from app.models.camera import Camera
            res = await session.execute(select(Camera).where(Camera.id == camera_id))
            camera = res.scalar_one_or_none()
            if not camera:
                raise HTTPException(status_code=404, detail="Camera stream not found.")
            
            if camera.is_active:
                video_manager.start_camera(camera.id, camera.name, camera.stream_url)
            else:
                raise HTTPException(status_code=400, detail="Camera stream is inactive. Please start it first.")

    return StreamingResponse(
        generate_mjpeg_stream(camera_id),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
