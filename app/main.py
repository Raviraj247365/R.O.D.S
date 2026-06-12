import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from app.config import settings
from app.database import init_db, AsyncSessionLocal
from app.routers import cameras_router, identities_router, alerts_router
from app.services.video import video_manager
from app.utils.logger import logger

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup Sequence
    logger.info("-------------------- RODS STARTING UP --------------------")
    
    # 1. Initialize DB tables
    logger.info("Initializing database tables...")
    await init_db()

    # 2. Preload YOLO and InsightFace models (ensures models download instantly on boot)
    logger.info("Preloading AI models...")
    try:
        video_manager.initialize_services()
    except Exception as e:
        logger.error(f"Failed to load AI services: {e}")

    # 3. Start active camera streams
    logger.info("Auto-starting active camera streams from DB...")
    async with AsyncSessionLocal() as session:
        from app.models.camera import Camera
        from sqlalchemy import select
        res = await session.execute(select(Camera).where(Camera.is_active == True))
        cameras = res.scalars().all()
        for camera in cameras:
            try:
                video_manager.start_camera(camera.id, camera.name, camera.stream_url)
            except Exception as e:
                logger.error(f"Error auto-starting camera stream '{camera.name}': {e}")

    yield

    # Shutdown Sequence
    logger.info("-------------------- RODS SHUTTING DOWN --------------------")
    video_manager.stop_all()


app = FastAPI(
    title=settings.APP_NAME,
    description="Modular Real-Time Object Detection & Identity Recognition Platform",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.parsed_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Route Mounting
app.include_router(cameras_router)
app.include_router(identities_router)
app.include_router(alerts_router)

# serve web dashboard
@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    dashboard_path = os.path.join("app", "templates", "dashboard.html")
    if os.path.exists(dashboard_path):
        with open(dashboard_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    return HTMLResponse(
        content="<h3>R.O.D.S Dashboard Template Missing. Make sure app/templates/dashboard.html exists.</h3>", 
        status_code=404
    )
