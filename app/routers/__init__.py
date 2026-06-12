from app.routers.cameras import router as cameras_router
from app.routers.identities import router as identities_router
from app.routers.alerts import router as alerts_router

__all__ = ["cameras_router", "identities_router", "alerts_router"]
