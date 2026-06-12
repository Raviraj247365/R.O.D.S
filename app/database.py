from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase
from app.config import settings

# Async engine config
# check_same_thread=False is safe for sqlite in multi-threaded/async scenarios when using aiosqlite
connect_args = {"check_same_thread": False} if "sqlite" in settings.DATABASE_URL else {}

engine = create_async_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    echo=False
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False
)

class Base(DeclarativeBase):
    pass

async def get_db():
    """FastAPI dependency for async database sessions."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()

async def init_db():
    """Initializes the database and creates tables if they do not exist."""
    async with engine.begin() as conn:
        # Import models to ensure they are registered on the Base metadata
        from app.models.camera import Camera
        from app.models.identity import Identity
        from app.models.alert import Alert
        await conn.run_sync(Base.metadata.create_all)
