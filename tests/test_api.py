import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from app.main import app
from app.database import get_db, Base

# In-memory SQLite for isolated testing
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

engine = create_async_engine(
    TEST_DATABASE_URL, 
    connect_args={"check_same_thread": False}
)
TestingSessionLocal = async_sessionmaker(
    bind=engine, 
    class_=AsyncSession, 
    expire_on_commit=False
)

# Override FastAPI get_db dependency
async def override_get_db():
    async with TestingSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()

app.dependency_overrides[get_db] = override_get_db

import asyncio

@pytest.fixture(scope="function", autouse=True)
def init_test_db():
    """Create all tables before each test and drop them after."""
    async def _create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            
    async def _drop():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)

    loop = asyncio.new_event_loop()
    loop.run_until_complete(_create())
    loop.close()
    
    yield
    
    loop = asyncio.new_event_loop()
    loop.run_until_complete(_drop())
    loop.close()


def test_cameras_crud_endpoints():
    client = TestClient(app)

    # 1. Verify cameras list is empty initially
    res = client.get("/api/cameras/")
    assert res.status_code == 200
    assert res.json() == []

    # 2. Register camera node (is_active=False to avoid spawning grabber threads in tests)
    payload = {
        "name": "Front Door Gate",
        "stream_url": "0",
        "is_active": False
    }
    res = client.post("/api/cameras/", json=payload)
    assert res.status_code == 201
    data = res.json()
    assert data["name"] == "Front Door Gate"
    assert data["stream_url"] == "0"
    camera_id = data["id"]

    # 3. Retrieve registered camera
    res = client.get(f"/api/cameras/{camera_id}")
    assert res.status_code == 200
    assert res.json()["name"] == "Front Door Gate"

    # 4. Update camera name
    update_payload = {"name": "Backyard Patio"}
    res = client.put(f"/api/cameras/{camera_id}", json=update_payload)
    assert res.status_code == 200
    assert res.json()["name"] == "Backyard Patio"

    # 5. Delete camera node
    res = client.delete(f"/api/cameras/{camera_id}")
    assert res.status_code == 204

    # 6. Verify retrieval fails
    res = client.get(f"/api/cameras/{camera_id}")
    assert res.status_code == 404
