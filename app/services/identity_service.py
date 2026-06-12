from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from app.models.identity import Identity
from app.schemas.identity import IdentityCreate, IdentityUpdate
from typing import List, Optional
import math

class IdentityService:
    @staticmethod
    async def create_identity(db: AsyncSession, identity_in: IdentityCreate) -> Identity:
        db_identity = Identity(
            name=identity_in.name,
            role=identity_in.role,
            embeddings=identity_in.embeddings,
            image_refs=identity_in.image_refs,
            metadata_json=identity_in.metadata_json
        )
        db.add(db_identity)
        await db.commit()
        await db.refresh(db_identity)
        return db_identity

    @staticmethod
    async def get_identity(db: AsyncSession, identity_id: int) -> Optional[Identity]:
        result = await db.execute(select(Identity).filter(Identity.id == identity_id))
        return result.scalars().first()

    @staticmethod
    async def get_identities(db: AsyncSession, skip: int = 0, limit: int = 100) -> List[Identity]:
        result = await db.execute(select(Identity).offset(skip).limit(limit))
        return list(result.scalars().all())

    @staticmethod
    async def update_identity(db: AsyncSession, identity_id: int, identity_in: IdentityUpdate) -> Optional[Identity]:
        db_identity = await IdentityService.get_identity(db, identity_id)
        if not db_identity:
            return None
        
        update_data = identity_in.model_dump(exclude_unset=True)
        for key, value in update_data.items():
            setattr(db_identity, key, value)
            
        await db.commit()
        await db.refresh(db_identity)
        return db_identity

    @staticmethod
    async def delete_identity(db: AsyncSession, identity_id: int) -> bool:
        db_identity = await IdentityService.get_identity(db, identity_id)
        if not db_identity:
            return False
            
        await db.delete(db_identity)
        await db.commit()
        return True

    @staticmethod
    async def find_closest_match(db: AsyncSession, target_embedding: List[float], threshold: float = 0.6) -> Optional[tuple[Identity, float]]:
        """
        Finds the closest matching identity using cosine similarity.
        Note: This loads all identities into memory. For large-scale production, 
        use a vector database or PostgreSQL pgvector.
        """
        result = await db.execute(select(Identity))
        identities = result.scalars().all()
        
        best_match = None
        best_score = -1.0
        
        for identity in identities:
            if not identity.embeddings:
                continue
                
            # Compute cosine similarity
            # Assuming vectors are normalized
            score = sum(a * b for a, b in zip(target_embedding, identity.embeddings))
            
            if score > best_score:
                best_score = score
                best_match = identity
                
        if best_score >= threshold and best_match:
            return best_match, best_score
            
        return None
