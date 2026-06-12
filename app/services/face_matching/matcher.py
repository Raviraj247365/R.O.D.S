import numpy as np
from typing import List, Dict, Optional, Tuple
from loguru import logger
from .schemas import MatchResult


class FaceMatcher:
    """
    High-performance in-memory face matching engine using NumPy.
    Designed for real-time cosine similarity search across thousands of vectors.
    Architected to be easily swappable with FAISS in the future.
    """

    def __init__(self, similarity_threshold: float = 0.60):
        """
        Args:
            similarity_threshold: The cosine similarity score required to confidently identify a person.
        """
        self.similarity_threshold = similarity_threshold
        
        # In-memory storage for fast matrix multiplication
        self.embeddings_matrix: Optional[np.ndarray] = None
        
        # Parallel lists to map matrix indices to identity data
        self.identity_ids: List[int] = []
        self.identity_names: List[str] = []
        self.identity_roles: List[str] = []

    def load_from_db_records(self, records: List[Dict]):
        """
        Loads database records into the optimized NumPy matrix.
        Expected record format: 
        {"id": 1, "name": "John Doe", "role": "Employee", "embeddings": [0.1, 0.2, ...]}
        """
        if not records:
            logger.warning("No records provided to load into FaceMatcher.")
            return

        valid_embeddings = []
        
        for record in records:
            emb = record.get("embeddings")
            if not emb or not isinstance(emb, list) or len(emb) == 0:
                continue
                
            self.identity_ids.append(record["id"])
            self.identity_names.append(record["name"])
            self.identity_roles.append(record.get("role", "Unknown"))
            
            # Ensure the embedding is normalized before saving
            np_emb = np.array(emb, dtype=np.float32)
            norm = np.linalg.norm(np_emb)
            if norm > 0:
                np_emb = np_emb / norm
            valid_embeddings.append(np_emb)

        if valid_embeddings:
            # Stack all embeddings into an (N, 512) matrix
            self.embeddings_matrix = np.vstack(valid_embeddings)
            logger.info(f"Loaded {self.embeddings_matrix.shape[0]} embeddings into memory for fast search.")

    def add_identity(self, identity_id: int, name: str, role: str, embedding: List[float]):
        """
        Dynamically adds a single new identity to the matrix without a full reload.
        """
        np_emb = np.array(embedding, dtype=np.float32)
        norm = np.linalg.norm(np_emb)
        if norm > 0:
            np_emb = np_emb / norm
            
        np_emb = np_emb.reshape(1, -1) # Reshape to (1, 512)
        
        if self.embeddings_matrix is None:
            self.embeddings_matrix = np_emb
        else:
            self.embeddings_matrix = np.vstack([self.embeddings_matrix, np_emb])
            
        self.identity_ids.append(identity_id)
        self.identity_names.append(name)
        self.identity_roles.append(role)
        logger.debug(f"Added identity '{name}' (ID: {identity_id}) to memory matrix.")

    def match_face(self, target_embedding: List[float]) -> MatchResult:
        """
        Performs a fast cosine similarity search across the entire known database.
        
        Args:
            target_embedding: The 512-D vector from the live face.
            
        Returns:
            MatchResult indicating the best match or "Unknown".
        """
        if self.embeddings_matrix is None or self.embeddings_matrix.shape[0] == 0:
            # Database is empty
            return MatchResult(
                identity_id=None,
                name="Unknown",
                role="Unknown",
                confidence=0.0,
                is_match=False
            )

        # Ensure target is normalized
        target = np.array(target_embedding, dtype=np.float32)
        norm = np.linalg.norm(target)
        if norm > 0:
            target = target / norm

        # Compute cosine similarity across ALL embeddings simultaneously
        # Since both matrix and target are normalized, dot product == cosine similarity
        similarities = np.dot(self.embeddings_matrix, target)
        
        # Find the index of the highest score
        best_match_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_match_idx])
        
        is_match = best_score >= self.similarity_threshold

        if is_match:
            return MatchResult(
                identity_id=self.identity_ids[best_match_idx],
                name=self.identity_names[best_match_idx],
                role=self.identity_roles[best_match_idx],
                confidence=best_score,
                is_match=True
            )
        else:
            return MatchResult(
                identity_id=None,
                name="Unknown",
                role="Unknown",
                confidence=best_score,
                is_match=False
            )
