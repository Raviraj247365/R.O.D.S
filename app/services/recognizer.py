import numpy as np
from insightface.app import FaceAnalysis
from app.config import settings
from app.utils.logger import logger

class FaceRecognizer:
    def __init__(self):
        logger.info(f"Initializing InsightFace with model {settings.FACE_MODEL_NAME}...")
        try:
            # Initialize InsightFace analysis app
            self.app = FaceAnalysis(
                name=settings.FACE_MODEL_NAME,
                root=settings.MODELS_DIR,
                allowed_modules=['detection', 'recognition']
            )
            # ctx_id = -1 uses CPU. Set to 0 to use first GPU if cuda packages are available.
            self.app.prepare(ctx_id=-1, det_size=(640, 640))
            logger.info("InsightFace analyzer prepared successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize InsightFace: {e}")
            raise e

    def extract_face(self, frame: np.ndarray):
        """
        Detects faces in the frame and returns the face structure with largest bbox area.
        
        Args:
            frame (np.ndarray): OpenCV image frame.
            
        Returns:
            Face object or None if no faces detected.
        """
        if frame is None or frame.size == 0:
            return None

        try:
            faces = self.app.get(frame)
            if not faces:
                return None
            # Return face with the largest area (main subject)
            largest_face = max(
                faces, 
                key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])
            )
            return largest_face
        except Exception as e:
            logger.error(f"Error during face extraction: {e}")
            return None

    def get_embedding(self, face_image: np.ndarray) -> np.ndarray | None:
        """
        Extracts 512-dimensional float array embedding from a crop.
        
        Args:
            face_image (np.ndarray): Face crop or full image.
            
        Returns:
            np.ndarray | None: Face embedding if successfully extracted, else None.
        """
        face = self.extract_face(face_image)
        if face is not None and hasattr(face, 'embedding'):
            return face.embedding
        return None

    def compare_embeddings(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Computes cosine similarity between two 512-dimensional facial embedding vectors.
        
        Args:
            emb1, emb2: numpy arrays
            
        Returns:
            float: Cosine similarity score [0.0 - 1.0] (where 1.0 is exact match)
        """
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        similarity = np.dot(emb1, emb2) / (norm1 * norm2)
        return float(similarity)

    def recognize(self, face_embedding: np.ndarray, enrolled_identities: list) -> tuple:
        """
        Compares an extracted embedding against a list of enrolled database embeddings.
        
        Args:
            face_embedding (np.ndarray): 512-dimensional query vector.
            enrolled_identities (list): List of tuples (id, name, 512-dim embedding array)
            
        Returns:
            Tuple[int | None, str, float]: (matched_id, matched_name, similarity_score)
        """
        if face_embedding is None or not enrolled_identities:
            return None, "unknown", 0.0

        best_match_id = None
        best_match_name = "unknown"
        max_similarity = 0.0

        for identity_id, name, db_embedding in enrolled_identities:
            sim = self.compare_embeddings(face_embedding, db_embedding)
            if sim > max_similarity:
                max_similarity = sim
                best_match_id = identity_id
                best_match_name = name

        # Validate against similarity threshold
        if max_similarity >= settings.FACE_SIMILARITY_THRESHOLD:
            return best_match_id, best_match_name, max_similarity

        return None, "unknown", max_similarity
