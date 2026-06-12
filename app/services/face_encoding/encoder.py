import time
from typing import List, Optional
import numpy as np
import cv2
from loguru import logger

try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None

from .schemas import FaceEncodingResult, FrameEncodingResult


class FaceEncoder:
    """
    Face Encoding Engine using InsightFace.
    Converts detected faces into 512-dimensional normalized embeddings.
    Handles internal alignment based on 5 key facial landmarks.
    """

    def __init__(
        self,
        name: str = "buffalo_l",
        providers: Optional[List[str]] = None,
        det_thresh: float = 0.5,
        det_size: tuple = (640, 640)
    ):
        """
        Args:
            name: The model pack name to use (e.g., 'buffalo_l', 'antelopev2').
            providers: List of execution providers (e.g., ['CUDAExecutionProvider', 'CPUExecutionProvider']).
                       If None, defaults to CPU or CUDA if available.
            det_thresh: Confidence threshold for the internal face detector.
            det_size: Input size for the detection model.
        """
        if FaceAnalysis is None:
            raise ImportError("InsightFace package is not installed. Please install it using 'pip install insightface'.")

        if providers is None:
            # Default to checking for CUDA/GPU
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        self.name = name
        self.det_size = det_size

        logger.info(f"Initializing InsightFace model pack '{name}'...")
        # Initialize the FaceAnalysis pipeline
        self.app = FaceAnalysis(name=name, providers=providers)
        
        # Prepare the models
        # Note: ctx_id determines the GPU ID. If < 0, it forces CPU in some versions, 
        # but modern providers handle it automatically.
        self.app.prepare(ctx_id=0, det_thresh=det_thresh, det_size=det_size)
        logger.info("InsightFace initialized successfully.")

    def generate_embeddings(self, frame: np.ndarray) -> FrameEncodingResult:
        """
        Processes an entire frame, detects faces, aligns them, and generates embeddings.
        
        Args:
            frame: OpenCV image array (BGR format).
            
        Returns:
            FrameEncodingResult containing the list of face embeddings and metadata.
        """
        start_time = time.time()
        
        # Run the full pipeline: detection, alignment, and feature extraction
        faces = self.app.get(frame)
        
        encodings = []
        for face in faces:
            # bbox is typically [x1, y1, x2, y2]
            bbox = tuple(float(x) for x in face.bbox)
            
            # 5 facial landmarks used for alignment
            landmarks = [tuple(float(coord) for coord in point) for point in face.kps]
            
            # The normalized 512-D embedding vector
            # We normalize it explicitly just in case, though InsightFace outputs normalized embeddings.
            norm_embedding = face.embedding / np.linalg.norm(face.embedding)
            embedding_list = norm_embedding.tolist()
            
            encodings.append(FaceEncodingResult(
                embedding=embedding_list,
                bbox=bbox,
                landmarks=landmarks,
                confidence=float(face.det_score)
            ))

        latency_ms = (time.time() - start_time) * 1000
        return FrameEncodingResult(encodings=encodings, latency_ms=latency_ms)

    def draw_faces(self, frame: np.ndarray, result: FrameEncodingResult) -> np.ndarray:
        """
        Draws bounding boxes and landmarks for visualizations.
        """
        annotated = frame.copy()
        
        for enc in result.encodings:
            x1, y1, x2, y2 = map(int, enc.bbox)
            
            # Draw bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw score
            label = f"{enc.confidence:.2f}"
            cv2.putText(annotated, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Draw landmarks
            for x, y in enc.landmarks:
                cv2.circle(annotated, (int(x), int(y)), 2, (0, 0, 255), -1)
                
        return annotated
