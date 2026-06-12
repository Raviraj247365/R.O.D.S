import time
from typing import List, Optional
import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None

from loguru import logger
from .schemas import FaceLandmarkResult, FaceLandmarkFrameResult


class FaceLandmarkDetector:
    """
    Real-time Facial Landmark System using MediaPipe Face Mesh.
    Extracts 468 3D facial landmarks for one or multiple faces.
    """

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        """
        Args:
            static_image_mode: If True, treats input images as a batch of static and possibly unrelated images.
            max_num_faces: Maximum number of faces to detect.
            refine_landmarks: Whether to further refine the landmark coordinates around the eyes and lips.
            min_detection_confidence: Minimum confidence value for face detection to be considered successful.
            min_tracking_confidence: Minimum confidence value for the landmark tracking to be considered successful.
        """
        if mp is None:
            raise ImportError("MediaPipe package is not installed. Please install it using 'pip install mediapipe'.")

        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        logger.info("Initializing MediaPipe Face Mesh...")
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        logger.info("MediaPipe Face Mesh initialized successfully.")

    def extract_landmarks(self, frame: np.ndarray) -> FaceLandmarkFrameResult:
        """
        Process an image frame and extract facial landmarks.
        
        Args:
            frame: OpenCV image array (BGR format).
            
        Returns:
            FaceLandmarkFrameResult containing coordinates for all detected faces.
        """
        start_time = time.time()
        
        # MediaPipe requires RGB format
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # To improve performance, optionally mark the image as not writeable to pass by reference.
        frame_rgb.flags.writeable = False
        results = self.face_mesh.process(frame_rgb)
        frame_rgb.flags.writeable = True
        
        faces = []
        image_rows, image_cols, _ = frame.shape
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                norm_coords = []
                pixel_coords = []
                
                for landmark in face_landmarks.landmark:
                    # Normalized coordinates [0.0, 1.0]
                    norm_coords.append((landmark.x, landmark.y, landmark.z))
                    
                    # Convert to pixel coordinates
                    px_x = min(int(landmark.x * image_cols), image_cols - 1)
                    px_y = min(int(landmark.y * image_rows), image_rows - 1)
                    pixel_coords.append((px_x, px_y))
                
                faces.append(FaceLandmarkResult(
                    normalized_landmarks=norm_coords,
                    pixel_coords=pixel_coords,
                    pixel_landmarks=pixel_coords
                ))

        latency_ms = (time.time() - start_time) * 1000
        return FaceLandmarkFrameResult(faces=faces, latency_ms=latency_ms)

    def draw_landmarks(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw the face mesh tessellation, contours, and irises on the frame.
        Useful for visualization and debugging.
        
        Args:
            frame: OpenCV image array (BGR format).
            
        Returns:
            A new frame with annotations drawn.
        """
        annotated_frame = frame.copy()
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Draw the face mesh tessellation
                self.mp_drawing.draw_landmarks(
                    image=annotated_frame,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
                
                # Draw the face mesh contours
                self.mp_drawing.draw_landmarks(
                    image=annotated_frame,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
                )
                
                # Draw the face mesh irises
                self.mp_drawing.draw_landmarks(
                    image=annotated_frame,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_IRISES,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_iris_connections_style()
                )
                
        return annotated_frame

    def close(self):
        """Clean up the mediapipe resources."""
        self.face_mesh.close()
