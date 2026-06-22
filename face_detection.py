# ==========================================
# models/face_detection.py
# ==========================================
# Handles face detection and recognition using InsightFace

import cv2
import numpy as np
from insightface.app import FaceAnalysis
import os

class FaceDetector:
    def __init__(self, model_dir="models", detection_threshold=0.6):
        # Initialize the InsightFace model
        self.app = FaceAnalysis(name='buffalo_l', root=model_dir)
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        self.threshold = detection_threshold
#init loads the insightface model
    def detect_faces(self, frame):
        #detects faces in the live video frames
        """
        Detects faces in a single image frame.
        Returns list of face bounding boxes, embeddings, and landmarks.
        """
        faces = self.app.get(frame)
        face_data = []
        for face in faces:
            face_data.append({
                "bbox": face.bbox.astype(int),
                "embedding": face.embedding,
                "landmark": face.landmark_2d_106
            })
        return face_data
#recognize_face compares new faces to stored embeddings
    def recognize_face(self, face_embedding, known_faces):
        """
        Compare a detected face embedding with known embeddings from the database.
        """
        min_distance = float("inf")
        best_match = None

        for name, known_embedding in known_faces.items():
            distance = np.linalg.norm(face_embedding - known_embedding)
            if distance < min_distance and distance < self.threshold:
                min_distance = distance
                best_match = name

        return best_match if best_match else "Unknown"
#capturefaceembedding converts a users uploaded image into digital vector for recognition
    def capture_face_embedding(self, image_path):
        """
        Extract face embedding from a stored image.
        """
        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_path}")
            return None

        img = cv2.imread(image_path)
        faces = self.app.get(img)
        if len(faces) == 0:
            print("⚠️ No face detected in image.")
            return None
        return faces[0].embedding
