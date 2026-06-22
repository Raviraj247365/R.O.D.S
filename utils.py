import base64
import cv2
import numpy as np
import os
#iammge to base64 it will store the image into a base64 string for easy database storage
def image_to_base64(image_path):
    """
    Converts an image file to a Base64 string.
    Useful for storing or sending images easily.
    """
    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
    return encoded_string

#base64to image converts base64 string back to an opencv image
def base64_to_image(base64_string, save_path=None):
    """
    Converts a Base64 string back into an image.
    If save_path is given, the image will be saved there.
    """
    img_data = base64.b64decode(base64_string)
    np_arr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if save_path:
        cv2.imwrite(save_path, img)

    return img

#ensure directory check if the file is present or not, if not  cretae a file
def ensure_directory(directory):
    """
    Ensures a directory exists; if not, it creates it.
    """
    if not os.path.exists(directory):
        os.makedirs(directory)

#keep face embedding normaalized for better accuracy
def normalize_embedding(embedding):
    """
    Normalize an embedding vector for better comparison accuracy.
    """
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding
    return embedding / norm

#draw boxes and names around recognized faces in video frames
def draw_faces(frame, faces):
    """
    Draws bounding boxes and names on detected faces in a frame.
    """
    for face in faces:
        bbox = face.get("bbox", None)
        name = face.get("name", "Unknown")
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame
