import os
import sys
from flask import Flask, render_template, request, jsonify
from datetime import datetime
from werkzeug.utils import secure_filename

# --- Hamaare custom modules ---
# Path fix (jaisa pehle bataya)
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from face_detection import FaceRecognition  # Yeh aapki file se aayega
from object_detection import detect_objects # Yeh nayi YOLO file se aayega
from utils.database_manager import insert_log, fetch_logs

# --- Initialize App ---
app = Flask(__name__)

# --- Folder Paths ---
UPLOAD_FOLDER = "static/uploads"
PROCESSED_FOLDER = "static/processed"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True) # Yeh folder bhi bana lo

# --- Initialize Models ---
# (Aapka face recognition model yahaan load hoga)
# face_recognizer = FaceRecognition() 
# print("Face Recognition model loaded.")

print("Loading YOLO model...")
# (YOLO model 'detect_objects' function ke andar hi load ho raha hai, toh yahaan zaroorat nahi)
print("YOLO model ready.")


# --- Routes ---

@app.route('/')
def index():
    """Home page dikhata hai."""
    return render_template('index.html') # Aapka index.html template

@app.route('/upload', methods=['POST'])
def upload_file():
    """Image upload handle karta hai aur analysis karta hai."""
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if file:
        # File ko save karo
        filename = secure_filename(file.filename)
        image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(image_path)
        print(f"File saved to {image_path}")

        # --- YAHI HAI MAIN LOGIC ---
        
        # 1. Object Detection (YOLO)
        # Yeh function aapko objects ki list (e.g., ['person', 'car']) 
        # aur processed image ka path dega
        detected_objects_list, processed_image_path = detect_objects(image_path)
        
        # 2. Face Recognition (InsightFace)
        # Yahaan aap apna face recognition wala function call karoge
        # (Maine abhi ke liye dummy data daala hai)
        # detected_faces = face_recognizer.find_faces(image_path) 
        detected_faces = ["Unknown Person 1", "Maybe 'Priya'"] # Example data

        # 3. Log to Database
        log_message = f"Detected: {', '.join(detected_objects_list)}. Faces: {', '.join(detected_faces)}"
        insert_log(log_message, image_path, datetime.now()) # Aapka database function
        
        # 4. Result vapas bhejo
        return jsonify({
            "message": "Analysis Complete",
            "detected_objects": detected_objects_list,
            "identified_faces": detected_faces,
            "original_image": f"/{image_path}",
            "processed_image": f"/{processed_image_path}" # Box waali image
        })

    return jsonify({"error": "Unknown error"}), 500

if __name__ == '__main__':
    app.run(debug=True)