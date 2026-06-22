from ultralytics import YOLO
import cv2

# Model load karo (yolov8n.pt sabse chota aur fast hai)
# Yeh model 80 alag-alag cheezein pehchaan sakta hai (person, car, boat, etc.)
model = YOLO("yolov8n.pt")

def detect_objects(image_path):
    """
    Ek image mein objects detect karta hai aur unke naam return karta hai.
    """
    frame = cv2.imread(image_path)
    if frame is None:
        return [], None

    # Model se prediction lo
    results = model(frame)
    
    detected_items = []
    
    # Har detection ke result ko check karo
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Class ID (e.g., 0 = person, 2 = car)
            cls_id = int(box.cls[0])
            # Class ka naam
            class_name = model.names[cls_id]
            detected_items.append(class_name)
            
            # Image pe box banao (Optional)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, class_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    print(f"Detected items: {detected_items}")
    
    # Processed image ko save karna (ya return karna)
    processed_image_path = "static/processed/detected_img.jpg" # Ek 'processed' folder bana lena
    cv2.imwrite(processed_image_path, frame)
    
    return detected_items, processed_image_path