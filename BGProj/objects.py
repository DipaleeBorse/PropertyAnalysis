# stage5_objects.py — updated to use YOLO-World

from ultralytics import YOLO
from collections import Counter
import numpy as np
import cv2

DETECTION_CLASSES = [
    "door", "window", "person", "chair", "table",
    "refrigerator", "shelf", "rack", "storage rack",
    "cardboard box", "plastic crate", "fire extinguisher",
    "ceiling light", "counter", "pillar"
]

yolo_model = YOLO("yolov8x-worldv2.pt")
yolo_model.set_classes(DETECTION_CLASSES)

# stage5_objects.py

def detect_objects_and_space(image_bgr, dimensions):
    results = yolo_model(
        image_bgr,
        conf=0.20,   # lower threshold
        iou=0.4      # NMS threshold — merges overlapping boxes
    )

    h_img, w_img = image_bgr.shape[:2]
    image_area_px = h_img * w_img

    counter  = Counter()
    boxes_data = []
    
    # Use a mask to avoid double-counting overlapping boxes
    occupied_mask = np.zeros((h_img, w_img), dtype=np.uint8)

    for result in results:
        for box in result.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            name = yolo_model.names[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Paint box onto mask — overlapping areas counted once
            occupied_mask[y1:y2, x1:x2] = 1
            counter[name] += 1
            boxes_data.append({
                "object":     name,
                "confidence": round(conf, 2),
                "box":        [x1, y1, x2, y2]
            })

    occupied_px       = int(occupied_mask.sum())
    occupation_ratio  = min(occupied_px / image_area_px, 1.0)
    total_sqft        = dimensions["area_sqft"]
    occupied_sqft     = round(total_sqft * occupation_ratio, 1)
    free_sqft         = round(total_sqft - occupied_sqft, 1)

    return {
        "objects_detected":    dict(counter),
        "object_details":      boxes_data,
        "total_area_sqft":     total_sqft,
        "occupied_sqft":       occupied_sqft,
        "free_sqft":           free_sqft,
        "utilisation_percent": round(occupation_ratio * 100, 1)
    }




def gemini_space_estimate(image_bgr, room_type: str) -> dict:
    import json, os
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    # Encode numpy array directly to bytes — no temp file needed
    _, buffer = cv2.imencode(".jpg", image_bgr)
    raw_bytes = buffer.tobytes()

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=[types.Content(role="user", parts=[
            types.Part.from_bytes(data=raw_bytes, mime_type="image/jpeg"),
            types.Part.from_text(text=f"""
            This is a {room_type} in India.

            Analyze the space utilisation in this image.
            Count ALL visible objects that occupy floor or wall space.
            Estimate what percentage of the total floor area appears occupied vs free.

            Return ONLY valid JSON:
            {{
            "objects_visible": {{
                "metal storage rack": 4,
                "plastic crate": 20
            }},
            "occupied_percent": 70,
            "free_percent": 30,
            "reasoning": "4 racks spanning full length, crates stacked on all shelves"
            }}
            """)
        ])],
        config=types.GenerateContentConfig(
            max_output_tokens=400,
            response_mime_type="application/json"
        )
    )
    return json.loads(response.text)