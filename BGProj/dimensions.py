# stage4_dimensions.py  — updated get_scale_factor()

from ultralytics import YOLO
import numpy as np
import json
import cv2

with open("priors.json") as f:
    PRIORS = json.load(f)

REFERENCE_OBJECTS = PRIORS["reference_objects"]

DETECTION_CLASSES = [
    "door", "window", "person", "chair", "table",
    "refrigerator", "shelf", "rack", "storage rack",
    "cardboard box", "plastic crate", "fire extinguisher",
    "ceiling light", "counter", "pillar"
]


# Load YOLO-World once
yolo_model = YOLO("yolov8x-worldv2.pt")
yolo_model.set_classes(DETECTION_CLASSES)


def get_scale_factor(image_bgr, depth_map):
    results = yolo_model(image_bgr)
    h_img, w_img = image_bgr.shape[:2]
    h_depth, w_depth = depth_map.shape

    best_scale = None
    best_anchor = None
    best_conf = 0.0

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = yolo_model.names[cls]  # now returns your custom class names

            print(f"  Detected: {name} ({conf:.2f})")

            if name not in REFERENCE_OBJECTS:
                continue
            if conf < 0.3:  # lower threshold for open-vocab model
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            pixel_height = y2 - y1
            if pixel_height < 15:
                continue

            # Map to depth map coords
            sx = w_depth / w_img
            sy = h_depth / h_img
            region = depth_map[int(y1*sy):int(y2*sy), int(x1*sx):int(x2*sx)]
            if region.size == 0:
                continue

            avg_depth_value = float(np.median(region))
            if avg_depth_value <= 0:
                continue

            real_height_m = REFERENCE_OBJECTS[name]["height_m"]
            estimated_depth_m = real_height_m * h_img / pixel_height
            scale_factor = estimated_depth_m / avg_depth_value

            if conf > best_conf:
                best_conf = conf
                best_scale = scale_factor
                best_anchor = name
                print(f"  → Scale anchor: {name} | scale={scale_factor:.4f}")

    return best_scale, best_anchor