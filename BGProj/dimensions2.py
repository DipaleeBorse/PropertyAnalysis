import cv2
import numpy as np
import json
from transformers import pipeline
from ultralytics import YOLO
from PIL import Image

# Load models once at module level
print("Loading depth model...")
depth_pipe = pipeline(
    task="depth-estimation",
    model="depth-anything/Depth-Anything-V2-Large-hf"
)

yolo_model = YOLO("yolov8n.pt")

with open("priors.json") as f:
    PRIORS = json.load(f)

REFERENCE_OBJECTS = PRIORS["reference_objects"]

def get_depth_map(image_bgr: np.ndarray) -> np.ndarray:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    result = depth_pipe(pil_image)
    depth = np.array(result["depth"])  # shape: (H, W), relative values
    return depth


def get_scale_factor(
    image_bgr: np.ndarray,
    depth_map: np.ndarray
) -> tuple[float | None, str | None]:
    """
    Detect a known-size object with YOLO and compute
    a scale factor: real_metres / depth_unit.
    Returns (scale_factor, anchor_object_name).
    """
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
            name = yolo_model.names[cls]

            if name not in REFERENCE_OBJECTS:
                continue
            if conf < 0.4:
                continue

            # Box coordinates in image space
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            pixel_height = y2 - y1
            if pixel_height < 20:
                continue  # too small to be reliable

            # Map box to depth map coordinates
            sx = w_depth / w_img
            sy = h_depth / h_img
            dx1 = int(x1 * sx)
            dy1 = int(y1 * sy)
            dx2 = int(x2 * sx)
            dy2 = int(y2 * sy)

            # Average depth value inside the object's bounding box
            region = depth_map[dy1:dy2, dx1:dx2]
            if region.size == 0:
                continue
            avg_depth_value = float(np.median(region))
            if avg_depth_value <= 0:
                continue

            # Known real-world height of this object
            real_height_m = REFERENCE_OBJECTS[name]["height_m"]

            # Scale: how many metres does one depth-unit represent?
            # pixel_height / img_height ≈ real_height / room_depth
            # => room_depth = real_height * img_height / pixel_height
            estimated_depth_m = real_height_m * h_img / pixel_height
            scale_factor = estimated_depth_m / avg_depth_value

            if conf > best_conf:
                best_conf = conf
                best_scale = scale_factor
                best_anchor = name
                print(f"Scale anchor: {name} | conf {conf:.2f} | "
                      f"scale={scale_factor:.4f} m/unit")

    return best_scale, best_anchor


def estimate_dimensions(
    image_bgr: np.ndarray,
    depth_map: np.ndarray,
    scale_factor: float
) -> dict:
    """
    Convert depth map to metric room dimensions using scale factor.
    Returns length, width, height in metres and sq ft.
    """
    h_img, w_img = image_bgr.shape[:2]

    # Convert relative depth to metric
    depth_metric = depth_map * scale_factor

    # --- Room depth (distance from camera to far wall) ---
    # Use 90th percentile of depth values (far wall), 
    # subtract 5th percentile (closest surface to camera)
    room_depth_m = (
        np.percentile(depth_metric, 90) -
        np.percentile(depth_metric, 5)
    )

    # --- Room width ---
    # At the median depth plane, use the horizontal field of view.
    # Assume ~60 degree horizontal FOV (typical phone camera).
    # width = 2 * depth * tan(FOV/2)
    median_depth = np.median(depth_metric)
    fov_horizontal_deg = 60
    fov_rad = np.radians(fov_horizontal_deg / 2)
    room_width_m = 2 * median_depth * np.tan(fov_rad)

    # --- Room height ---
    # Vertical FOV from image aspect ratio
    aspect = h_img / w_img
    fov_vertical_deg = fov_horizontal_deg * aspect
    fov_v_rad = np.radians(fov_vertical_deg / 2)
    room_height_m = 2 * median_depth * np.tan(fov_v_rad)

    # Convert to feet and sq ft
    M_TO_FT = 3.28084
    length_ft = room_depth_m * M_TO_FT
    width_ft = room_width_m * M_TO_FT
    height_ft = room_height_m * M_TO_FT
    area_sqft = length_ft * width_ft

    return {
        "length_m": round(room_depth_m, 2),
        "width_m": round(room_width_m, 2),
        "height_m": round(room_height_m, 2),
        "length_ft": round(length_ft, 1),
        "width_ft": round(width_ft, 1),
        "height_ft": round(height_ft, 1),
        "area_sqft": round(area_sqft, 1),
        "area_sqm": round(room_depth_m * room_width_m, 2)
    }


def run_dimension_stage(image_bgr: np.ndarray) -> dict:
    print("Running depth estimation...")
    depth_map = get_depth_map(image_bgr)

    print("Computing scale anchor...")
    scale_factor, anchor = get_scale_factor(image_bgr, depth_map)

    if scale_factor is None:
        print("WARNING: No anchor object found. Using fallback scale.")
        # Fallback: assume median depth is ~3m (typical Indian room)
        median_raw = np.median(depth_map)
        scale_factor = 3.0 / median_raw if median_raw > 0 else 1.0
        anchor = "fallback_assumption"

    dims = estimate_dimensions(image_bgr, depth_map, scale_factor)
    dims["scale_anchor"] = anchor
    dims["scale_factor"] = round(scale_factor, 6)

    print(f"Dimensions: {dims['length_ft']}ft × "
          f"{dims['width_ft']}ft × {dims['height_ft']}ft")
    print(f"Area: {dims['area_sqft']} sq ft")

    return dims