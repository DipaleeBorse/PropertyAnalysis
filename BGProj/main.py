import cv2
import json
from preprocess import preprocess_images
from classify import classify_room
from dimensions2 import run_dimension_stage
from objects import detect_objects_and_space
from objects import gemini_space_estimate

def analyze_property(image_paths: list[str]) -> dict:
    print("\n=== Preprocessing ===")
    print(f"Input images: {image_paths}")

    images = preprocess_images(image_paths)
    if not images:
        return {"error": "No valid images loaded"}

    print("\n=== Room Classification ===")
    room_info = classify_room(images)
    
    print("\n=== Dimension Estimation ===")  
    primary = images[0]["image"]
    dimensions = run_dimension_stage(primary)

    print("\n=== Object Detection & Space ===")
    yolo_space   = detect_objects_and_space(primary, dimensions)
    gemini_space = gemini_space_estimate(primary, room_info["room_type"])
    report = {
            "room_type": room_info["room_type"],
            "description": room_info.get("description"),
            "dimensions": dimensions,
            "space_analysis": gemini_space,
            "scale_anchor_used": dimensions.get("scale_anchor")
    }
    report["space_analysis"] = {
        "objects_detected_yolo":   yolo_space["objects_detected"],
        "objects_detected_gemini": gemini_space["objects_visible"],
        "occupied_percent_yolo":   yolo_space["utilisation_percent"],
        "occupied_percent_gemini": gemini_space["occupied_percent"],
        "utilisation_percent": round(
            (yolo_space["utilisation_percent"] +
            gemini_space["occupied_percent"]) / 2, 1
        ),
        "occupied_sqft": round(
            dimensions["area_sqft"] *
            gemini_space["occupied_percent"] / 100, 1
        ),
        "free_sqft": round(
            dimensions["area_sqft"] *
            gemini_space["free_percent"] / 100, 1
        ),
        "reasoning": gemini_space.get("reasoning")
    }
    #space = detect_objects_and_space(primary, dimensions)

    # Save report
    with open("output/report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== Final Report ===")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    images = [
        r"input_images\warehouse.jpeg",
        # r"input_images\room.jpg",
        # r"input_images\warehouse.jpeg",
        # r"input_images\restaurant.jpeg",
        # r"input_images\clothing_shop.jpeg",
    ]
    analyze_property(images)