"""
debug_yolo.py — fully dynamic, no hardcoded classes.
Gemini looks at the image and tells YOLO-World what to detect.
Run: python debug_yolo.py "input_images\room.jpg"
"""

import cv2
import sys
import json
import os
import tempfile
from ultralytics import YOLO
from google import genai
from google.genai import types

# ── 1. Load image ─────────────────────────────────────────────────────────────
image_path = sys.argv[1] if len(sys.argv) > 1 else r"input_images\room.jpg"
img = cv2.imread(image_path)
print("hi")

if img is None:
    print(f"ERROR: Could not load image at {image_path}")
    sys.exit(1)

print(f"Image loaded: {img.shape[1]}w x {img.shape[0]}h")

# ── 2. Read image as raw bytes directly — no temp file needed ─────────────────
print("\nAsking Gemini to identify objects in the image...")

with open(image_path, "rb") as f:
    raw_bytes = f.read()

client = genai.Client(api_key="AIzaSyBUCyTBkOGgpln1KppdAjJg4KtYGrEvbd4")

response = client.models.generate_content(
    model="gemini-2.5-flash-lite",
    contents=[types.Content(role="user", parts=[
        types.Part.from_bytes(data=raw_bytes, mime_type="image/jpeg"),
        types.Part.from_text(text="""
Look at this image carefully.

List every distinct object or surface type you can see — be specific and use 
simple 1-3 word names that a computer vision model would recognise.

Include:
- Furniture and fixtures
- Storage items (racks, shelves, boxes, crates, bags)
- Appliances and equipment
- Structural elements (door, window, pillar, ceiling, floor)
- People if present
- Any India-specific items (almirah, takhat, gaddha, charpai,
  paan counter, jhula, steel rack, gunny bag, jute sack etc.)

Return ONLY valid JSON — no explanation:
{
  "room_type": "warehouse / shop / clinic / residential / etc",
  "objects": [
    "metal storage rack",
    "blue plastic crate",
    "fluorescent light",
    "concrete floor",
    "glass window"
  ],
  "best_scale_anchor": "the single most reliably-sized object visible",
  "anchor_real_height_m": 1.8
}
""")
    ])],
    config=types.GenerateContentConfig(
        max_output_tokens=500,
        response_mime_type="application/json"
    )
)

gemini_data = json.loads(response.text)

print(f"\nRoom type (Gemini): {gemini_data['room_type']}")
print(f"Best scale anchor:  {gemini_data['best_scale_anchor']} "
      f"({gemini_data['anchor_real_height_m']}m)")
print(f"\nObjects Gemini sees ({len(gemini_data['objects'])}):")
for obj in gemini_data["objects"]:
    print(f"  - {obj}")

detection_classes = gemini_data["objects"]

# ── 3. Run YOLO-World with Gemini's classes ───────────────────────────────────
print(f"\nRunning YOLO-World with {len(detection_classes)} dynamic classes "
      f"at conf=0.10...")

model = YOLO("yolov8x-worldv2.pt")
model.set_classes(detection_classes)

results = model(img, conf=0.10)

# ── 4. Print results table ────────────────────────────────────────────────────
detections = []
for result in results:
    for box in result.boxes:
        cls  = int(box.cls[0])
        conf = float(box.conf[0])
        name = model.names[cls]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        detections.append((conf, name, y2-y1, x2-x1, x1, y1, x2, y2))

detections.sort(reverse=True)

print(f"\n{'Class':<30} {'Conf':>6}  {'H_px':>6}  {'W_px':>6}  Status")
print("-" * 72)

if not detections:
    print("  No objects detected.")
    print("  Tip: Gemini may need more specific class names.")
else:
    for (conf, name, h_px, w_px, x1, y1, x2, y2) in detections:
        if conf >= 0.25:
            status = "✓ usable anchor"
        elif conf >= 0.15:
            status = "~ weak"
        else:
            status = "  skip"
        print(f"{name:<30} {conf:>6.3f}  {h_px:>6}  {w_px:>6}  {status}")

    print(f"\nTotal:          {len(detections)}")
    print(f"Usable (>=0.25): {sum(1 for d in detections if d[0] >= 0.25)}")
    print(f"Weak   (>=0.15): {sum(1 for d in detections if 0.15 <= d[0] < 0.25)}")

# ── 5. Save annotated image ───────────────────────────────────────────────────
os.makedirs("output", exist_ok=True)
annotated = results[0].plot()
cv2.imwrite("output/debug_detections.jpg", annotated)
print(f"\nAnnotated image -> output/debug_detections.jpg")

# ── 6. Save dynamic classes for reference ────────────────────────────────────
debug_output = {
    "room_type":         gemini_data["room_type"],
    "detection_classes": detection_classes,
    "best_scale_anchor": gemini_data["best_scale_anchor"],
    "anchor_height_m":   gemini_data["anchor_real_height_m"],
    "yolo_detections": [
        {"class": d[1], "confidence": round(d[0], 3),
         "height_px": d[2], "width_px": d[3]}
        for d in detections
    ]
}

with open("output/debug_classes.json", "w") as f:
    json.dump(debug_output, f, indent=2)

print("Detection classes  -> output/debug_classes.json")