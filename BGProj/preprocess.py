import cv2
import numpy as np
from pathlib import Path

def preprocess_images(image_paths: list[str]) -> list[np.ndarray]:
    images = []
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"Could not load: {path}")
            continue

        # Check Blur — reject if too blurry
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < 50:
            print(f"Skipping blurry image ({blur_score:.1f}): {path}")
            continue

        # Resize to standard width for consistent depth estimation
        h, w = img.shape[:2]
        if w > 1280:
            scale = 1280 / w
            img = cv2.resize(img, (1280, int(h * scale)))

        images.append({"path": path, "image": img, "blur_score": blur_score})
        print(f"Loaded: {Path(path).name} | blur score: {blur_score:.1f}")

    return images