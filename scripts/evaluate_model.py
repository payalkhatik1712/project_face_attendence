"""Evaluate the saved LBPH model on separate, manually captured validation images."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.face import DEFAULT_CONFIDENCE_LIMIT, FACE_SIZE, load_model

validation_root = ROOT / "dataset" / "validation_faces"
if not validation_root.is_dir():
    raise SystemExit("No validation set found. Capture held-out images first with scripts/capture_validation.py.")
try:
    recognizer, label_map = load_model(ROOT / "models")
except RuntimeError as error:
    raise SystemExit(str(error)) from error

known_ids = set(label_map.values())
actual: list[str] = []
predicted: list[str] = []
for folder in sorted(path for path in validation_root.iterdir() if path.is_dir()):
    expected = folder.name
    if expected != "unknown" and expected not in known_ids:
        print(f"Skipping {folder.name}: no matching trained student ID.")
        continue
    for image_path in sorted(folder.iterdir()):
        if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Skipping unreadable image: {image_path.name}")
            continue
        sample = cv2.equalizeHist(cv2.resize(image, FACE_SIZE))
        label, confidence = recognizer.predict(sample)
        recognized_id = label_map.get(str(label)) if confidence <= DEFAULT_CONFIDENCE_LIMIT else None
        actual.append(expected)
        predicted.append(recognized_id or "unknown")

if not actual:
    raise SystemExit("No usable held-out images found. Capture samples into labeled validation subfolders.")

labels = sorted(set(actual) | set(predicted))
print(f"Held-out images evaluated: {len(actual)}")
print("These scores describe only this validation set and are not a guarantee of real-world performance.")
print(f"Measured accuracy: {accuracy_score(actual, predicted):.3f}")
print("\nPer-class precision / recall / F1:")
print(classification_report(actual, predicted, labels=labels, zero_division=0))
print("Confusion matrix (rows = actual, columns = predicted):")
print(pd.DataFrame(confusion_matrix(actual, predicted, labels=labels), index=labels, columns=labels))
