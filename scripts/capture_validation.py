"""Capture a separate, held-out face set for recognition evaluation."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.face import capture_face_images

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("label", help="Registered student ID, or 'unknown' for an unregistered person")
parser.add_argument("--count", type=int, default=10, help="Number of held-out samples to capture (5–30)")
args = parser.parse_args()
if not 5 <= args.count <= 30:
    parser.error("--count must be between 5 and 30")

folder = ROOT / "dataset" / "validation_faces" / args.label
saved = capture_face_images(args.label, folder, args.count)
print(f"Saved {len(saved)} held-out evaluation sample(s) to {folder}")
print("Do not train the model on these validation samples.")
