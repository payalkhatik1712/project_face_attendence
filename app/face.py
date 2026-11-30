"""OpenCV LBPH face capture, model training, and local webcam attendance loop."""

import json
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

FACE_SIZE = (200, 200)
DEFAULT_CONFIDENCE_LIMIT = 70.0


def _face_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError("OpenCV could not load its frontal-face detector file.")
    return detector


def _recognizer():
    """Get OpenCV's LBPH implementation (provided by opencv-contrib-python)."""
    face_api = getattr(cv2, "face", None)
    if face_api is None or not hasattr(face_api, "LBPHFaceRecognizer_create"):
        raise RuntimeError("LBPH is unavailable. Install opencv-contrib-python in this environment.")
    return face_api.LBPHFaceRecognizer_create()


def capture_face_images(student_id: str, student_folder: Path, count: int = 10) -> list[Path]:
    """Open the camera and save face crops when the user presses Space."""
    student_folder.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open the webcam. Check macOS Camera permission and close other camera apps.")

    detector = _face_detector()
    saved: list[Path] = []
    try:
        while len(saved) < count:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("The webcam opened but did not return an image.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
            for x, y, w, h in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (64, 210, 150), 2)
            cv2.putText(frame, f"{student_id}: {len(saved)}/{count}  Space=save  Q=quit", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
            cv2.imshow("Capture student face", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 32 and len(faces) > 0:
                x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
                crop = gray[y:y + h, x:x + w]
                crop = cv2.resize(crop, FACE_SIZE)
                crop = cv2.equalizeHist(crop)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                path = student_folder / f"face_{stamp}_{len(saved) + 1:03d}.png"
                if cv2.imwrite(str(path), crop):
                    saved.append(path)
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return saved


def train_lbph(dataset_root: Path, model_dir: Path) -> int:
    """Train LBPH from student subfolders and write model + label map."""
    images: list[np.ndarray] = []
    labels: list[int] = []
    label_map: dict[str, str] = {}
    for student_folder in sorted(dataset_root.iterdir()):
        if not student_folder.is_dir():
            continue
        student_id = student_folder.name
        student_images: list[np.ndarray] = []
        for image_path in sorted(student_folder.glob("*.png")):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            # Capture already saved a detected face crop; keep the same framing at training and prediction.
            student_images.append(cv2.equalizeHist(cv2.resize(image, FACE_SIZE)))
        if student_images:
            label = len(label_map)
            images.extend(student_images)
            labels.extend([label] * len(student_images))
            label_map[str(label)] = student_id

    if len(images) < 2 or len(set(labels)) < 1:
        raise RuntimeError("Capture at least two usable face images before training the model.")
    recognizer = _recognizer()
    recognizer.train(images, np.asarray(labels, dtype=np.int32))
    model_dir.mkdir(parents=True, exist_ok=True)
    recognizer.write(str(model_dir / "lbph_model.yml"))
    (model_dir / "labels.json").write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    return len(images)


def load_model(model_dir: Path):
    model_path = model_dir / "lbph_model.yml"
    labels_path = model_dir / "labels.json"
    if not model_path.exists() or not labels_path.exists():
        raise RuntimeError("No trained model found. Capture face images and train the model first.")
    recognizer = _recognizer()
    recognizer.read(str(model_path))
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    return recognizer, labels


def run_attendance_camera(
    recognizer,
    labels: dict[str, str],
    on_recognized: Callable[[str], str],
    on_started: Callable[[], None] | None = None,
    confidence_limit: float = DEFAULT_CONFIDENCE_LIMIT,
) -> list[str]:
    """Show a local camera window; return IDs that were recognized in this run."""
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open the webcam. Check macOS Camera permission and close other camera apps.")
    detector = _face_detector()
    if on_started is not None:
        on_started()
    recognized: list[str] = []
    display_status = "Press Q to finish"
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("The webcam opened but did not return an image.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
            for x, y, w, h in faces:
                sample = cv2.equalizeHist(cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE))
                label, confidence = recognizer.predict(sample)
                student_id = labels.get(str(label)) if confidence <= confidence_limit else None
                if student_id:
                    if student_id not in recognized:
                        display_status = on_recognized(student_id)
                        recognized.append(student_id)
                    text = f"{student_id} | {display_status} ({confidence:.0f})"
                    color = (64, 210, 150)
                else:
                    text, color = "Unknown", (70, 90, 245)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, text, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
            cv2.putText(frame, "Attendance camera - Q to finish", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2)
            cv2.imshow("Mark attendance", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return recognized
