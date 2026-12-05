"""Standalone face attendance using MiniFASNetV2 anti-spoof inference.

Place one clear face image per person in ``friends`` beside this file. Keep
the YuNet, SFace, and MiniFASNetV2 models in the sibling ``models`` folder.
Install ``requirements.txt``, run ``python attendance_system.py``, and press
X to quit. Attendance is recorded once per person per local day in
``attendance.csv``. MiniFASNet is a research model; validate its threshold and
performance with the cameras and attack types used in your environment.
"""

import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from minifasnet_v2 import MiniFASNetV2


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR.parent / "models"
FACES_DIR = BASE_DIR / "friends"
DETECTOR_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
ANTISPOOF_PATH = MODELS_DIR / "2.7_80x80_MiniFASNetV2.pth"
ATTENDANCE_PATH = BASE_DIR / "attendance.csv"
CAMERA_INDEX = 0
RECOGNITION_THRESHOLD = 0.363
ANTISPOOF_LIVE_CLASS = 1
ANTISPOOF_LIVE_THRESHOLD = 0.90
ANTISPOOF_REQUIRED_FRAMES = 5
ANTISPOOF_FACE_SCALE = 2.7


class MiniFASNetAntiSpoof:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MiniFASNetV2()
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Unsupported MiniFASNet checkpoint: {model_path}")

        state_dict = {
            key.removeprefix("module."): value for key, value in checkpoint.items()
        }
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, frame, face):
        x, y, width, height = (float(value) for value in face[:4])
        if width <= 0 or height <= 0:
            return 0, 0.0

        frame_height, frame_width = frame.shape[:2]
        scale = min((frame_height - 1) / height,
                    (frame_width - 1) / width, ANTISPOOF_FACE_SCALE)
        center_x = x + width / 2
        center_y = y + height / 2
        left = int(center_x - width * scale / 2)
        top = int(center_y - height * scale / 2)
        right = int(center_x + width * scale / 2)
        bottom = int(center_y + height * scale / 2)

        if left < 0:
            right -= left
            left = 0
        if top < 0:
            bottom -= top
            top = 0
        if right > frame_width - 1:
            left -= right - frame_width + 1
            right = frame_width - 1
        if bottom > frame_height - 1:
            top -= bottom - frame_height + 1
            bottom = frame_height - 1

        left = max(left, 0)
        top = max(top, 0)
        if right <= left or bottom <= top:
            return 0, 0.0

        # The checkpoint's ToTensor transform keeps image values in [0, 255].
        face_patch = frame[top:bottom + 1, left:right + 1]
        patch = cv2.resize(face_patch, (80, 80), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(np.ascontiguousarray(patch))
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)

        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        label = int(torch.argmax(probabilities).item())
        return label, float(probabilities[ANTISPOOF_LIVE_CLASS].item())


class FaceTrack:
    def __init__(self, box, track_id):
        self.track_id = track_id
        self.box = box
        self.consecutive_live_frames = 0
        self.missed_frames = 0

    def update_liveness(self, is_live):
        if is_live:
            self.consecutive_live_frames += 1
        else:
            self.consecutive_live_frames = 0
        return self.consecutive_live_frames >= ANTISPOOF_REQUIRED_FRAMES


class FaceTrackManager:
    """Associate detections across frames and maintain independent live streaks."""

    def __init__(self, max_missed_frames=8):
        self.max_missed_frames = max_missed_frames
        self.tracks = {}
        self.next_track_id = 1

    @staticmethod
    def _association_score(first, second):
        ax, ay, aw, ah = first
        bx, by, bw, bh = second
        intersection_width = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
        intersection_height = max(0.0, min(ay + ah, by + bh) - max(ay, by))
        intersection = intersection_width * intersection_height
        union = aw * ah + bw * bh - intersection
        overlap = intersection / union if union > 0 else 0.0

        first_center = (ax + aw / 2, ay + ah / 2)
        second_center = (bx + bw / 2, by + bh / 2)
        distance = np.hypot(first_center[0] - second_center[0],
                            first_center[1] - second_center[1])
        distance_limit = max(aw, ah, bw, bh) * 0.75
        if overlap < 0.1 and distance > distance_limit:
            return None
        return overlap + 0.25 * max(0.0, 1.0 - distance / max(distance_limit, 1.0))

    def update(self, faces):
        boxes = [tuple(float(value) for value in face[:4]) for face in faces]
        candidates = []
        for face_index, box in enumerate(boxes):
            for track_id, track in self.tracks.items():
                score = self._association_score(box, track.box)
                if score is not None:
                    candidates.append((score, face_index, track_id))

        candidates.sort(reverse=True)
        assignments = {}
        used_tracks = set()
        for _, face_index, track_id in candidates:
            if face_index not in assignments and track_id not in used_tracks:
                assignments[face_index] = track_id
                used_tracks.add(track_id)

        for track in self.tracks.values():
            if track.track_id not in used_tracks:
                track.missed_frames += 1

        for face_index, box in enumerate(boxes):
            if face_index not in assignments:
                track_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[track_id] = FaceTrack(box, track_id)
                assignments[face_index] = track_id
            else:
                track_id = assignments[face_index]
                self.tracks[track_id].box = box
                self.tracks[track_id].missed_frames = 0

        expired = [
            track_id for track_id, track in self.tracks.items()
            if track.missed_frames > self.max_missed_frames
        ]
        for track_id in expired:
            del self.tracks[track_id]

        return [self.tracks[assignments[index]] for index in range(len(boxes))]


def require_models():
    for model_path in (DETECTOR_PATH, RECOGNIZER_PATH, ANTISPOOF_PATH):
        if not model_path.is_file():
            raise FileNotFoundError(f"Required face model not found: {model_path}")


def load_enrollments(detector, recognizer):
    if not FACES_DIR.is_dir():
        raise FileNotFoundError(f"Enrollment folder not found: {FACES_DIR}")

    names = []
    embeddings = []
    image_paths = sorted(
        path for path in FACES_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping unreadable enrollment image: {image_path.name}")
            continue

        height, width = image.shape[:2]
        detector.setInputSize((width, height))
        _, faces = detector.detect(image)
        if faces is None or len(faces) != 1:
            print(f"Skipping {image_path.name}: expected exactly one detectable face")
            continue

        aligned_face = recognizer.alignCrop(image, faces[0])
        embeddings.append(recognizer.feature(aligned_face))
        names.append(image_path.stem)

    if not embeddings:
        raise RuntimeError(f"No valid enrollment images found in {FACES_DIR}")

    print("Loaded enrolled people:", ", ".join(names))
    return names, embeddings


def load_today_attendance(path, today):
    marked_names = set()
    if not path.exists():
        return marked_names

    with path.open("r", newline="", encoding="utf-8-sig") as attendance_file:
        reader = csv.DictReader(attendance_file)
        required_columns = {"date", "time", "name", "similarity"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(f"Attendance file must contain columns: {', '.join(sorted(required_columns))}")
        for row in reader:
            if row.get("date") == today:
                marked_names.add(row.get("name", ""))

    return marked_names


def record_attendance(path, name, similarity, marked_names, now=None):
    now = datetime.now() if now is None else now
    date_text = now.strftime("%Y-%m-%d")
    if name in marked_names:
        return "Already recorded today"

    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as attendance_file:
        writer = csv.writer(attendance_file)
        if not file_exists:
            writer.writerow(("date", "time", "name", "similarity"))
        writer.writerow((date_text, now.strftime("%H:%M:%S"), name, f"{similarity:.4f}"))
        attendance_file.flush()

    marked_names.add(name)
    return "Attendance recorded"


def match_face(frame, face, recognizer, names, known_embeddings):
    aligned_face = recognizer.alignCrop(frame, face)
    embedding = recognizer.feature(aligned_face)
    scores = [
        float(recognizer.match(embedding, known_embedding,
                               cv2.FaceRecognizerSF_FR_COSINE))
        for known_embedding in known_embeddings
    ]
    best_index = int(np.argmax(scores))
    best_score = scores[best_index]
    if best_score < RECOGNITION_THRESHOLD:
        return "UNKNOWN", best_score
    return names[best_index], best_score


def run_attendance_system():
    require_models()
    detector = cv2.FaceDetectorYN.create(
        str(DETECTOR_PATH), "", (320, 320), score_threshold=0.7
    )
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_PATH), "")
    anti_spoof = MiniFASNetAntiSpoof(ANTISPOOF_PATH)
    names, known_embeddings = load_enrollments(detector, recognizer)
    attendance_date = datetime.now().strftime("%Y-%m-%d")
    marked_names = load_today_attendance(ATTENDANCE_PATH, attendance_date)
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {CAMERA_INDEX}")

    face_tracks = FaceTrackManager()
    print("Attendance system ready. Press X in the camera window to exit.")
    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera")

            now = datetime.now()
            today = now.strftime("%Y-%m-%d")
            if today != attendance_date:
                marked_names = load_today_attendance(ATTENDANCE_PATH, today)
                attendance_date = today

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)
            detected_faces = [] if faces is None else list(faces)
            tracks = face_tracks.update(detected_faces)
            status = f"Detected faces: {len(detected_faces)}"

            for face, track in zip(detected_faces, tracks):
                label_index, live_score = anti_spoof.predict(frame, face)
                is_live = (label_index == ANTISPOOF_LIVE_CLASS and
                           live_score >= ANTISPOOF_LIVE_THRESHOLD)
                verified = track.update_liveness(is_live)
                x, y, face_width, face_height = face[:4].astype(int)
                color = (0, 255, 0) if verified else (0, 165, 255)
                cv2.rectangle(frame, (x, y), (x + face_width, y + face_height), color, 2)

                if not is_live:
                    label = f"ID {track.track_id}: SPOOF ({live_score:.2f})"
                elif not verified:
                    label = (f"ID {track.track_id}: Checking live "
                             f"({track.consecutive_live_frames}/{ANTISPOOF_REQUIRED_FRAMES})")
                else:
                    name, similarity = match_face(
                        frame, face, recognizer, names, known_embeddings
                    )
                    if name == "UNKNOWN":
                        label = f"ID {track.track_id}: Unknown ({similarity:.2f})"
                    else:
                        result = record_attendance(
                            ATTENDANCE_PATH, name, similarity, marked_names, now
                        )
                        label = f"{name}: {result} ({similarity:.2f})"

                cv2.putText(frame, label, (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            cv2.imshow("Face Attendance", frame)
            if cv2.waitKey(1) & 0xFF == ord("x"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_attendance_system()