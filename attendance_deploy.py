"""
Deployable face attendance application.

Run:
    python attendance_deploy.py

Enroll a person from the webcam:
    python attendance_deploy.py --enroll "Student Name"

The application records each enrolled person once per local day in
attendance.csv. Press X to exit.
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from minifasnet_v2 import MiniFASNetV2


BASE_DIR = Path(__file__).resolve().parent
PROJECT_MODELS_DIR = BASE_DIR
SHARED_MODELS_DIR = BASE_DIR.parent / "models"
FACES_DIR = BASE_DIR / "friends"
ATTENDANCE_PATH = BASE_DIR / "attendance.csv"

DETECTOR_FILENAME = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILENAME = "face_recognition_sface_2021dec.onnx"
ANTISPOOF_FILENAME = "2.7_80x80_MiniFASNetV2.pth"


def find_model(filename):
    for directory in (SHARED_MODELS_DIR, PROJECT_MODELS_DIR):
        path = directory / filename
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Required model not found: {filename}. "
        f"Place it in {SHARED_MODELS_DIR} or {PROJECT_MODELS_DIR}."
    )


DETECTOR_PATH = find_model(DETECTOR_FILENAME)
RECOGNIZER_PATH = find_model(RECOGNIZER_FILENAME)
ANTISPOOF_PATH = find_model(ANTISPOOF_FILENAME)


class MiniFASNetSpoofDetector:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MiniFASNetV2()
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Unsupported MiniFASNet checkpoint: {model_path}")

        state_dict = {
            key.removeprefix("module."): value
            for key, value in checkpoint.items()
        }
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, frame, face, scale=2.7):
        x, y, width, height = (float(value) for value in face[:4])
        if width <= 0 or height <= 0:
            return 0.0

        frame_height, frame_width = frame.shape[:2]
        scale = min(
            (frame_height - 1) / height,
            (frame_width - 1) / width,
            scale,
        )

        center_x = x + width / 2.0
        center_y = y + height / 2.0
        left = int(center_x - width * scale / 2.0)
        top = int(center_y - height * scale / 2.0)
        right = int(center_x + width * scale / 2.0)
        bottom = int(center_y + height * scale / 2.0)

        left = max(0, left)
        top = max(0, top)
        right = min(frame_width - 1, right)
        bottom = min(frame_height - 1, bottom)
        if right <= left or bottom <= top:
            return 0.0

        patch = frame[top:bottom + 1, left:right + 1]
        patch = cv2.resize(patch, (80, 80), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(np.ascontiguousarray(patch))
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device, dtype=torch.float32)

        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]

        return float(probabilities[1].item())


class FaceTrack:
    def __init__(self, track_id, box):
        self.track_id = track_id
        self.box = box
        self.live_frames = 0
        self.missed_frames = 0

    def update_liveness(self, live, required_frames):
        self.live_frames = self.live_frames + 1 if live else 0
        return self.live_frames >= required_frames


class FaceTrackManager:
    def __init__(self, max_missed_frames=8):
        self.max_missed_frames = max_missed_frames
        self.tracks = {}
        self.next_track_id = 1

    @staticmethod
    def association_score(first, second):
        ax, ay, aw, ah = first
        bx, by, bw, bh = second

        intersection_width = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
        intersection_height = max(0.0, min(ay + ah, by + bh) - max(ay, by))
        intersection = intersection_width * intersection_height
        union = aw * ah + bw * bh - intersection
        overlap = intersection / union if union > 0.0 else 0.0

        first_center = (ax + aw / 2.0, ay + ah / 2.0)
        second_center = (bx + bw / 2.0, by + bh / 2.0)
        distance = np.hypot(
            first_center[0] - second_center[0],
            first_center[1] - second_center[1],
        )
        distance_limit = max(aw, ah, bw, bh) * 0.75

        if overlap < 0.1 and distance > distance_limit:
            return None

        distance_score = 0.25 * max(0.0, 1.0 - distance / max(distance_limit, 1.0))
        return overlap + distance_score

    def update(self, faces):
        boxes = [tuple(float(value) for value in face[:4]) for face in faces]
        candidates = []

        for face_index, box in enumerate(boxes):
            for track_id, track in self.tracks.items():
                score = self.association_score(box, track.box)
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
                self.tracks[track_id] = FaceTrack(track_id, box)
                assignments[face_index] = track_id
            else:
                track_id = assignments[face_index]
                self.tracks[track_id].box = box
                self.tracks[track_id].missed_frames = 0

        expired = [
            track_id
            for track_id, track in self.tracks.items()
            if track.missed_frames > self.max_missed_frames
        ]
        for track_id in expired:
            del self.tracks[track_id]

        return [self.tracks[assignments[index]] for index in range(len(boxes))]


def create_detector():
    return cv2.FaceDetectorYN.create(
        str(DETECTOR_PATH), "", (320, 320), score_threshold=0.7
    )


def create_recognizer():
    return cv2.FaceRecognizerSF.create(str(RECOGNIZER_PATH), "")


def get_embedding(frame, face, recognizer):
    aligned = recognizer.alignCrop(frame, face)
    return recognizer.feature(aligned).flatten()


def load_enrollments(detector, recognizer):
    FACES_DIR.mkdir(parents=True, exist_ok=True)

    names = []
    embeddings = []
    image_paths = sorted(
        path
        for path in FACES_DIR.iterdir()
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
            print(f"Skipping {image_path.name}: expected exactly one clear face")
            continue

        names.append(image_path.stem)
        embeddings.append(get_embedding(image, faces[0], recognizer))

    if not embeddings:
        raise RuntimeError(
            f"No valid enrollment images found in {FACES_DIR}. "
            "Use --enroll \"Student Name\" to add one."
        )

    print("Loaded enrolled people:", ", ".join(sorted(set(names))))
    return names, embeddings


def match_face(frame, face, recognizer, names, known_embeddings, threshold):
    embedding = get_embedding(frame, face, recognizer)
    scores = [
        float(recognizer.match(embedding, known, cv2.FaceRecognizerSF_FR_COSINE))
        for known in known_embeddings
    ]
    best_index = int(np.argmax(scores))
    best_score = scores[best_index]

    if best_score < threshold:
        return "UNKNOWN", best_score
    return names[best_index], best_score


def load_today_attendance(path, date_text):
    marked_names = set()
    if not path.exists():
        return marked_names

    with path.open("r", newline="", encoding="utf-8-sig") as attendance_file:
        reader = csv.DictReader(attendance_file)
        required = {"date", "time", "name", "similarity"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                "attendance.csv must have date,time,name,similarity columns"
            )
        for row in reader:
            if row.get("date") == date_text:
                marked_names.add(row.get("name", ""))

    return marked_names


def record_attendance(path, name, similarity, marked_names, now):
    date_text = now.strftime("%Y-%m-%d")
    if name in marked_names:
        return "Already recorded today"

    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as attendance_file:
        writer = csv.writer(attendance_file)
        if not file_exists:
            writer.writerow(("date", "time", "name", "similarity"))
        writer.writerow((
            date_text,
            now.strftime("%H:%M:%S"),
            name,
            f"{similarity:.4f}",
        ))
        attendance_file.flush()

    marked_names.add(name)
    return "Attendance recorded"


def enroll_person(detector, recognizer, name, camera_index):
    name = name.strip()
    if not name:
        raise ValueError("Enrollment name cannot be empty")

    FACES_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(character for character in name if character not in '\\/:*?"<>|')
    safe_name = safe_name.strip()
    if not safe_name:
        raise ValueError("Enrollment name contains no usable characters")

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index}")

    print("Position one clear face in the frame.")
    print("Press S to save the enrollment, or X to cancel.")

    saved = False
    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera")

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)

            if faces is not None:
                for face in faces:
                    x, y, box_width, box_height = face[:4].astype(int)
                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + box_width, y + box_height),
                        (0, 255, 0),
                        2,
                    )

            cv2.putText(
                frame,
                f"Enrolling: {safe_name}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Enroll Face", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                if faces is None or len(faces) != 1:
                    print("Enrollment failed: keep exactly one clear face visible")
                    continue

                output_path = FACES_DIR / f"{safe_name}.jpg"
                cv2.imwrite(str(output_path), frame)
                print(f"Saved enrollment: {output_path}")
                saved = True
                break
            if key == ord("x"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return saved


def run_attendance(args):
    detector = create_detector()
    recognizer = create_recognizer()
    anti_spoof = MiniFASNetSpoofDetector(ANTISPOOF_PATH)
    names, known_embeddings = load_enrollments(detector, recognizer)

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    attendance_date = datetime.now().strftime("%Y-%m-%d")
    marked_names = load_today_attendance(ATTENDANCE_PATH, attendance_date)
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
                attendance_date = today
                marked_names = load_today_attendance(ATTENDANCE_PATH, today)

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)
            detected_faces = [] if faces is None else list(faces)
            tracks = face_tracks.update(detected_faces)

            for face, track in zip(detected_faces, tracks):
                live_score = anti_spoof.predict(frame, face)
                is_live = live_score >= args.spoof_threshold
                verified = track.update_liveness(is_live, args.live_frames)

                x, y, box_width, box_height = face[:4].astype(int)
                color = (0, 255, 0) if verified else (0, 165, 255)
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + box_width, y + box_height),
                    color,
                    2,
                )

                if not is_live:
                    label = f"ID {track.track_id}: SPOOF ({live_score:.2f})"
                elif not verified:
                    label = (
                        f"ID {track.track_id}: Checking live "
                        f"({track.live_frames}/{args.live_frames})"
                    )
                else:
                    name, similarity = match_face(
                        frame,
                        face,
                        recognizer,
                        names,
                        known_embeddings,
                        args.recognition_threshold,
                    )
                    if name == "UNKNOWN":
                        label = f"ID {track.track_id}: Unknown ({similarity:.2f})"
                    else:
                        result = record_attendance(
                            ATTENDANCE_PATH,
                            name,
                            similarity,
                            marked_names,
                            now,
                        )
                        label = f"{name}: {result} ({similarity:.2f})"

                cv2.putText(
                    frame,
                    label,
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            cv2.putText(
                frame,
                f"Detected faces: {len(detected_faces)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Deployable Face Attendance", frame)

            if cv2.waitKey(1) & 0xFF == ord("x"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Deployable face attendance system")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument(
        "--recognition-threshold",
        type=float,
        default=0.363,
        help="Minimum SFace cosine similarity",
    )
    parser.add_argument(
        "--spoof-threshold",
        type=float,
        default=0.90,
        help="Minimum MiniFASNet live probability",
    )
    parser.add_argument(
        "--live-frames",
        type=int,
        default=5,
        help="Consecutive live frames required before recognition",
    )
    parser.add_argument(
        "--enroll",
        metavar="NAME",
        help="Open the camera and save a single-face enrollment",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.live_frames < 1:
        raise ValueError("--live-frames must be at least 1")

    detector = create_detector()
    recognizer = create_recognizer()

    if args.enroll:
        if not enroll_person(detector, recognizer, args.enroll, args.camera):
            print("Enrollment cancelled")
            return 0
        print("Enrollment complete")
        return 0

    run_attendance(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
