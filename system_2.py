import os
from datetime import datetime

import cv2
import numpy as np


# Paths
base_dir = os.path.dirname(os.path.abspath(__file__))
print("base dir: ",base_dir)
train_path = os.path.join(base_dir, "friends")
models_dir = os.path.abspath(os.path.join(base_dir, "..", "models"))
detector_path = os.path.join(models_dir, "face_detection_yunet_2023mar.onnx")
recognizer_path = os.path.join(models_dir, "face_recognition_sface_2021dec.onnx")

# YuNet detects faces; SFace creates face embeddings
detector = cv2.FaceDetectorYN.create(detector_path,"",(320, 320),score_threshold=0.7)

recognizer = cv2.FaceRecognizerSF.create(recognizer_path,"")

class_names = []
known_embeddings = []


def get_embedding(frame, face):
    aligned_face = recognizer.alignCrop(frame, face)
    embedding = recognizer.feature(aligned_face)
    return embedding.flatten()


# Load and encode all training images
for filename in os.listdir(train_path):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image_path = os.path.join(train_path, filename)
    image = cv2.imread(image_path)

    if image is None:
        continue

    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)

    if faces is None or len(faces) == 0:
        print(f"No face found in {filename}")
        continue

    embedding = get_embedding(image, faces[0])
    known_embeddings.append(embedding)
    class_names.append(os.path.splitext(filename)[0])

print("Loaded:", class_names)

if not known_embeddings:
    raise RuntimeError("No valid training faces were found.")

# Camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open the webcam.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read from the webcam.")
        break

    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)

    if faces is not None:
        for face in faces:
            embedding = get_embedding(frame, face)

            best_score = -1
            best_index = -1

            for index, known_embedding in enumerate(known_embeddings):
                score = recognizer.match(embedding,known_embedding,cv2.FaceRecognizerSF_FR_COSINE)

                if score > best_score:
                    best_score = score
                    best_index = index

            if best_index >= 0 and best_score >= 0.363:
                name = class_names[best_index].upper()
            else:
                name = "UNKNOWN"

            x, y, w, h = face[:4].astype(int)

            cv2.rectangle(frame,(x, y),(x + w, y + h),(0, 255, 0),2)
            cv2.putText(frame,f"{name}  {best_score:.2f}",(x, y - 10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0, 255, 0),2)

    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord("x"):
        break

camera.release()
cv2.destroyAllWindows()
