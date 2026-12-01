
"""
Signova - Real Hand Landmark Export

Adapted from Ammina's hand detection prototype.
Extended for JSON data export and normalisation testing.
Authoring support: ChatGPT.
"""

import cv2
import mediapipe as mp
import json
from pathlib import Path

# Locate project files
BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "openhand.jpeg"
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
JSON_PATH = BASE_DIR / "openhand.json"
OUTPUT_IMAGE = BASE_DIR / "annotated_openhand.jpeg"
# Load the photograph
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

# Configure MediaPipe Hand Landmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=1
)

with HandLandmarker.create_from_options(options) as landmarker:

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = landmarker.detect(mp_image)

    if result.hand_landmarks:

        landmarks = result.hand_landmarks[0]

        # Check landmark count
        if len(landmarks) != 21:
            raise ValueError("Expected 21 hand landmarks.")

        # Draw landmarks on the photograph
        for landmark in landmarks:
            x = int(landmark.x * image.shape[1])
            y = int(landmark.y * image.shape[0])

            cv2.circle(image, (x, y), 5, (0, 255, 0), -1)

        # Prepare data for the normalisation prototype
        data = {
            "coordinate_system": "image_normalised_xy",
            "image_width": image.shape[1],
            "image_height": image.shape[0],
            "landmarks": [
                [point.x, point.y]
                for point in landmarks
            ]
        }

        # Export coordinates to JSON
        with open(JSON_PATH, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

        # Save the annotated photograph
        if not cv2.imwrite(str(OUTPUT_IMAGE), image):
            raise OSError("Could not save annotated image.")

        print("21 hand landmarks detected successfully!")
        print("JSON file saved:", JSON_PATH)
        print("Annotated image saved:", OUTPUT_IMAGE)

    else:
        print("No hand detected.")
