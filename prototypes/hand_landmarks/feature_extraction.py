
"""
Signova - Hand Landmark Feature Extraction
Extracts fingertip-to-wrist distances
from normalised real hand landmarks.
Authoring support: ChatGPT.
"""

import math
from pathlib import Path
from landmark_demo import load_export, normalise

BASE_DIR = Path(__file__).resolve().parent

# Load and normalise real landmark data
points = normalise(
    load_export(BASE_DIR / "hand.json")
)

# MediaPipe fingertip landmark indices
fingertips = {
    "Thumb": 4,
    "Index": 8,
    "Middle": 12,
    "Ring": 16,
    "Pinky": 20
}

# Extract fingertip-to-wrist distances
features = {}

for finger, index in fingertips.items():
    distance = math.dist(points[0], points[index])
    features[finger] = distance

# Display results
print("REAL HAND FEATURE EXTRACTION")
print("-" * 40)

for finger, distance in features.items():
    print(f"{finger:10}: {distance:.4f}")

assert len(features) == 5
assert all(
    math.isfinite(value) and value >= 0
    for value in features.values()
)

print("-" * 40)
print("PASS: Five fingertip distance features extracted")
