"""
Signova - Real Handshape Comparison
Authoring support: ChatGPT.
"""

import math
from pathlib import Path
from landmark_demo import load_export, normalise, mean_distance

BASE_DIR = Path(__file__).resolve().parent

# Load and normalise both hand poses
thumb_down = normalise(
    load_export(BASE_DIR / "hand.json")
)

open_hand = normalise(
    load_export(BASE_DIR / "openhand.json")
)

# Compare fingertip distances
fingertips = {
    "Thumb": 4,
    "Index": 8,
    "Middle": 12,
    "Ring": 16,
    "Pinky": 20
}

print("REAL HANDSHAPE COMPARISON")
print("-" * 55)
print(f"{'Finger':10} {'Thumb down':>12} {'Open hand':>12} {'Difference':>12}")

for finger, index in fingertips.items():
    first = math.dist(thumb_down[0], thumb_down[index])
    second = math.dist(open_hand[0], open_hand[index])
    difference = abs(first - second)

    print(f"{finger:10} {first:12.4f} {second:12.4f} {difference:12.4f}")

distance = mean_distance(thumb_down, open_hand)

print("-" * 55)
print(f"Mean landmark distance: {distance:.6f}")

assert math.isfinite(distance)
assert distance > 0

print("PASS: Different landmark geometries detected")