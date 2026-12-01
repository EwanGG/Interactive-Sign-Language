
"""
Signova - Real Landmark Transformation Tests
Tests translation and uniform scaling
using landmarks extracted from a real photograph.
Authoring support: ChatGPT.
"""

from pathlib import Path
from landmark_demo import (
    load_export,
    normalise,
    mean_distance
)

BASE_DIR = Path(__file__).resolve().parent

# Load real landmark coordinates
original = load_export(BASE_DIR / "hand.json")

# Simulate translation
translated = [
    (x + 100, y + 50)
    for x, y in original
]

# Simulate uniform scaling
scaled = [
    (x * 1.5, y * 1.5)
    for x, y in original
]

# Normalise all datasets
baseline = normalise(original)

translation_error = mean_distance(
    baseline, normalise(translated)
)

scaling_error = mean_distance(
    baseline, normalise(scaled)
)

# Display experimental results
print("REAL LANDMARK TRANSFORMATION TESTS")
print("-" * 45)

print("Translation: 100 pixels X, 50 pixels Y")
print(f"Raw distance: {mean_distance(original, translated):.6f}")
print(f"Normalised distance: {translation_error:.12f}")

print("-" * 45)

print("Scaling factor: 1.5")
print(f"Raw distance: {mean_distance(original, scaled):.6f}")
print(f"Normalised distance: {scaling_error:.12f}")

print("-" * 45)

assert translation_error < 1e-9
print("PASS: Translation invariance")

assert scaling_error < 1e-9
print("PASS: Uniform scaling invariance")

print("ALL REAL DATA TRANSFORMATION TESTS PASSED")
