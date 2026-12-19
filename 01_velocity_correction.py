"""Lesson 1. One coordinate of one flow step. Run with Python 3."""
from math import isclose

# An illustrative noise-to-data path. These numbers are not robot measurements.
noise = -0.30
expert_action = 0.50
time = 0.50
step_size = 0.25

candidate = (1 - time) * noise + time * expert_action
target_velocity = expert_action - noise
base_velocity = 0.55
target_correction = target_velocity - base_velocity

# Two features and one output. We supply the weights by hand for this lesson.
z = (0.80, 0.50)
w = (0.25, 0.10)
predicted_correction = z[0] * w[0] + z[1] * w[1]
corrected_velocity = base_velocity + predicted_correction
next_candidate = candidate + step_size * corrected_velocity

for name, value in [
    ("Current candidate", candidate),
    ("Target velocity", target_velocity),
    ("Frozen base velocity", base_velocity),
    ("Target correction", target_correction),
    ("Predicted correction", predicted_correction),
    ("Corrected velocity", corrected_velocity),
    ("Next candidate", next_candidate),
]:
    print(f"{name:24} {value:.3f}")

# Checks for this particular worked example.
assert isclose(target_correction, 0.25)
assert isclose(predicted_correction, target_correction)
assert isclose(next_candidate, 0.30)
