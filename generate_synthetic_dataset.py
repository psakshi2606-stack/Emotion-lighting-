"""
Generates a synthetic facial-feature dataset representing 6 emotion classes.

In a full production system, features would come from real facial landmarks
(e.g. via dlib/mediapipe) extracted from labeled datasets like FER2013.
Since this is a concept project built without dataset/network access, we
simulate landmark-derived features (eyebrow position, mouth curvature, eye
openness, etc.) with class-conditional distributions that mirror how these
features actually behave for each emotion — enough to train and evaluate a
real classifier end-to-end.
"""

import numpy as np
import csv

np.random.seed(42)

EMOTIONS = ["Happy", "Sad", "Angry", "Surprised", "Neutral", "Fear"]

# Feature order: [mouth_curvature, eyebrow_height, eye_openness,
#                 mouth_openness, brow_furrow, cheek_raise]
# Values roughly normalized 0-1. Means below reflect typical AU patterns
# reported in facial-expression literature for each emotion.
EMOTION_PROFILES = {
    "Happy":     {"mean": [0.85, 0.55, 0.60, 0.35, 0.10, 0.80], "std": 0.22},
    "Sad":       {"mean": [0.15, 0.30, 0.35, 0.20, 0.40, 0.15], "std": 0.22},
    "Angry":     {"mean": [0.25, 0.20, 0.55, 0.30, 0.85, 0.10], "std": 0.22},
    "Surprised": {"mean": [0.50, 0.90, 0.90, 0.75, 0.15, 0.30], "std": 0.22},
    "Neutral":   {"mean": [0.50, 0.50, 0.50, 0.15, 0.20, 0.20], "std": 0.18},
    "Fear":      {"mean": [0.30, 0.75, 0.80, 0.55, 0.60, 0.20], "std": 0.22},
}

FEATURE_NAMES = ["mouth_curvature", "eyebrow_height", "eye_openness",
                  "mouth_openness", "brow_furrow", "cheek_raise"]


def generate_dataset(n_per_class=200):
    rows = []
    for emotion in EMOTIONS:
        profile = EMOTION_PROFILES[emotion]
        mean = np.array(profile["mean"])
        std = profile["std"]
        samples = np.random.normal(loc=mean, scale=std, size=(n_per_class, len(mean)))
        samples = np.clip(samples, 0.0, 1.0)
        for row in samples:
            rows.append(list(row) + [emotion])
    np.random.shuffle(rows)
    return rows


def main():
    rows = generate_dataset(n_per_class=200)
    with open("data/facial_features.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FEATURE_NAMES + ["emotion"])
        writer.writerows(rows)
    print(f"Generated {len(rows)} samples across {len(EMOTIONS)} emotion classes")


if __name__ == "__main__":
    main()
