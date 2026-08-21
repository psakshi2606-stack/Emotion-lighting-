"""
Extracts engineered features from a detected face region.

For this concept build, feature extraction uses image-derived proxies
(regional intensity gradients and symmetry measures across the mouth,
eyebrow, and eye regions) rather than a full facial-landmark model, since
no landmark model/dataset could be downloaded in this environment. The
downstream classifier and lighting mapper are fully functional and would
plug directly into a real landmark extractor (e.g. mediapipe FaceMesh) as a
drop-in replacement — see README for the production upgrade path.
"""

import cv2
import numpy as np


FEATURE_NAMES = ["mouth_curvature", "eyebrow_height", "eye_openness",
                  "mouth_openness", "brow_furrow", "cheek_raise"]


def extract_features(face_crop):
    """
    Extracts a 6-dim feature vector from a cropped, grayscale-normalized
    face region using regional gradient statistics as expression proxies.
    """
    if face_crop.size == 0:
        return np.zeros(len(FEATURE_NAMES))

    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop
    gray = cv2.resize(gray, (128, 128)).astype(np.float32) / 255.0

    # Define approximate regions of interest within a normalized face crop
    eyebrow_region = gray[20:40, 20:108]
    eye_region = gray[35:55, 20:108]
    mouth_region = gray[85:115, 30:98]
    cheek_region = gray[55:85, 15:113]

    # Vertical gradient magnitude as proxy for eyebrow raise / furrow
    eyebrow_grad = np.mean(np.abs(np.gradient(eyebrow_region, axis=0)))
    brow_furrow = np.std(eyebrow_region)

    # Eye region contrast as proxy for openness
    eye_openness = np.std(eye_region)

    # Mouth region horizontal gradient as proxy for curvature/openness
    mouth_grad_h = np.mean(np.abs(np.gradient(mouth_region, axis=1)))
    mouth_openness = np.mean(mouth_region < np.mean(mouth_region) * 0.8)

    # Cheek brightness variance as proxy for cheek raise (smiling)
    cheek_raise = np.std(cheek_region)

    features = np.array([
        np.clip(mouth_grad_h * 3, 0, 1),
        np.clip(eyebrow_grad * 3, 0, 1),
        np.clip(eye_openness * 4, 0, 1),
        np.clip(mouth_openness, 0, 1),
        np.clip(brow_furrow * 4, 0, 1),
        np.clip(cheek_raise * 4, 0, 1),
    ])
    return features
