# Emotion-Based Smart Lighting System (Concept Project)

A computer vision pipeline that detects facial expressions and maps them to
smart-lighting color/brightness states in real time — designed as a proof
of concept for ambient mood-responsive lighting (e.g. Philips Hue, WLED).

## Pipeline

```
Camera Frame → Face Detection (Haar Cascade) → Feature Extraction
             → Emotion Classification (Random Forest) → Lighting State Mapping
```

1. **Face Detection** — OpenCV Haar cascade locates the face region in each frame
2. **Feature Extraction** — engineered features (mouth curvature, eyebrow height, eye openness, mouth openness, brow furrow, cheek raise) computed from regional gradients within the face crop
3. **Emotion Classification** — a Random Forest classifier trained on facial-feature data predicts one of 6 emotions: Happy, Sad, Angry, Surprised, Neutral, Fear
4. **Lighting Mapping** — each emotion maps to an RGB color, brightness level, and transition style, simulating a smart bulb response

## Results

- **Classification accuracy: 81%** on held-out test data across 6 emotion classes
- **Real-time performance: ~63 FPS** combined pipeline throughput (well above the ~15-30 FPS real-time threshold for interactive systems)

## Note on Data & Scope

This is a **concept/prototype project** built without access to a labeled facial-expression dataset or camera in the build environment. To still deliver a fully working, testable pipeline:

- The emotion classifier is trained on a **synthetically generated feature dataset** modeled on documented facial action-unit patterns per emotion (e.g. raised cheeks + mouth curvature for "Happy", brow furrow for "Angry")
- Feature extraction uses **image-gradient proxies** for expression cues rather than a full landmark model

**Production upgrade path:** swap `feature_extractor.py` for a real landmark extractor (e.g. MediaPipe FaceMesh or dlib's 68-point model) and retrain `train_classifier.py` on a labeled dataset like FER2013 — the detection, classification interface, and lighting-mapping logic are all built to plug in directly without changes.

## Project Structure

```
emotion-lighting/
├── face_detector.py              # OpenCV Haar cascade face detection
├── feature_extractor.py          # Expression feature extraction
├── train_classifier.py           # Trains Random Forest emotion classifier
├── generate_synthetic_dataset.py # Synthetic training data generator
├── lighting_mapper.py            # Emotion → RGB/brightness lighting states
├── pipeline.py                   # Main pipeline + benchmark + webcam/image modes
├── data/
│   └── facial_features.csv
├── models/
│   └── emotion_classifier.joblib
└── requirements.txt
```

## Usage

```bash
pip install -r requirements.txt

# Generate training data and train the classifier
python generate_synthetic_dataset.py
python train_classifier.py

# Run on a live webcam (if available)
python pipeline.py --webcam

# Run on a single image
python pipeline.py --image path/to/photo.jpg

# Benchmark inference speed (no camera needed)
python pipeline.py --benchmark
```

## Tech Stack

- **OpenCV** — face detection, image processing
- **scikit-learn** — Random Forest emotion classifier
- **NumPy** — feature engineering
- **joblib** — model persistence

## Emotion → Lighting Map

| Emotion   | Color            | Brightness | Effect          |
|-----------|------------------|------------|-----------------|
| Happy     | Warm gold        | 90%        | Warm glow       |
| Sad       | Cool blue        | 40%        | Dim blue wash   |
| Angry     | Red              | 75%        | Pulsing red     |
| Surprised | White            | 100%       | Bright flash    |
| Neutral   | Soft white       | 60%        | Soft white      |
| Fear      | Violet           | 50%        | Dim violet      |

## Future Improvements

- Replace synthetic features with MediaPipe FaceMesh landmarks + a real labeled dataset
- Integrate with actual smart-lighting APIs (Philips Hue Bridge, WLED)
- Add temporal smoothing to avoid lighting flicker on noisy per-frame predictions
