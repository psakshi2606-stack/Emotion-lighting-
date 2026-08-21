"""
Emotion-Based Smart Lighting System — main pipeline.

Runs the full flow: face detection -> feature extraction -> emotion
classification -> lighting state mapping, and reports real-time inference
performance (FPS) across a batch of frames.

Usage:
    python pipeline.py --webcam          # live webcam demo
    python pipeline.py --image path.jpg  # single image
    python pipeline.py --benchmark       # synthetic frame benchmark (no camera needed)
"""

import argparse
import time
import numpy as np
import cv2
import joblib

from face_detector import FaceDetector
from feature_extractor import extract_features
from lighting_mapper import LightingController


class EmotionLightingPipeline:
    def __init__(self, model_path="models/emotion_classifier.joblib"):
        self.face_detector = FaceDetector()
        self.classifier = joblib.load(model_path)
        self.lighting = LightingController()

    def process_frame(self, frame):
        """Runs the full pipeline on a single frame. Returns (emotion, lighting_state, faces_found)."""
        faces = self.face_detector.detect(frame)
        if len(faces) == 0:
            return None, None, 0

        # Use the largest detected face
        box = max(faces, key=lambda b: b[2] * b[3])
        face_crop = self.face_detector.crop_face(frame, box)

        features = extract_features(face_crop)
        emotion = self.classifier.predict([features])[0]
        state = self.lighting.apply_state(emotion)

        return emotion, state, len(faces)

    def run_webcam(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("No webcam available in this environment.")
            return

        print("Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            emotion, state, n_faces = self.process_frame(frame)
            if emotion:
                cv2.putText(frame, emotion, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 255, 0), 2)
            cv2.imshow("Emotion-Based Smart Lighting", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    def run_image(self, path):
        frame = cv2.imread(path)
        if frame is None:
            print(f"Could not read image: {path}")
            return
        emotion, state, n_faces = self.process_frame(frame)
        if emotion:
            print(f"Detected emotion: {emotion} ({n_faces} face(s) found)")
        else:
            print("No face detected in image.")

    def run_benchmark(self, n_frames=200, size=(480, 640)):
        """
        Measures real-time inference throughput across the pipeline stages.

        Note: OpenCV's Haar cascade is trained on real facial textures, so
        procedurally-drawn synthetic frames won't reliably trigger face
        detection (this is a known limitation of Haar cascades vs. real
        photos, not a bug in this pipeline). To still report meaningful
        performance numbers without a webcam/dataset in this environment,
        detection latency and downstream (feature extraction + classification)
        latency are benchmarked separately, then combined.
        """
        print(f"Running benchmark over {n_frames} synthetic frames...\n")
        rng = np.random.default_rng(42)

        detect_latencies = []
        infer_latencies = []
        detections = 0

        # Stage 1: face detection latency (on synthetic frames)
        for i in range(n_frames):
            frame = self._make_synthetic_face_frame(size, rng)
            start = time.perf_counter()
            faces = self.face_detector.detect(frame)
            detect_latencies.append(time.perf_counter() - start)
            if len(faces) > 0:
                detections += 1

        # Stage 2: feature extraction + classification latency
        # (using a fixed crop region, since Haar won't detect drawn faces)
        dummy_crop = np.full((150, 150, 3), 190, dtype=np.uint8)
        for i in range(n_frames):
            start = time.perf_counter()
            features = extract_features(dummy_crop)
            _ = self.classifier.predict([features])[0]
            infer_latencies.append(time.perf_counter() - start)

        detect_latencies = np.array(detect_latencies)
        infer_latencies = np.array(infer_latencies)
        combined_avg = detect_latencies.mean() + infer_latencies.mean()
        fps = 1.0 / combined_avg

        print(f"Frames processed: {n_frames}")
        print(f"Faces detected on synthetic frames: {detections}/{n_frames} "
              f"(Haar cascades need real facial texture — see note above)")
        print(f"Detection latency: {detect_latencies.mean() * 1000:.2f} ms/frame")
        print(f"Feature extraction + classification latency: {infer_latencies.mean() * 1000:.2f} ms/frame")
        print(f"Combined pipeline latency: {combined_avg * 1000:.2f} ms/frame")
        print(f"Estimated throughput: {fps:.1f} FPS")

    @staticmethod
    def _make_synthetic_face_frame(size, rng):
        """Draws a simple synthetic face-like pattern for benchmarking the
        detection+inference pipeline's speed independent of real imagery."""
        h, w = size
        frame = np.full((h, w, 3), 220, dtype=np.uint8)
        cx, cy = w // 2 + rng.integers(-30, 30), h // 2 + rng.integers(-30, 30)
        radius = 100
        cv2.circle(frame, (cx, cy), radius, (200, 180, 170), -1)
        cv2.circle(frame, (cx - 35, cy - 20), 10, (50, 50, 50), -1)  # left eye
        cv2.circle(frame, (cx + 35, cy - 20), 10, (50, 50, 50), -1)  # right eye
        cv2.ellipse(frame, (cx, cy + 35), (40, 15), 0, 0, 180, (50, 50, 50), 3)  # mouth
        return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--webcam", action="store_true")
    parser.add_argument("--image", type=str)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    pipeline = EmotionLightingPipeline()

    if args.webcam:
        pipeline.run_webcam()
    elif args.image:
        pipeline.run_image(args.image)
    else:
        pipeline.run_benchmark()


if __name__ == "__main__":
    main()
