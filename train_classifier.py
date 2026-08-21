"""
Trains a Random Forest classifier on facial-feature data to classify
expressions into 6 emotion categories, then evaluates held-out accuracy.
"""

import csv
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FEATURE_NAMES = ["mouth_curvature", "eyebrow_height", "eye_openness",
                  "mouth_openness", "brow_furrow", "cheek_raise"]


def load_dataset(path="data/facial_features.csv"):
    X, y = [], []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            X.append([float(row[fn]) for fn in FEATURE_NAMES])
            y.append(row["emotion"])
    return np.array(X), np.array(y)


def train():
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=150, max_depth=8, random_state=42, class_weight="balanced"
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Test accuracy: {acc * 100:.1f}%\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred))

    joblib.dump(clf, "models/emotion_classifier.joblib")
    print("Model saved to models/emotion_classifier.joblib")

    return acc


if __name__ == "__main__":
    train()
