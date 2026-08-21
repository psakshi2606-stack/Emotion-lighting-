"""
Face detection using OpenCV's pretrained Haar cascade classifier.
Locates face regions in an image frame as the first stage of the pipeline.
"""

import cv2
import numpy as np


class FaceDetector:
    def __init__(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError("Failed to load Haar cascade classifier")

    def detect(self, frame):
        """
        Detects faces in a BGR image frame.
        Returns a list of (x, y, w, h) bounding boxes.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        gray = cv2.equalizeHist(gray)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        return faces

    def crop_face(self, frame, box):
        x, y, w, h = box
        return frame[y:y + h, x:x + w]
