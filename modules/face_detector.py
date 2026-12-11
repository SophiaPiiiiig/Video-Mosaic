"""Owner B: face detection only; no identity recognition."""
import numpy as np
import mediapipe as mp
import cv2
from .contracts import Box

class FaceDetector:
    def __init__(self, confidence: float = 0.5):
        self.confidence = confidence
        # TODO B: load model once
        self.mp_face_detection = mp.solutions.face_detection

        self.detector = self.mp_face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=self.confidence
        )
    def detect_faces(self, frame: np.ndarray) -> list[Box]:
        boxes = []
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb_frame)
        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x = int(bbox.xmin * width)
                y = int(bbox.ymin * height)
                w = int(bbox.width * width)
                h = int(bbox.height * height)
                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(width, x + w)
                y2 = min(height, y + h)
                new_w = x2 - x1
                new_h = y2 - y1
                if new_w <= 0 or new_h <= 0:
                    continue
                boxes.append((x1, y1, new_w, new_h))
        return boxes
