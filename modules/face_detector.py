"""Owner B: face detection only; no identity recognition."""
import numpy as np
from .contracts import Box

class FaceDetector:
    def __init__(self, confidence: float = 0.5):
        self.confidence = confidence
        # TODO B: load model once

    def detect_faces(self, frame: np.ndarray) -> list[Box]:
        raise NotImplementedError('B: return all detected face boxes')
    #text
