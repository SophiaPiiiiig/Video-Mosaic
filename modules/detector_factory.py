"""統一管理人臉偵測模型。"""


class MediaPipeAdapter:

    def __init__(self, confidence=0.5):

        from .face_detector_mediapipe import FaceDetector

        self.model = FaceDetector(
            confidence=confidence
        )

    def detect_faces(self, frame):
        return self.model.detect_faces(frame)

    def close(self):
        self.model.detector.close()


def create_detector(model_type="mediapipe", confidence=0.5):

    if model_type == "mediapipe":

        return MediaPipeAdapter(
            confidence=confidence
        )

    elif model_type == "scrfd":
        from .face_detector_scrfd import EnhancedSCRFDFaceDetector

        return EnhancedSCRFDFaceDetector(
            confidence=confidence
        )

    else:
        raise ValueError(
            f"不支援的模型：{model_type}"
        )