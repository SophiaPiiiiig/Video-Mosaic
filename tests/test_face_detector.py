from pathlib import Path
import numpy as np
import cv2

from modules.face_detector_mediapipe import FaceDetector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_ROOT / "face_text" / "facetext.jpg"


def test_detect_faces_returns_empty_list_for_blank_frame():
    detector = FaceDetector()

    # 建立一張全黑的測試圖片
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    boxes = detector.detect_faces(frame)

    assert boxes == []
def test_detect_faces_boxes_are_valid():
    detector = FaceDetector()

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = detector.detect_faces(frame)

    for box in boxes:
        x, y, w, h = box

        assert len(box) == 4
        assert all(isinstance(value, int) for value in box)
        assert x >= 0
        assert y >= 0
        assert x + w <= 640
        assert y + h <= 480
def test_detect_faces_finds_faces():
    detector = FaceDetector()

    image_data = np.fromfile(str(IMAGE_PATH), dtype=np.uint8)
    frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
    

    assert frame is not None

    boxes = detector.detect_faces(frame)

    assert len(boxes) > 0
    