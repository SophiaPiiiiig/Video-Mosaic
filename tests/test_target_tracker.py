
import numpy as np
import pytest

from modules.target_tracker import (
    TargetTracker,
    TrackerState
)


# ==============================
# 共用測資
# ==============================

FRAME = np.zeros((100, 100, 3), dtype=np.uint8)

TARGET = (10, 10, 20, 20)
OTHER = (60, 60, 20, 20)

FACES = [TARGET, OTHER]


# ==============================
# 模擬 CSRT
# ==============================

class FakeCSRT:

    def __init__(self):
        self.ok = True
        self.box = TARGET

    def init(self, frame, box):
        self.box = box

    def update(self, frame):
        return self.ok, self.box


# ==============================
# 建立測試用 TargetTracker
# ==============================

@pytest.fixture
def tracker(monkeypatch):

    monkeypatch.setattr(
        TargetTracker,
        "_create_tracker",
        lambda self: FakeCSRT()
    )

    return TargetTracker(max_lost_frames=2)


# ==============================
# Test 1：未初始化
# ==============================

def test_uninitialized_tracker_masks_all_detected_faces():

    tracker = TargetTracker()
    result = tracker.track_target(FRAME, FACES)

    assert tracker.state == TrackerState.UNINITIALIZED
    assert not result["tracking_ok"]
    assert result["target_box"] is None
    assert result["mosaic_boxes"] == FACES


# ==============================
# Test 2：手動指定與第一幀
# ==============================

def test_set_target(tracker):

    tracker.set_target(FRAME, TARGET)

    assert tracker.state == TrackerState.TRACKING

    result = tracker.track_target(FRAME, FACES)

    assert result["tracking_ok"]
    assert result["target_box"] == TARGET
    assert result["mosaic_boxes"] == [OTHER]


# ==============================
# Test 3：正常追蹤
# ==============================

def test_continuous_tracking(tracker):

    tracker.set_target(FRAME, TARGET)
    tracker.track_target(FRAME, FACES)

    moved = (13, 10, 20, 20)

    tracker.tracker.box = moved

    result = tracker.track_target(
        FRAME, [moved, OTHER]
    )

    assert tracker.state == TrackerState.TRACKING
    assert result["tracking_ok"]
    assert result["target_box"] == moved
    assert result["mosaic_boxes"] == [OTHER]


# ==============================
# Test 4：追蹤失敗
# ==============================

def test_tracking_failure(tracker):

    tracker.set_target(FRAME, TARGET)
    tracker.track_target(FRAME, FACES)

    tracker.tracker.ok = False

    result = tracker.track_target(FRAME, FACES)

    assert tracker.state == TrackerState.TEMP_LOST
    assert tracker.lost_frames == 1
    assert not result["tracking_ok"]
    assert result["target_box"] is None
    assert result["mosaic_boxes"] == FACES


# ==============================
# Test 5：遺失期限
# ==============================

def test_tracking_timeout(tracker):

    tracker.set_target(FRAME, TARGET)
    tracker.track_target(FRAME, FACES)

    tracker.tracker.ok = False

    # 遺失第 1、2 幀
    for i in range(1, 3):

        result = tracker.track_target(FRAME, FACES)

        assert tracker.state == TrackerState.TEMP_LOST
        assert tracker.lost_frames == i
        assert not result["tracking_ok"]
        assert result["mosaic_boxes"] == FACES

    # 遺失第 3 幀，超過期限
    result = tracker.track_target(FRAME, FACES)

    assert tracker.state == TrackerState.INVALID
    assert tracker.tracker is None
    assert not result["tracking_ok"]
    assert result["mosaic_boxes"] == FACES

    # 失效後不會自行恢復
    result = tracker.track_target(FRAME, FACES)

    assert tracker.state == TrackerState.INVALID
    assert not result["tracking_ok"]
    assert result["mosaic_boxes"] == FACES


# ==============================
# Test 6：期限內恢復
# ==============================

def test_tracking_recovery(tracker, monkeypatch):

    tracker.set_target(FRAME, TARGET)
    tracker.track_target(FRAME, FACES)

    tracker.tracker.ok = False
    tracker.track_target(FRAME, FACES)

    assert tracker.state == TrackerState.TEMP_LOST

    # 模擬恢復演算法成功找到目標
    monkeypatch.setattr(
        tracker,
        "_recover_target",
        lambda frame, faces: 0
    )

    result = tracker.track_target(FRAME, FACES)

    assert tracker.state == TrackerState.TRACKING
    assert tracker.lost_frames == 0
    assert result["tracking_ok"]
    assert result["target_box"] == TARGET
    assert result["mosaic_boxes"] == [OTHER]


# ==============================
# Test 7：失效後重新指定
# ==============================

def test_reselect_target(tracker):

    tracker.set_target(FRAME, TARGET)
    tracker.track_target(FRAME, FACES)

    tracker.tracker.ok = False

    for _ in range(3):
        tracker.track_target(FRAME, FACES)

    assert tracker.state == TrackerState.INVALID

    tracker.set_target(FRAME, OTHER)

    result = tracker.track_target(FRAME, FACES)

    assert tracker.state == TrackerState.TRACKING
    assert result["tracking_ok"]
    assert result["target_box"] == OTHER
    assert result["mosaic_boxes"] == [TARGET]


# ==============================
# Test 8：Reset
# ==============================

def test_reset_tracker(tracker):

    tracker.set_target(FRAME, TARGET)
    tracker.reset_tracker()

    result = tracker.track_target(FRAME, FACES)

    assert tracker.state == TrackerState.UNINITIALIZED
    assert tracker.tracker is None
    assert tracker.target_box is None
    assert tracker.lost_frames == 0
    assert not result["tracking_ok"]
    assert result["mosaic_boxes"] == FACES

def test_iou_identical():
    a = (10, 10, 20, 20)
    assert TargetTracker._iou(a, a) == 1.0


def test_iou_disjoint():
    a = (10, 10, 20, 20)
    b = (60, 60, 20, 20)
    assert TargetTracker._iou(a, b) == 0.0


def test_iou_partial_overlap():
    a = (10, 10, 20, 20)
    b = (20, 10, 20, 20)
    assert TargetTracker._iou(a, b) == pytest.approx(1 / 3)


def test_verify_shifted_target(tracker):
    predicted = (10, 10, 20, 20)
    faces = [(12, 10, 20, 20)]

    assert tracker._verify_target(predicted, faces) == 0


def test_verify_best_candidate(tracker):
    predicted = (10, 10, 20, 20)
    faces = [
        (60, 60, 20, 20),
        (12, 10, 20, 20),
        (18, 10, 20, 20)
    ]

    assert tracker._verify_target(predicted, faces) == 1


def test_verify_low_overlap(tracker):
    predicted = (10, 10, 20, 20)
    faces = [(25, 10, 20, 20)]

    assert tracker._verify_target(predicted, faces) is None


def test_verify_ambiguous_candidates(tracker):
    predicted = (10, 10, 20, 20)
    faces = [
        (9, 10, 20, 20),
        (11, 10, 20, 20)
    ]

    assert tracker._verify_target(predicted, faces) is None


def test_verify_empty_faces(tracker):
    assert tracker._verify_target(TARGET, []) is None