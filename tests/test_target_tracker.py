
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

    #恢復追蹤成功，但仍保留歷史遮蔽
    assert OTHER in result["mosaic_boxes"]
    assert TARGET in result["mosaic_boxes"]

    #等待歷史遮蔽自然過期
    for _ in range(tracker.max_mask_lost_frames):
        result = tracker.track_target(FRAME, FACES)

        assert result["tracking_ok"]
        assert OTHER in result["mosaic_boxes"] 

    #歷史遮蔽過期後，目標正式解除遮蔽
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

def test_features_shape():
    features = TargetTracker._extract_features(
        FRAME, TARGET
    )

    assert features.shape == (4, 4, 2)


def test_appearance_identical():
    a = np.zeros((4, 4, 2))
    b = np.zeros((4, 4, 2))

    assert TargetTracker._appearance_distance(a, b) == 0.0


def test_appearance_different():
    a = np.zeros((4, 4, 2))
    b = np.ones((4, 4, 2))

    assert TargetTracker._appearance_distance(a, b) == 1.0


def test_position_identical():
    assert TargetTracker._position_distance(
        TARGET, TARGET
    ) == 0.0


def test_position_far():
    assert TargetTracker._position_distance(
        TARGET, OTHER
    ) == 1.0


def test_recovery_candidate_valid(tracker):
    tracker.set_target(FRAME, TARGET)

    moved = (12, 10, 20, 20)

    assert tracker._find_recovery_candidate(
        FRAME, [moved]
    ) == 0


def test_recovery_candidate_far(tracker):
    tracker.set_target(FRAME, TARGET)

    assert tracker._find_recovery_candidate(
        FRAME, [OTHER]
    ) is None


def test_recovery_candidate_appearance_mismatch(tracker):
    tracker.set_target(FRAME, TARGET)

    changed = FRAME.copy()
    changed[10:30, 10:30] = 255

    assert tracker._find_recovery_candidate(
        changed, [TARGET]
    ) is None


def test_recovery_candidate_ambiguous(tracker):
    tracker.set_target(FRAME, TARGET)

    faces = [
        (9, 10, 20, 20),
        (11, 10, 20, 20)
    ]

    assert tracker._find_recovery_candidate(
        FRAME, faces
    ) is None


def test_recovery_candidate_empty(tracker):
    tracker.set_target(FRAME, TARGET)

    assert tracker._find_recovery_candidate(
        FRAME, []
    ) is None



def test_recovery_confirmation(tracker):
    tracker.set_target(FRAME, TARGET)

    assert tracker._confirm_recovery(
        FRAME, [TARGET]
    ) is None

    assert tracker.recovery_streak == 1

    assert tracker._confirm_recovery(
        FRAME, [TARGET]
    ) is None

    assert tracker.recovery_streak == 2

    assert tracker._confirm_recovery(
        FRAME, [TARGET]
    ) == 0

    assert tracker.recovery_streak == 3

def test_recovery_confirmation_interrupted(tracker):
    tracker.set_target(FRAME, TARGET)

    tracker._confirm_recovery(FRAME, [TARGET])
    tracker._confirm_recovery(FRAME, [TARGET])

    assert tracker.recovery_streak == 2

    tracker._confirm_recovery(FRAME, [])

    assert tracker.recovery_streak == 0
    assert tracker.recovery_box is None

    assert tracker._confirm_recovery(
        FRAME, [TARGET]
    ) is None

    assert tracker.recovery_streak == 1

def test_recovery_confirmation_discontinuous(
    tracker, monkeypatch
):
    tracker.set_target(FRAME, TARGET)

    monkeypatch.setattr(
        tracker,
        "_find_recovery_candidate",
        lambda frame, faces: 0
    )

    tracker._confirm_recovery(FRAME, [TARGET])
    tracker._confirm_recovery(FRAME, [TARGET])

    assert tracker.recovery_streak == 2

    tracker._confirm_recovery(FRAME, [OTHER])

    assert tracker.recovery_streak == 1
    assert tracker.recovery_box == OTHER

def test_recovery_confirmation_reset(tracker):
    tracker.set_target(FRAME, TARGET)

    tracker._confirm_recovery(FRAME, [TARGET])

    tracker.reset_tracker()

    assert tracker.recovery_streak == 0
    assert tracker.recovery_box is None



def test_mask_history_missing_face(tracker):
    tracker.set_target(FRAME, TARGET)

    result = tracker.track_target(FRAME, FACES)
    assert result["mosaic_boxes"] == [OTHER]

    result = tracker.track_target(FRAME, [TARGET])

    assert result["tracking_ok"]
    assert result["mosaic_boxes"] == [OTHER]


def test_mask_history_timeout(tracker):
    tracker._update_mask_history([OTHER])

    for _ in range(5):
        assert tracker._update_mask_history([]) == [OTHER]

    assert tracker._update_mask_history([]) == []


def test_mask_history_redetection(tracker):
    tracker._update_mask_history([OTHER])
    tracker._update_mask_history([])

    moved = (62, 60, 20, 20)

    result = tracker._update_mask_history([moved])

    assert result == [moved]
    assert tracker.mask_history == [(moved, 0)]


def test_mask_history_reset(tracker):
    tracker._update_mask_history([OTHER])

    tracker.reset_tracker()

    assert tracker.mask_history == []
    assert tracker._update_mask_history([]) == []


def test_mask_history_overlap(tracker):
    tracker._update_mask_history([OTHER])

    overlapping = (65, 60, 20, 20)

    result = tracker._build_result(
        [overlapping],
        exempt_index=0
    )

    assert result["mosaic_boxes"] == [OTHER]

def test_actual_tracking_recovery(tracker):
    frame = FRAME.copy()
    
    # 讓目標與非目標具有不同的外觀特徵
    frame[10:30, 10:30] = 200
    frame[60:80, 60:80] = 50

    # 確認修改結果
    print("TARGET mean:", frame[10:30, 10:30].mean())
    print("OTHER mean:", frame[60:80, 60:80].mean())

    #允許足夠的恢復時間
    tracker.max_lost_frames = 150

    tracker.set_target(frame, TARGET)
    tracker.track_target(frame, FACES)

    #模擬追蹤失敗，目標消失
    tracker.tracker.ok = False 

    for _ in range(90): 
        result = tracker.track_target(frame, [OTHER])

        assert tracker.state == TrackerState.TEMP_LOST 
        assert not result["tracking_ok"]
        assert OTHER in result["mosaic_boxes"]

    #目標重新出現，連續兩幀尚未確認
    for _ in range(2):
        result = tracker.track_target(frame, FACES) 

        assert tracker.state == TrackerState.TEMP_LOST 
        assert not result ["tracking_ok"]
        assert TARGET in result["mosaic_boxes"]
        assert OTHER in result["mosaic_boxes"]

    #第三幀完成恢復確認
    result = tracker.track_target(frame, FACES)

    assert tracker.state == TrackerState.TRACKING 
    assert tracker.lost_frames == 0 
    assert result["tracking_ok"]
    assert result["target_box"] == TARGET 
    assert OTHER in result["mosaic_boxes"]

    # 等待歷史遮蔽過期
    for i in range(tracker.max_mask_lost_frames):
        result = tracker.track_target(frame, FACES)

    assert result["tracking_ok"]
    assert result["mosaic_boxes"] == [OTHER]