
"""Owner C: track a user-selected region within a continuous shot."""

from enum import Enum, auto

import cv2
import numpy as np

from .contracts import Box, TrackingResult


# ==============================
# FSM 狀態定義
# ==============================

class TrackerState(Enum):
    UNINITIALIZED = auto()
    TRACKING = auto()
    TEMP_LOST = auto()
    INVALID = auto()


class TargetTracker:

    def __init__(self, max_lost_frames: int = 30):

        self.max_lost_frames = max_lost_frames
        self.reset_tracker()

    # ==============================
    # 建立 CSRT 物件
    # ==============================

    def _create_tracker(self):

        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()

        return cv2.legacy.TrackerCSRT_create()

    # ==============================
    # 手動指定目標
    # ==============================

    def set_target(
        self,
        frame: np.ndarray,
        box: Box
    ) -> None:

        self.reset_tracker()

        x, y, w, h = box
        height, width = frame.shape[:2]

        if (
            w <= 0 or h <= 0
            or x < 0 or y < 0
            or x + w > width
            or y + h > height
        ):
            raise ValueError("Invalid target box")

        tracker = self._create_tracker()
        initialized = tracker.init(frame, box)

        # 部分 OpenCV 版本回傳 None，
        # legacy 版本可能回傳 bool。
        if initialized is False:
            raise RuntimeError("CSRT initialization failed")

        self.tracker = tracker
        self.target_box = box
        self.lost_frames = 0
        self.first_frame = True

        self.state = TrackerState.TRACKING

    @staticmethod
    def _iou(a: Box, b: Box) -> float:

        ax, ay, aw, ah = a
        bx, by, bw, bh = b

        # 交集邊界
        left = max(ax, bx)
        top = max(ay, by)
        right = min(ax + aw, bx + bw)
        bottom = min(ay + ah, by + bh)

        # 交集面積
        intersection = (
            max(0, right - left)
            * max(0, bottom - top)
        )

        # 聯集面積
        union = aw * ah + bw * bh - intersection

        return intersection / union if union > 0 else 0.0

    # ==============================
    # 驗證追蹤結果
    # ==============================

    def _verify_target(
        self,
        predicted: Box,
        faces: list[Box]
    ) -> int | None:

        if not faces:
            return None

        scores = [
            self._iou(predicted, face)
            for face in faces
        ]

        ranked = sorted(
            range(len(faces)),
            key=lambda i: scores[i],
            reverse=True
        )

        best = ranked[0]

        # 最低匹配門檻
        if scores[best] < 0.5:
            return None

        # 避免多人交錯時錯誤豁免
        if len(ranked) > 1:

            second = ranked[1]

            if scores[best] - scores[second] < 0.15:
                return None

        return best

    # ==============================
    # 嘗試恢復遺失目標
    # ==============================

    def _recover_target(
        self,
        frame: np.ndarray,
        faces: list[Box]
    ) -> int | None:

        # TODO：後續實作目標恢復演算法。
        # 尚未完成前，不允許自動恢復豁免。

        return None

    # ==============================
    # 產生遮蔽清單
    # ==============================

    def _build_result(
        self,
        faces: list[Box],
        exempt_index: int | None = None
    ) -> TrackingResult:

        return {
            "tracking_ok": exempt_index is not None,

            "target_box": (
                self.target_box
                if exempt_index is not None
                else None
            ),

            "mosaic_boxes": [
                face
                for i, face in enumerate(faces)
                if i != exempt_index
            ]
        }

    # ==============================
    # 逐幀追蹤與 FSM 狀態轉換
    # ==============================

    def track_target(
        self,
        frame: np.ndarray,
        faces: list[Box]
    ) -> TrackingResult:

        # State 1 / State 4
        # 未初始化或已失效

        if self.state in (
            TrackerState.UNINITIALIZED,
            TrackerState.INVALID
        ):
            return self._build_result(faces)

        # State 2
        # 正常追蹤

        if self.state == TrackerState.TRACKING:

            if self.first_frame:
                self.first_frame = False
                ok = True
                predicted = self.target_box

            else:
                ok, predicted = self.tracker.update(frame)

            if ok:
                predicted = tuple(map(int, predicted))

                index = self._verify_target(
                    predicted, faces
                )

                if index is not None:
                    self.target_box = faces[index]
                    self.lost_frames = 0

                    return self._build_result(
                        faces, index
                    )

            # 追蹤失敗或無法可靠驗證
            self.state = TrackerState.TEMP_LOST
            self.lost_frames = 1

            return self._build_result(faces)

        # State 3
        # 暫時遺失

        if self.state == TrackerState.TEMP_LOST:

            self.lost_frames += 1

            if self.lost_frames > self.max_lost_frames:

                self.tracker = None
                self.target_box = None
                self.state = TrackerState.INVALID

                return self._build_result(faces)

            index = self._recover_target(frame, faces)

            if index is not None:

                self.set_target(frame, faces[index])

                # 當前影格已經完成初始化及確認
                self.first_frame = False

                return self._build_result(faces, index)

            return self._build_result(faces)

        return self._build_result(faces)

    # ==============================
    # 重置追蹤器
    # ==============================

    def reset_tracker(self) -> None:

        self.tracker = None
        self.target_box = None
        self.lost_frames = 0
        self.first_frame = False

        self.state = TrackerState.UNINITIALIZED
