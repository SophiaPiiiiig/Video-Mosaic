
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

    def __init__(self, max_lost_frames: int = 150):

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
        self.target_features = self._extract_features(frame, box)
        self.lost_frames = 0
        self.first_frame = True

        self.state = TrackerState.TRACKING

    @staticmethod
    def _extract_features(
        frame: np.ndarray,
        box: Box
    ) -> np.ndarray | None:

        x, y, w, h = box
        height, width = frame.shape[:2]

        if w <= 0 or h <= 0:
            return None

        roi = frame[
            max(0, y):min(height, y + h),
            max(0, x):min(width, x + w)
        ]

        if roi.size == 0:
            return None

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        resized = cv2.resize(gray, (64, 64))

        blocks = resized.reshape(
            4, 16, 4, 16
        ).transpose(0, 2, 1, 3)

        means = blocks.mean(axis=(2, 3)) / 255.0
        stds = blocks.std(axis=(2, 3)) / 127.5

        return np.stack((means, stds), axis=-1)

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

   

    @staticmethod
    def _appearance_distance(
        a: np.ndarray,
        b: np.ndarray
    ) -> float:

        return float(
            np.sqrt(np.mean((a - b) ** 2))
        )

    @staticmethod
    def _position_distance(a: Box, b: Box) -> float:

        ax, ay, aw, ah = a
        bx, by, bw, bh = b

        acx = ax + aw / 2
        acy = ay + ah / 2

        bcx = bx + bw / 2
        bcy = by + bh / 2

        distance = np.hypot(acx - bcx, acy - bcy)

        scale = (
            np.hypot(aw, ah) +
            np.hypot(bw, bh)
        ) / 2

        if scale <= 0:
            return 1.0

        return min(1.0, float(distance / scale))

    # ==============================
    # 嘗試恢復遺失目標
    # ==============================
    def _find_recovery_candidate(
        self,
        frame: np.ndarray,
        faces: list[Box]
    ) -> int | None:

        if self.target_features is None:
            return None

        if self.target_box is None:
            return None

        candidates = []
        # 隨遺失時間降低位置資訊的可信度
        decay_frames = max(1, self.max_lost_frames / 5)
        ratio = min(1.0, self.lost_frames / decay_frames)

        w_pos = 0.2 * (1.0 - ratio)
        w_app = 1.0 - w_pos

        position_limit = 0.5 + 0.5 * ratio

        for i, face in enumerate(faces):

            features = self._extract_features(frame, face)

            if features is None:
                continue

            appearance = self._appearance_distance(
                self.target_features,
                features
            )

            position = self._position_distance(
                self.target_box,
                face
            )

            cost = w_app * appearance + w_pos * position
            candidates.append((cost, i, appearance, position))

        if not candidates:
            return None

        candidates.sort()

        cost, index, appearance, position = candidates[0]
        print(f"\nlost={self.lost_frames}/{self.max_lost_frames}")

        for c, i, a, p in candidates:
            print(
                f"face={i}, box={faces[i]}, "
                f"appearance={a:.4f}, "
                f"position={p:.4f}, "
                f"cost={c:.4f}"
            )

        # 拒絕外觀差異過大的候選框
        if appearance > 0.10:
            return None

        # 拒絕距離過遠的候選框
        if position > position_limit:
            return None

        # 整體成本門檻
        if cost > 0.15:
            return None

        # 排除匹配歧義
        if len(candidates) > 1:
            if candidates[1][0] - cost < 0.05:
                return None

        # 暫不啟用自動豁免，待可靠性驗證
        return index

    def _confirm_recovery(
        self,
        frame: np.ndarray,
        faces: list[Box]
    ) -> int | None:

        index = self._find_recovery_candidate(
            frame, faces
        )

        if index is None:
            self.recovery_box = None
            self.recovery_streak = 0
            return None

        box = faces[index]

        if (
            self.recovery_box is not None
            and self._iou(self.recovery_box, box) >= 0.5
        ):
            self.recovery_streak += 1

        else:
            self.recovery_streak = 1

        self.recovery_box = box

        if self.recovery_streak >= 3:
            return index

        return None
    
    def _recover_target(
        self,
        frame: np.ndarray,
        faces: list[Box]
    ) -> int | None:

        return self._confirm_recovery(frame, faces)


    def _update_mask_history(
        self,
        boxes: list[Box]
    ) -> list[Box]:

        history = [
            (box, 0)
            for box in boxes
        ]

        for old_box, lost_frames in self.mask_history:

            matched = any(
                self._iou(old_box, box) >= 0.5
                for box in boxes
            )

            if matched:
                continue

            lost_frames += 1

            if lost_frames <= self.max_mask_lost_frames:
                history.append((old_box, lost_frames))

        self.mask_history = history

        return [
            box
            for box, _ in history
        ]

    
    # ==============================
    # 產生遮蔽清單
    # ==============================
    def _build_result(
        self,
        faces: list[Box],
        exempt_index: int | None = None
    ) -> TrackingResult:

        boxes = [
            face
            for i, face in enumerate(faces)
            if i != exempt_index
        ]

        mosaic_boxes = self._update_mask_history(boxes)

        if exempt_index is not None:
            print(f"[EXEMPT] box={faces[exempt_index]}")
            print(f"[CURRENT MASKS] {boxes}")
            print(f"[FINAL MASKS] {mosaic_boxes}")

        return {
            "tracking_ok": exempt_index is not None,

            "target_box": (
                self.target_box
                if exempt_index is not None
                else None
            ),

            "mosaic_boxes": mosaic_boxes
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
            print(f"[LOST] last_box={self.target_box}")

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

                # 除錯：確認恢復追蹤的時間與目標
                print(f"[RECOVERED] lost={self.lost_frames}, box={faces[index]}")

                #保留原始目標特徵與遮蔽歷史
                original_features = self.target_features 
                mask_history = self.mask_history.copy() 

                self.set_target(frame, faces[index]) 

                self.target_features = original_features 
                self.mask_history = mask_history 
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
        self.target_features = None
        self.lost_frames = 0
        self.first_frame = False

        self.state = TrackerState.UNINITIALIZED

        self.recovery_box = None
        self.recovery_streak = 0

        self.mask_history = []
        self.max_mask_lost_frames = 5
