"""Owner D: pixelation, Gaussian blur, opaque masks."""

from collections.abc import Sequence

import cv2
import numpy as np

from .contracts import Box


def clip_box(box: Box, width: int, height: int) -> Box:
    """將 (x, y, 寬度, 高度) 座標框裁切到影格範圍內。"""
    x, y, box_width, box_height = box

    x1 = max(0, min(width, x))
    y1 = max(0, min(height, y))
    x2 = max(x1, min(width, x + max(box_width, 0)))
    y2 = max(y1, min(height, y + max(box_height, 0)))

    return x1, y1, x2 - x1, y2 - y1


def _validate_frame(frame: np.ndarray) -> None:
    """確認輸入影格是三通道的 uint8 NumPy 陣列。"""
    if not isinstance(frame, np.ndarray):
        raise ValueError("frame 必須是 NumPy 陣列")

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame 的形狀必須是 (height, width, 3)")

    if frame.dtype != np.uint8:
        raise ValueError("frame 的資料型別必須是 uint8")


def _validate_strength(strength: int) -> None:
    """確認遮蔽強度是 1 到 100 的整數。"""
    if isinstance(strength, bool) or not isinstance(strength, (int, np.integer)):
        raise ValueError("strength 必須是 1 到 100 的整數")

    if not 1 <= strength <= 100:
        raise ValueError("strength 必須介於 1 到 100")


def _pixelate(roi: np.ndarray, strength: int) -> np.ndarray:
    """縮小指定區域，再用最近鄰插值放大，產生像素化效果。"""
    height, width = roi.shape[:2]

    # 強度 1 使用較小方塊；強度 100 使用此區域允許的最大方塊。
    max_block_size = max(2, min(width, height))
    block_size = 2 + round((strength - 1) / 99 * (max_block_size - 2))

    small_width = max(1, (width + block_size - 1) // block_size)
    small_height = max(1, (height + block_size - 1) // block_size)

    small = cv2.resize(
        roi,
        (small_width, small_height),
        interpolation=cv2.INTER_AREA,
    )

    return cv2.resize(
        small,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )


def _blur(roi: np.ndarray, strength: int) -> np.ndarray:
    """依照強度套用高斯模糊；強度越高，模糊程度越強。"""
    kernel_steps = max(1, (strength + 9) // 10)
    kernel_size = 2 * kernel_steps + 1

    return cv2.GaussianBlur(
        roi,
        (kernel_size, kernel_size),
        sigmaX=0,
    )


def apply_mosaic(
    frame: np.ndarray,
    boxes: Sequence[Box],
    mode: str = "pixel",
    strength: int = 60,
) -> np.ndarray:
    """遮蔽 BGR uint8 影格中的指定區域，並回傳新的影格。

    支援的模式：
        "pixel"：像素化馬賽克。
        "blur"：高斯模糊。
        "black"：完全不透明的黑色遮蔽。

    strength 必須是 1 到 100 的整數。數值越高，馬賽克或模糊效果越強。
    黑色遮蔽固定填黑，不受 strength 影響。

    函式不會修改輸入的 frame。boxes 使用原始影格中的
    (x, y, 寬度, 高度) 座標。
    """
    _validate_frame(frame)
    _validate_strength(strength)

    if mode not in {"pixel", "blur", "black"}:
        raise ValueError("mode 必須是 'pixel'、'blur' 或 'black'")

    output = frame.copy()
    frame_height, frame_width = frame.shape[:2]

    for box in boxes:
        x, y, width, height = clip_box(box, frame_width, frame_height)

        # 裁切後沒有可見範圍的座標框直接略過。
        if width <= 0 or height <= 0:
            continue

        # 每個區域都從原始影格取得，避免重疊框重複模糊或像素化。
        roi = frame[y : y + height, x : x + width]

        if mode == "pixel":
            processed = _pixelate(roi, strength)
        elif mode == "blur":
            processed = _blur(roi, strength)
        else:  # mode == "black"
            processed = np.zeros_like(roi)

        output[y : y + height, x : x + width] = processed

    return output