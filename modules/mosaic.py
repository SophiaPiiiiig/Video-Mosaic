"""Owner D: pixelation, Gaussian blur, opaque masks."""
import numpy as np
from .contracts import Box


def clip_box(box: Box, width: int, height: int) -> Box:
    x, y, w, h = box
    x1, y1 = max(0, min(width, x)), max(0, min(height, y))
    x2, y2 = max(x1, min(width, x + max(w, 0))), max(y1, min(height, y + max(h, 0)))
    return x1, y1, x2-x1, y2-y1


def apply_mosaic(frame: np.ndarray, boxes: list[Box], mode: str = 'pixel', strength: int = 60) -> np.ndarray:
    """Return a new frame; do not modify input. Strength: 1–100."""
    raise NotImplementedError('D: implement masking modes and boundary checks')
