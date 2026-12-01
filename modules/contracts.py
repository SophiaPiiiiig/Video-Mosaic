"""Shared interfaces: BGR uint8 frames; boxes are (x, y, width, height)."""
from typing import TypedDict

Box = tuple[int, int, int, int]

class TrackingResult(TypedDict):
    tracking_ok: bool
    target_box: Box | None
    mosaic_boxes: list[Box]
