"""Owner C: track a user-selected region within a continuous shot."""
import numpy as np
from .contracts import Box, TrackingResult

class TargetTracker:
    def set_target(self, frame: np.ndarray, box: Box) -> None:
        raise NotImplementedError('C: initialize tracker')

    def track_target(self, frame: np.ndarray, faces: list[Box]) -> TrackingResult:
        # Safe placeholder: never exempt a face until tracking is implemented.
        return {'tracking_ok': False, 'target_box': None, 'mosaic_boxes': list(faces)}

    def reset_tracker(self) -> None:
        pass  # TODO C: clear tracker state
