import numpy as np
from modules.target_tracker import TargetTracker


def test_uninitialized_tracker_masks_all_detected_faces():
    faces = [(1, 1, 5, 5)]
    result = TargetTracker().track_target(np.zeros((20, 20, 3), dtype=np.uint8), faces)
    assert not result['tracking_ok']
    assert result['mosaic_boxes'] == faces

# TODO C: add continuous-shot tracking and lost-target tests.
