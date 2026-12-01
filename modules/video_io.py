"""Owner A: video input/output and audio."""
from collections.abc import Iterator
import numpy as np


def get_video_info(path: str) -> dict:
    raise NotImplementedError('A: implement metadata reading')


def read_frames(path: str) -> Iterator[np.ndarray]:
    raise NotImplementedError('A: implement frame iterator')


def create_writer(path: str, info: dict):
    raise NotImplementedError('A: implement writer creation')


def write_frame(writer, frame: np.ndarray) -> None:
    raise NotImplementedError('A: implement frame writing')


def close_writer(writer) -> None:
    raise NotImplementedError('A: release writer')


def merge_audio(source: str, silent_video: str, output: str) -> None:
    raise NotImplementedError('A: implement audio muxing')
