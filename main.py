from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from modules.contracts import Box

from modules.video_io import (
    get_video_info,
    read_frames,
    create_writer,
    write_frame,
    close_writer,
    merge_audio
)

from modules.face_detector import FaceDetector
from modules.target_tracker import TargetTracker
from modules.mosaic import apply_mosaic


def process_video(
    input_path: str,
    output_path: str,
    target_box: Box | None = None,
    mode: str = "pixel",
    strength: int = 60,
    progress: Callable[[int, int], None] | None = None
) -> str:

    if mode not in ("pixel", "blur", "black"):
        raise ValueError("不支援的遮蔽模式")

    if not 1 <= strength <= 100:
        raise ValueError("遮蔽強度必須介於 1 到 100")

    if Path(input_path).resolve() == Path(output_path).resolve():
        raise ValueError("輸入與輸出影片不能是同一檔案")

    info = get_video_info(input_path)

    detector = FaceDetector()
    tracker = TargetTracker()

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with TemporaryDirectory() as temp_dir:

        silent_video = str(
            Path(temp_dir) / "silent.mp4"
        )

        writer = create_writer(silent_video, info)

        frame_count = 0

        try:
            for index, frame in enumerate(
                read_frames(input_path)
            ):

                faces = detector.detect_faces(frame)

                if index == 0 and target_box is not None:
                    tracker.set_target(frame, target_box)

                result = tracker.track_target(
                    frame,
                    faces
                )

                boxes = list(result["mosaic_boxes"])

                if target_box is None or not result["tracking_ok"]:
                    boxes = list(dict.fromkeys(boxes + list(faces)))

                processed_frame = apply_mosaic(
                    frame,
                    boxes,
                    mode=mode,
                    strength=strength
                )

                write_frame(
                    writer,
                    processed_frame
                )

                frame_count = index + 1

                if progress is not None:
                    progress(
                        frame_count,
                        info["total_frames"]
                    )

        finally:
            close_writer(writer)

        if frame_count == 0:
            raise ValueError("影片沒有可處理的影格")

        merge_audio(
            input_path,
            silent_video,
            output_path
        )

    if not Path(output_path).is_file():
        raise RuntimeError("輸出影片建立失敗")

    return output_path