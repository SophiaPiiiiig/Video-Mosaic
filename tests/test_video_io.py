import os
import sys
import numpy as np
import pytest

# 確保 tests 資料夾能正確匯入外層 modules 模組
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# 兼容 MoviePy 1.x 與 2.x 產生測試用音訊與影片
try:
    from moviepy.editor import ColorClip
    from moviepy.audio.AudioClip import AudioArrayClip
except ImportError:
    from moviepy import ColorClip
    from moviepy.audio.AudioClip import AudioArrayClip

from modules.video_io import (
    get_video_info,
    read_frames,
    create_writer,
    write_frame,
    close_writer,
    merge_audio
)


def test_video_roundtrip(tmp_path):
    """測試完整影片讀取、逐幀寫入與音訊合併流程 (Round-trip test)"""
    source_video = str(tmp_path / "sample_with_audio.mp4")
    silent_video = str(tmp_path / "silent_out.mp4")
    final_video = str(tmp_path / "final_out.mp4")

    # 1. 自動產生一支 1 秒鐘 (320x240, 10 FPS) 並帶有正弦波音軌的測試影片
    fps = 10
    duration = 1.0
    sample_rate = 44100
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    audio_data = np.column_stack([np.sin(2 * np.pi * 440 * t)] * 2)  # 440Hz 立體聲
    audio_clip = AudioArrayClip(audio_data, fps=sample_rate)

    clip = ColorClip(size=(320, 240), color=(0, 128, 255), duration=duration)
    if hasattr(clip, "with_audio"):
        clip = clip.with_audio(audio_clip)
    else:
        clip = clip.set_audio(audio_clip)

    clip.write_videofile(source_video, fps=fps, codec="libx264", audio_codec="aac", logger=None)
    clip.close()
    audio_clip.close()

    # 2. 測試 get_video_info()
    info = get_video_info(source_video)
    assert info["width"] == 320
    assert info["height"] == 240
    assert info["fps"] == pytest.approx(fps, rel=1e-2)
    assert info["total_frames"] == 10

    # 3. 測試 read_frames()、create_writer()、write_frame()、close_writer()
    writer = create_writer(silent_video, info)
    frame_count = 0
    for frame in read_frames(source_video):
        assert frame.shape == (240, 320, 3)
        write_frame(writer, frame)
        frame_count += 1
    close_writer(writer)
    assert frame_count == 10

    # 4. 測試 merge_audio() 與最終輸出影片資訊驗證
    merge_audio(source_video, silent_video, final_video)
    assert os.path.exists(final_video)

    final_info = get_video_info(final_video)
    assert final_info["width"] == 320
    assert final_info["height"] == 240
    assert final_info["total_frames"] == 10
