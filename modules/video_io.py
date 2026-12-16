"""Owner A: video input/output and audio."""
# ================= 使用套件總覽 =================
# 1. cv2 (OpenCV)：讀取影片資訊、逐幀擷取影格、寫入無聲影片
# 2. moviepy：提取原始影片音軌，並與無聲影片合併（底層呼叫 FFmpeg）
# 3. os：Python 內建套件，負責檢查檔案路徑與建立輸出資料夾
# 4. numpy / collections.abc：定義影格陣列與迭代器型別標註
# ================================================

from collections.abc import Iterator
import os
import cv2
import numpy as np

# 匯入 MoviePy 處理音訊（兼容 1.x 與 2.x 版本寫法）
try:
    from moviepy.editor import VideoFileClip
except ImportError:
    from moviepy import VideoFileClip


# 取得影片的寬、高、FPS 與總影格數 [使用: os, OpenCV]
def get_video_info(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到影片檔案：{path}")
    
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1) # 自動找到適合的角度旋轉

    if not cap.isOpened():
        raise ValueError(f"無法開啟影片檔案：{path}")
    
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    }
    cap.release()  # 讀完資訊即釋放資源
    return info


# 逐幀讀取影片畫面（使用 yield 節省記憶體，並確保結束時自動釋放資源） [使用: os, OpenCV]
def read_frames(path: str) -> Iterator[np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到影片檔案：{path}")
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        raise ValueError(f"無法開啟影片檔案：{path}")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield frame
    finally:
        cap.release()


# 建立輸出影片物件（此階段輸出不含聲音） [使用: os, OpenCV]
def create_writer(path: str, info: dict):
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)  # 若輸出資料夾不存在則自動建立
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(
        path,
        fourcc,
        info["fps"],
        (info["width"], info["height"])
    )


# 將單張處理後的影格寫入影片 [使用: OpenCV]
def write_frame(writer, frame: np.ndarray) -> None:
    writer.write(frame)


# 關閉並釋放 VideoWriter 資源（確保影片檔案完整存檔） [使用: OpenCV]
def close_writer(writer) -> None:
    if writer is not None:
        writer.release()


# 將原始影片的音訊合併到無聲處理影片，輸出最終 MP4 [使用: MoviePy]
def merge_audio(source: str, silent_video: str, output: str) -> None:
    original_clip = VideoFileClip(source)          # 載入原片以取得音軌
    processed_clip = VideoFileClip(silent_video)   # 載入無聲處理片
    
    # 若原影片有聲音，則把音軌接上去
    if original_clip.audio is not None:
        if hasattr(processed_clip, 'with_audio'):
            final_clip = processed_clip.with_audio(original_clip.audio)
        else:
            final_clip = processed_clip.set_audio(original_clip.audio)
    else:
        final_clip = processed_clip
        
    # 匯出最終帶有聲音的 MP4 成品（H.264 影像 + AAC 音訊）
    final_clip.write_videofile(
        output,
        codec="libx264",
        audio_codec="aac",
        logger=None
    )
    
    # 關閉檔案釋放資源
    original_clip.close()
    processed_clip.close()
    final_clip.close()
