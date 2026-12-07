import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import streamlit as st

from main import process_video

from modules.video_io import (
    get_video_info,
    read_frames
)

from modules.face_detector import FaceDetector


st.set_page_config(
    page_title="Video-Mosaic",
    page_icon="🎬",
    layout="wide"
)

st.title("Video-Mosaic")
st.caption("影片人物隱私保護系統")


# ==============================
# 1. 影片上傳
# ==============================

st.subheader("1. 上傳影片")

video = st.file_uploader(
    "請選擇影片",
    type=["mp4", "mov", "avi"]
)

if video is None:
    st.info("請先上傳影片")
    st.stop()

video_data = video.getvalue()
suffix = Path(video.name).suffix.lower()

video_id = hashlib.sha256(
    video_data
).hexdigest()

if st.session_state.get("video_id") != video_id:

    st.session_state["video_id"] = video_id
    st.session_state.pop("preview_data", None)
    st.session_state.pop("result_video", None)
    st.session_state.pop("result_settings", None)

with st.expander("原始影片預覽"):
    st.video(video_data)


# ==============================
# 2. 取得第一幀及影片資訊
# ==============================

if "preview_data" not in st.session_state:

    try:
        with st.spinner("正在分析影片..."):

            with TemporaryDirectory() as temp_dir:

                input_path = Path(temp_dir) / (
                    "input" + suffix
                )

                input_path.write_bytes(video_data)

                info = get_video_info(
                    str(input_path)
                )

                frames = read_frames(
                    str(input_path)
                )

                try:
                    first_frame = next(frames, None)

                finally:
                    close = getattr(frames, "close", None)

                    if callable(close):
                        close()

                if first_frame is None:
                    raise ValueError(
                        "無法讀取影片第一幀"
                    )

                detector = FaceDetector()

                faces = detector.detect_faces(
                    first_frame
                )

                st.session_state["preview_data"] = (
                    info,
                    first_frame,
                    faces
                )

    except Exception as error:
        st.error(f"影片分析失敗：{error}")
        st.stop()


info, first_frame, faces = (
    st.session_state["preview_data"]
)


col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "解析度",
        f'{info["width"]} × {info["height"]}'
    )

with col2:
    st.metric("FPS", info["fps"])

with col3:
    st.metric(
        "總影格數",
        info["total_frames"]
    )


# ==============================
# 3. 人臉選取
# ==============================

st.divider()
st.subheader("2. 選擇需要保留的人物")

options = list(range(len(faces) + 1))

selected_index = st.selectbox(
    "請選擇人物編號",
    options,
    format_func=lambda index: (
        "全部遮蔽"
        if index == 0
        else f"人臉 {index}"
    ),
    key=f"target_{video_id}"
)

if selected_index == 0:
    target_box = None
else:
    target_box = faces[selected_index - 1]

preview = first_frame.copy()

for index, (x, y, w, h) in enumerate(faces):

    if index + 1 == selected_index:
        color = (0, 255, 0)
    else:
        color = (0, 0, 255)

    cv2.rectangle(
        preview,
        (x, y),
        (x + w, y + h),
        color,
        2
    )

    cv2.putText(
        preview,
        str(index + 1),
        (x, max(20, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

st.image(
    preview,
    channels="BGR",
    caption="綠框：指定目標；紅框：其他人臉"
)

if not faces:
    st.warning(
        "第一幀沒有偵測到人臉，"
        "目前只能選擇全部遮蔽。"
    )

if target_box is None:
    st.info("目前設定：遮蔽所有可偵測及追蹤的人臉")
else:
    st.success(
        f"已選擇人臉 {selected_index}"
    )


# ==============================
# 4. 遮蔽參數
# ==============================

st.divider()
st.subheader("3. 遮蔽設定")

mode_options = {
    "像素化馬賽克": "pixel",
    "高斯模糊": "blur",
    "黑色遮蔽": "black"
}

selected_mode = st.selectbox(
    "遮蔽方式",
    list(mode_options.keys())
)

mode = mode_options[selected_mode]

strength = st.slider(
    "遮蔽強度",
    min_value=1,
    max_value=100,
    value=60,
    disabled=(mode == "black")
)

current_settings = (
    video_id,
    target_box,
    mode,
    strength
)


# ==============================
# 5. 影片處理
# ==============================

st.divider()
st.subheader("4. 開始處理影片")

if st.button(
    "開始處理影片",
    type="primary"
):

    st.session_state.pop("result_video", None)
    st.session_state.pop("result_settings", None)

    progress_bar = st.progress(0.0)
    status = st.empty()

    def update_progress(current, total):

        if total > 0:
            percent = min(current / total, 1.0)

            progress_bar.progress(percent)

            status.text(
                f"已處理 {current} / {total} 幀"
            )

        else:
            status.text(
                f"已處理 {current} 幀"
            )

    try:
        with TemporaryDirectory() as temp_dir:

            input_path = Path(temp_dir) / (
                "input" + suffix
            )

            output_path = (
                Path(temp_dir) / "result.mp4"
            )

            input_path.write_bytes(video_data)

            result_path = process_video(
                input_path=str(input_path),
                output_path=str(output_path),
                target_box=target_box,
                mode=mode,
                strength=strength,
                progress=update_progress
            )

            result_data = Path(
                result_path
            ).read_bytes()

            st.session_state["result_video"] = (
                result_data
            )

            st.session_state["result_settings"] = (
                current_settings
            )

        progress_bar.progress(1.0)
        status.success("影片處理完成")

    except NotImplementedError as error:
        st.error(
            f"部分組員的模組尚未完成：{error}"
        )

    except Exception as error:
        st.error(f"影片處理失敗：{error}")


# ==============================
# 6. 結果預覽與下載
# ==============================

if "result_video" in st.session_state:

    st.divider()
    st.subheader("5. 處理結果")

    if (
        st.session_state.get("result_settings")
        != current_settings
    ):
        st.warning(
            "目前設定已變更，"
            "下方是上一次的處理結果。"
        )

    result_video = (
        st.session_state["result_video"]
    )

    st.video(
        result_video,
        format="video/mp4"
    )

    st.download_button(
        label="下載處理後的影片",
        data=result_video,
        file_name="Video-Mosaic-result.mp4",
        mime="video/mp4"
    )

    st.warning(
        "請人工確認影片是否仍有未遮蔽的人臉。"
        "自動偵測無法保證完全避免漏判。"
    )
