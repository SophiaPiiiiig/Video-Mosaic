"""Owner E: Streamlit 網頁介面。實際影片處理由 main.py 負責。"""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import islice

import cv2
import streamlit as st
from main import process_video
from modules.video_io import get_video_info, read_frames
from modules.detector_factory import create_detector


# Streamlit 每次操作元件都可能從頭執行 app.py。
# 使用 session_state 保存預覽與結果，避免按下載後結果消失。
st.set_page_config(page_title='Video-Mosaic', layout='wide')
st.title('Video-Mosaic')
st.caption('選擇保留的人臉，遮蔽影片中其他已偵測到的人臉。')
st.warning('人臉漏偵測或追蹤錯誤可能造成遮蔽失敗，輸出影片須人工檢查，不保證匿名化。')


def get_preview(path, index, confidence, model_type="mediapipe"):
    """讀取指定影格並偵測人臉，使用原始尺寸座標。"""
    frames = read_frames(path)
    try:
        frame = next(islice(frames, index, None), None)
        if frame is None:
            raise ValueError('無法讀取指定影格。')
    finally:
        frames.close()

    detector = create_detector(
        model_type=model_type,
        confidence=confidence
    )
    try:
        faces = detector.detect_faces(frame)
    finally:
        detector.close()
    return frame, faces

# 回傳有偵測到人臉的影格，可做為滑條選項
def scan_face_frames(path, indices, confidence, model_type="mediapipe"):
    candidates = []
    wanted = set(indices)
    detector = create_detector(
        model_type=model_type,
        confidence=confidence
    )
    frames = read_frames(path)

    try:
        for index, frame in enumerate(frames):
            if index in wanted:
                faces = detector.detect_faces(frame)

                if faces:
                    candidates.append(index)

            if index >= indices[-1]:
                break
    finally:
        frames.close()
        detector.close()

    return candidates

def draw_preview(frame, faces, selected):
    """只在副本畫框，原始影格不受影響。"""
    preview = frame.copy()
    for i, (x, y, w, h) in enumerate(faces):
        color = (0, 200, 0) if i == selected else (0, 0, 255)
        cv2.rectangle(preview, (x, y), (x+w-1, y+h-1), color, 2)
        cv2.putText(preview, str(i+1), (x, max(20, y-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)


# 1. 上傳：UploadedFile 是記憶體中的檔案物件，不是電腦路徑。
uploaded = st.file_uploader('1. 上傳影片', type=['mp4', 'mov', 'avi'])
if uploaded is None:
    # 換影片時清除舊的掃描紀錄
    for key in (
    'video_info', 'preview_data', 'result_data',
    'frame_index', 'target_choice', 'choice_context',
    'face_scan', 'frame_index_time',
    'frame_index_exact', 'frame_index_face'
    ):
        st.session_state.pop(key, None)
    st.info('請先上傳影片，建議使用 15～60 秒的 MP4。')
    st.stop()

video_bytes = uploaded.getvalue()
video_id = hashlib.sha256(video_bytes).hexdigest()
suffix = Path(uploaded.name).suffix.lower()
if st.session_state.get('video_id') != (video_id, suffix):
    # 換影片時，舊座標和舊成品不能沿用。
    for key in ('video_info', 'preview_data', 'result_data', 'frame_index', 'target_choice', 'choice_context'):
        st.session_state.pop(key, None)
    st.session_state['video_id'] = (video_id, suffix)

# 每次執行建立獨立暫存資料夾，不把影片寫進 Git 專案。
# with 結束後，暫存原片及輸出檔案都會清理。
with TemporaryDirectory(prefix='video_mosaic_ui_') as temp:
    source = str(Path(temp) / ('source' + suffix))
    output = str(Path(temp) / 'result.mp4')
    Path(source).write_bytes(video_bytes)
    try:
        if 'video_info' not in st.session_state:
            st.session_state['video_info'] = get_video_info(source)
        info = st.session_state['video_info']
    except Exception as exc:
        st.error(f'無法讀取影片：{exc}')
        st.stop()

    total = info['total_frames']
    fps = info['fps']
    left, right = st.columns(2)
    with left:
        st.subheader('原始影片')
        st.video(video_bytes, format={'mp4': 'video/mp4', 'mov': 'video/quicktime', 'avi': 'video/x-msvideo'}[suffix.lstrip('.')])
        st.caption('若瀏覽器無法播放 MOV / AVI，仍可嘗試下方影格預覽，或先轉成 MP4。')
        st.write(f"{info['width']} × {info['height']}｜{fps:.2f} FPS｜{total or '未知'} 幀")


    # 2. 設定 B、D；改變參數會重新執行本頁，但不會自動處理影片。
    with st.sidebar:
        st.header('處理設定')

        model_type = st.selectbox(
            "人臉偵測模型",
            options=["mediapipe", "scrfd"],
            format_func=lambda model: {
                "mediapipe": "MediaPipe（快速模式）",
                "scrfd": "SCRFD（高精度模式）"
            }[model]
        )
    
        if model_type == "mediapipe":
            st.caption("適合一般影片，處理速度較快。")
        else:
            st.caption("適合低光源、遠距離及演唱會影片。")

        confidence = st.slider('人臉偵測信心門檻', 0.1, 0.9, 0.5, 0.05)
        mode = st.selectbox('遮蔽方式', ['pixel', 'blur', 'black'],
                            format_func=lambda m: {'pixel':'像素馬賽克', 'blur':'高斯模糊', 'black':'黑色遮蔽'}[m])
        strength = st.slider('遮蔽強度', 1, 100, 60)
        if mode == 'black':
            st.caption('黑色遮蔽不受強度影響。')

    with right:
        st.subheader('2. 選擇起始影格與目標')
        if total > 1 and fps > 0:
            selection_mode = st.radio(
                '選幀模式',
                ['時間軸', '精細選幀', '只看有人臉的影格'],
                horizontal=True
            )

            last_frame = int(total) - 1
            step = max(1, round(fps * 0.2))

            options = list(range(0, int(total), step))

            if options[-1] != last_frame:
                options.append(last_frame)

            # 選取連續的影格編號
            if selection_mode == '精細選幀':
                index = st.slider(
                    '選擇影格',
                    min_value=0,
                    max_value=last_frame,
                    step=1,
                    key='frame_index_exact'
                )

            else:
                slider_key = 'frame_index_time'

                if selection_mode == '只看有人臉的影格':
                    scan_key = (video_id, suffix, confidence, step, model_type)

                    cached_scan = st.session_state.get('face_scan')

                    if cached_scan is None or cached_scan[0] != scan_key:
                        with st.spinner('正在搜尋有人臉的影格…'):
                            candidates = scan_face_frames(
                                source, options, confidence, model_type
                            )

                        st.session_state['face_scan'] = (
                            scan_key, candidates
                        )

                    candidates = st.session_state['face_scan'][1]

                    if candidates:
                        options = candidates
                        st.caption(f'找到 {len(candidates)} 個候選影格')
                    else:
                        st.warning('未找到有人臉的取樣影格，改用一般時間軸。')

                    slider_key = 'frame_index_face'

                if len(options) == 1:
                    index = options[0]
                else:
                    # 從指定的影格清單中選取
                    index = st.select_slider(
                        '選擇影片時間',
                        options=options,
                        format_func=lambda i: f'{i / fps:.2f} 秒',
                        key=slider_key
                    )

        elif total == 1:
            index = 0

        else:
            index = int(st.number_input(
                '影格編號',
                min_value=0,
                value=0,
                step=1,
                key='frame_index'
            ))

        if fps > 0:
            st.caption(f'第 {index} 幀｜{index / fps:.2f} 秒')

        preview_key = (video_id, suffix, index, confidence, model_type) # 記錄目前影片、影格編號及信心門檻
        cached = st.session_state.get('preview_data') # 取得上一次保存的人臉偵測及影格預覽結果

        # 只在影格或信心門檻改變時重新偵測，而非每次點按按鈕都偵測。
        if cached is None or cached[0] != preview_key:
            try:
                with st.spinner('讀取影格與偵測人臉中…'):
                    frame, faces = get_preview(source, index, confidence, model_type)
                st.session_state['preview_data'] = (preview_key, frame, faces)
            except Exception as exc:
                st.error(f'影格預覽失敗：{exc}')
                st.stop()
        _, frame, faces = st.session_state['preview_data']

        # 換影格時清除舊的人臉選擇，避免編號對到其他人。
        if st.session_state.get('choice_context') != preview_key:
            st.session_state.pop('target_choice', None)
            st.session_state['choice_context'] = preview_key
        choice = st.selectbox('要保留的人臉', [-1] + list(range(len(faces))),
                              format_func=lambda i: '不保留任何人（全部偵測人臉遮蔽）' if i == -1 else f'人臉 {i+1}',
                              key='target_choice')
        target_box = None if choice == -1 else faces[choice]
        st.image(draw_preview(frame, faces, choice), caption='綠框：指定保留；紅框：需要遮蔽（預覽示意）')
        st.write(f'偵測到 {len(faces)} 張人臉')
        if not faces:
            st.info('這張影格沒有偵測到人臉，可改選其他影格或調低信心門檻。')
        if target_box is not None and index > 0:
            st.caption('指定影格之前不保留任何人，影片開頭不會被裁掉。')

    # 3. 按下按鈕才呼叫 main.py 的 process_video()。
    st.subheader('3. 處理影片')
    settings = (preview_key, target_box, mode, strength)
    if st.button('開始處理', type='primary'):
        st.session_state.pop('result_data', None)
        bar = st.progress(0)
        status = st.empty()

        def update_progress(done, total_frames):
            # 影格處理最多顯示 95%；最後還需要合併音訊。
            if total_frames > 0:
                bar.progress(min(95, int(done / total_frames * 95)))
                if done >= total_frames:
                    status.info('影格處理完畢，正在合併音訊…')
                else:
                    status.info(f'已處理 {done} / {total_frames} 幀')
            else:
                status.info(f'已處理 {done} 幀，總影格數未知…')

        try:
            process_video(source, output, 
                          target_box=target_box,
                          mode=mode, 
                          strength=strength, 
                          progress=update_progress,
                          start_frame=index, 
                          confidence=confidence,
                          model_type=model_type)
            # 暫存資料夾會被刪除，因此先讀取成 bytes 並保存在 session_state。
            st.session_state['result_data'] = (settings, Path(output).read_bytes())
            bar.progress(100)
            status.success('影片處理完成，請先檢查遮蔽效果。')
        except Exception as exc:
            status.error(f'影片處理失敗：{exc}')

    # 4. 結果保存在記憶體，下載引起重新執行也不會重做影片。
    result = st.session_state.get('result_data')
    if result is not None:
        if result[0] != settings:
            st.warning('設定已改變，請重新處理影片以產生新結果。')
        else:
            st.subheader('4. 處理結果')
            st.video(result[1], format='video/mp4')
            st.download_button('下載處理後影片', data=result[1],
                               file_name=f'{Path(uploaded.name).stem}_mosaic.mp4',
                               mime='video/mp4')
