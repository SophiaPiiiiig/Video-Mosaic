"""Owner E: Streamlit UI skeleton."""
import streamlit as st

st.set_page_config(page_title='Video-Mosaic')
st.title('Video-Mosaic')
st.caption('五人協作專案｜開發框架，尚未整合影片處理')
video = st.file_uploader('上傳影片', type=['mp4', 'mov', 'avi'])
if video is not None:
    st.video(video)
mode = st.selectbox('遮蔽方式', ['pixel', 'blur', 'black'])
strength = st.slider('遮蔽強度', 1, 100, 60)
st.info('TODO E：顯示第一幀候選框、選擇目標、呼叫 process_video、進度及下載。')
st.button('開始處理（尚未實作）', disabled=True)
