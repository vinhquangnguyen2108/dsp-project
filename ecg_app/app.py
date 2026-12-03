"""So sánh ảnh hưởng của các đặc trưng ECG trong phân loại nhịp tim (tham khảo bài báo 17).

Chạy:  streamlit run app.py
Cần dữ liệu:  python tools/download_mitdb.py  rồi  python tools/run_all.py
"""
import streamlit as st

from views import compare, features_page, home, playground, predict_page, rpeak_page, signal, st_page

st.set_page_config(page_title="Đặc trưng ECG & phân loại", page_icon=":material/cardiology:", layout="wide")

pages = [
    st.Page(home.render, title="Giới thiệu", icon=":material/home:", url_path="home", default=True),
    st.Page(signal.render, title="1 · Tín hiệu & DWT", icon=":material/graphic_eq:", url_path="dwt"),
    st.Page(rpeak_page.render, title="2 · Dò đỉnh R (bài báo 17)", icon=":material/monitor_heart:", url_path="rpeak"),
    st.Page(features_page.render, title="3 · Đặc trưng", icon=":material/scatter_plot:", url_path="features"),
    st.Page(compare.render, title="4 · So sánh đặc trưng", icon=":material/leaderboard:", url_path="compare"),
    st.Page(playground.render, title="5 · Thử phân loại", icon=":material/science:", url_path="playground"),
    st.Page(predict_page.render, title="6 · Dự đoán từ file", icon=":material/upload_file:", url_path="predict"),
    st.Page(st_page.render, title="7 · ST & động mạch vành", icon=":material/cardiology:", url_path="st"),
]
st.navigation(pages).run()
