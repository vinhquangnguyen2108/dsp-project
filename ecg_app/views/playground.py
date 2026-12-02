import pandas as pd
import streamlit as st

from core import charts as CH
from core import classify as C
from core import experiments as E
from core import features as F
from core import io_mitbih as M
from views import common as U


def render():
    st.title("5 · Thử phân loại")
    if U.need_results():
        return
    st.markdown("Chọn nhóm đặc trưng và bộ phân loại → huấn luyện trên DS1, kiểm tra trên DS2.")
    c1, c2 = st.columns([3, 2])
    groups = c1.multiselect("Nhóm đặc trưng", E.GROUP_KEYS, default=["A", "B"],
                            format_func=lambda g: f"{g} · {F.GROUPS[g]['name']}")
    clf = c2.selectbox("Bộ phân loại", list(C.CLASSIFIERS), index=3, format_func=lambda c: C.CLASSIFIER_NAMES[c])
    c1, c2 = st.columns([3, 2])
    snr = c1.select_slider("Nhiễu trên tập kiểm tra", options=["Sạch", 24, 18, 12, 6],
                           format_func=lambda v: v if v == "Sạch" else f"SNR {v} dB")
    snr = None if snr == "Sạch" else snr
    pca_all = c2.toggle("PCA toàn bộ đặc trưng (95%)")
    if not groups:
        st.warning("Chọn ít nhất một nhóm.")
        return
    if clf == "SVM":
        st.caption("SVM mất khoảng 10 giây.")
    res = U.fit_eval(tuple(sorted(groups)), clf, pca_all, snr)

    m = st.columns(6)
    m[0].metric("F1 vĩ mô", f"{res['macro_f1']:.1f} %")
    m[1].metric("Độ chính xác", f"{res['acc']:.1f} %")
    for c, k in zip(m[2:], M.CLASSES):
        c.metric(f"Se {k}", U.fmt_pct(res[f"Se_{k}"]))
    info = f"Số đặc trưng đầu vào bộ phân loại: **{res['n_features']}**"
    if "k_wave" in res:
        info += f" (nhóm E: {len(F.GROUPS['E']['cols'])} mẫu → {res['k_wave']} PC)"
    if "k_all" in res:
        info += f" · PCA toàn bộ giữ {res['k_all']} thành phần"
    st.markdown(info)

    c1, c2 = st.columns([1, 1])
    c1.altair_chart(CH.confusion_chart(res["cm"], M.CLASSES), width="content")
    tab = pd.DataFrame({"Lớp": [M.CLASS_NAMES[k] for k in M.CLASSES],
                        "Se (%)": [res[f"Se_{k}"] for k in M.CLASSES],
                        "+P (%)": [res[f"P_{k}"] for k in M.CLASSES],
                        "F1 (%)": [res[f"F1_{k}"] for k in M.CLASSES]})
    c2.dataframe(tab, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["Se (%)", "+P (%)", "F1 (%)"]})
    c2.caption("Hàng = lớp thực tế, cột = lớp dự đoán. Se = tỉ lệ nhịp của lớp được nhận đúng; "
               "+P = trong số nhịp bị gán vào lớp, bao nhiêu là đúng.")

    ref = U.results()["results"]
    full = ref[(ref["experiment"] == "all") & (ref["classifier"] == clf)]
    if len(full) and snr is None and not pca_all:
        st.caption(f"So sánh: {clf} với đủ 6 nhóm đạt F1 {full['macro_f1'].iloc[0]:.1f} %.")
