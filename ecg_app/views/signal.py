import numpy as np
import pywt
import streamlit as st

from core import charts as CH
from core import io_mitbih as M
from core import preprocess as PP
from views import common as U


def record_controls(key: str, default: int = 105):
    recs = M.available()
    c1, c2, c3 = st.columns([2, 3, 1])
    r = c1.selectbox("Bản ghi", recs, index=recs.index(default) if default in recs else 0,
                     format_func=U.record_label, key=f"{key}_rec")
    dur = len(U.record(r).signal) / M.FS
    length = c3.number_input("Độ dài (s)", 2, 30, 8, key=f"{key}_len")
    start = c2.slider("Bắt đầu (s)", 0.0, float(dur - length), 0.0, 0.5, key=f"{key}_start")
    return r, start, length


def render():
    st.title("1 · Tín hiệu & tiền xử lý DWT")
    if U.need_data():
        return
    st.markdown(r"""
Bài báo 17 dùng **biến đổi wavelet rời rạc (DWT)** để lọc ECG. Mỗi mức tách tín hiệu bằng cặp bộ lọc
thông thấp $h$ / thông cao $g$ rồi hạ mẫu 2:

$$
A_k[n]=\sum_m A_{k-1}[m]\,h[2n-m],\qquad D_k[n]=\sum_m A_{k-1}[m]\,g[2n-m]\qquad(1),(2)
$$

Mức $k$ chứa dải $[f_s/2^{k+1},\,f_s/2^{k}]$. Với $f_s=360$ Hz và 9 mức, $A_9$ dưới 0.35 Hz chính là
**trôi đường nền** → bỏ hẳn; các $D_k$ được **ngưỡng garrote** với ngưỡng phổ quát
$\lambda=\sigma\sqrt{2\ln N}$, $\sigma=\mathrm{median}(|D_1|)/0.6745$ để khử nhiễu.
""")
    r, start, length = record_controls("sig")
    c1, c2, c3 = st.columns(3)
    snr_opt = c1.selectbox("Thêm nhiễu trắng", ["Không", 24, 18, 12, 6, 3], format_func=lambda v: v if v == "Không" else f"SNR {v} dB")
    blw = c2.toggle("Thêm trôi đường nền 0.3 Hz")
    pl = c3.toggle("Thêm nhiễu điện lưới 50 Hz")
    snr = None if snr_opt == "Không" else float(snr_opt)
    p = U.processed(r, snr, blw, pl)
    noisy = snr is not None or blw or pl

    fs = M.FS
    a, b = int(start * fs), int((start + length) * fs)
    t = np.arange(a, b) / fs
    d = p["dwt"]
    series = {"Tín hiệu vào": p["x"][a:b], "Sau DWT": d["filtered"][a:b]}
    st.altair_chart(CH.signal_chart(t, series, height=300), width="stretch")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Số mức phân rã", d["level"])
    m2.metric("σ ước lượng (mV)", f"{d['sigma']:.4f}")
    m3.metric("Ngưỡng λ (mV)", f"{d['threshold']:.4f}")
    if noisy:
        ref = U.processed(r)["dwt"]["filtered"]
        before, after = PP.snr_db(ref, p["x"]), PP.snr_db(ref, d["filtered"])
        m4.metric("SNR so với bản sạch", f"{after:.1f} dB", f"{after - before:+.1f} dB sau DWT")
        st.caption("SNR tính so với tín hiệu gốc đã lọc DWT (coi là bản sạch). Số dương = DWT cải thiện SNR.")
    else:
        rem = p["x"] - d["filtered"]
        snr_est = 10 * np.log10(np.sum(d["filtered"] ** 2) / max(np.sum(rem ** 2), 1e-12))
        m4.metric("SNR ước lượng bản ghi", f"{snr_est:.2f} dB",
                  help="10·log10(công suất sau lọc / công suất phần bị loại) — cách đánh giá DWT theo SNR như bảng 1.")

    st.subheader("Năng lượng hệ số theo dải")
    c1, c2 = st.columns([3, 2])
    c1.altair_chart(CH.band_energy_chart(d["bands"]), width="stretch")
    tb = d["bands"].copy()
    tb["Giữ lại (%)"] = 100 * tb["Giữ lại"] / tb["Năng lượng"].replace(0, np.nan)
    c2.dataframe(tb[["Mức", "f thấp (Hz)", "f cao (Hz)", "Giữ lại (%)"]], hide_index=True, width="stretch",
                 column_config={"f thấp (Hz)": st.column_config.NumberColumn(format="%.2f"),
                                "f cao (Hz)": st.column_config.NumberColumn(format="%.2f"),
                                "Giữ lại (%)": st.column_config.NumberColumn(format="%.1f")})
    c2.caption("A9 bị bỏ hoàn toàn (trôi đường nền). D1-D2 (> 90 Hz) gần như bị ngưỡng hết: đó là nhiễu. "
               "Năng lượng QRS tập trung ở D3-D5 (11-45 Hz).")

    st.subheader("Tái tạo từng dải")
    lvl = st.select_slider("Mức chi tiết", options=[f"D{k}" for k in range(1, d["level"] + 1)] + [f"A{d['level']}"],
                           value="D4")
    co = [np.zeros_like(c) for c in d["coeffs"]]
    idx = 0 if lvl.startswith("A") else d["level"] - int(lvl[1:]) + 1
    co[idx] = d["coeffs"][idx]
    comp = pywt.waverec(co, "db4")[: len(p["x"])]
    st.altair_chart(CH.signal_chart(t, {"Tín hiệu vào": p["x"][a:b], f"Thành phần {lvl}": comp[a:b]},
                                    colors=["#c3c2b7", "#eb6834"], height=240), width="stretch")
