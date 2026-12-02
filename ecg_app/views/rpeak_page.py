import numpy as np
import pandas as pd
import streamlit as st

from core import charts as CH
from core import experiments as E
from core import io_mitbih as M
from core import paper_data as PD
from core import rpeak as RP
from views import common as U
from views.signal import record_controls


def render():
    st.title("2 · Dò đỉnh R bằng biến đổi Hilbert (tái hiện bài báo 17)")
    if U.need_data():
        return
    st.markdown(r"""
Tín hiệu giải tích $z(t)=x(t)+j\,\hat x(t)$ với $\hat x(t)=\mathcal H\{x\}(t)=\frac{1}{\pi}\,\mathrm{p.v.}\!\int\frac{x(\tau)}{t-\tau}d\tau$ (3).
**Đường bao** $|z(t)|$ nhô lên mạnh tại QRS → dò đỉnh R bằng ngưỡng thích nghi, rồi tinh chỉnh vị trí và
loại sóng T. Hiệu năng theo công thức (5)–(8): $SE=\frac{TP}{TP+FN}$, $PP=\frac{TP}{TP+FP}$,
$F\text{-}m=\frac{2\,SE\cdot PP}{SE+PP}$, $MSE=\frac{(\text{thực}-TP)^2}{\text{thực}}$; dung sai ±75 ms.
""")
    r, start, length = record_controls("rp", default=105)
    snr_opt = st.selectbox("Thêm nhiễu trắng", ["Không", 18, 12, 6, 3], key="rp_snr",
                           format_func=lambda v: v if v == "Không" else f"SNR {v} dB")
    snr = None if snr_opt == "Không" else float(snr_opt)
    p, rec = U.processed(r, snr), U.record(r)
    fs = M.FS
    a, b = int(start * fs), int((start + length) * fs)
    t = np.arange(a, b) / fs
    f = p["dwt"]["filtered"]
    env = p["env"] / max(np.percentile(p["env"], 99), 1e-9) * np.percentile(np.abs(f), 99)
    det = p["peaks"][(p["peaks"] >= a) & (p["peaks"] < b)]
    ann = rec.ann_sample[(rec.ann_sample >= a) & (rec.ann_sample < b)]
    st.altair_chart(CH.signal_chart(
        t, {"Sau DWT": f[a:b], "Đường bao Hilbert (chuẩn hóa)": env[a:b]}, colors=["#2a78d6", "#eda100"],
        peaks={"Đỉnh R dò được": (det / fs, f[det]), "Nhãn chuyên gia": (ann / fs, f[ann] + 0.25 * np.ptp(f[a:b]))},
        height=320), width="stretch")
    m = p["match"]
    cols = st.columns(7)
    for c, k in zip(cols, ["Thực", "TP", "FN", "FP", "SE (%)", "PP (%)", "F-m (%)"]):
        c.metric(k, f"{m[k]:.2f}" if "%" in k else m[k])
    st.caption(f"Toàn bộ bản ghi {r} (~30 phút). MSE = {m['MSE']:.4f}.")

    st.subheader("Vòng Hilbert của một nhịp (hình 3 & 4 bài báo)")
    st.markdown("Vẽ $(\\mathrm{Re}\\,z,\\ \\mathrm{Im}\\,z)$ trong ±150 ms quanh R. Nhịp bình thường cho vòng **bao quanh gốc**; "
                "nhịp bất thường (ví dụ ngoại tâm thu thất) méo, lệch khỏi gốc.")
    z = p["analytic"]["z"]
    w = int(0.15 * fs)
    loops = {}
    for cls in ["N", "S", "V", "F"]:
        idx = np.where(rec.ann_aami == cls)[0]
        idx = idx[(rec.ann_sample[idx] > w) & (rec.ann_sample[idx] < len(z) - w)]
        if len(idx):
            s = rec.ann_sample[idx[len(idx) // 2]]
            loops[f"{cls} · nhịp lúc {s / fs:.1f} s"] = z[s - w: s + w]
    c1, c2 = st.columns([3, 2])
    c1.altair_chart(CH.hilbert_loop_chart(loops), width="content")
    c2.dataframe(pd.DataFrame([{"Nhịp": k, **RP.loop_metrics(v)} for k, v in loops.items()])
                 .rename(columns={"lech_tam": "Độ lệch tâm", "dien_tich": "Diện tích / r²"}),
                 hide_index=True, width="stretch",
                 column_config={"Độ lệch tâm": st.column_config.NumberColumn(format="%.3f"),
                                "Diện tích / r²": st.column_config.NumberColumn(format="%.2f")})
    c2.caption("Hai số này là đặc trưng `hil_loop_offset`, `hil_loop_area` của nhóm D. "
               "Bản ghi có đủ lớp: 208 (N, V, F), 209 (N, S), 119 (N, V).")

    st.subheader("Đánh giá trên toàn bộ 48 bản ghi so với bảng 1")
    res = U.results() if E.results_ready() else None
    ev = None if res is None else res["rpeak_eval"]
    if ev is None:
        st.info("Chạy `python tools/run_all.py` để có bảng đánh giá 48 bản ghi.")
        return
    clean = ev[ev["snr"] == "sạch"].copy()
    clean["record"] = clean["record"].astype(int)
    paper = PD.table_with_metrics().set_index("record")
    cmp = clean[clean["record"].isin(paper.index)].set_index("record")
    tab = pd.DataFrame({
        "Thực (bài báo)": paper["actual_r_peaks"], "Thực (app)": cmp["Thực"],
        "SE bài báo": paper["se_pct"], "SE app": cmp["SE (%)"],
        "PP bài báo": paper["pp_pct"], "PP app": cmp["PP (%)"],
        "FN bài báo": paper["fn"], "FN app": cmp["FN"], "FP bài báo": paper["fp"], "FP app": cmp["FP"]})
    st.dataframe(tab, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.2f") for c in tab.columns if c.startswith(("SE", "PP"))})

    def total(df):
        tp, fn, fp, act = df["TP"].sum(), df["FN"].sum(), df["FP"].sum(), df["Thực"].sum()
        se, pp = 100 * tp / (tp + fn), 100 * tp / (tp + fp)
        return {"Thực": act, "TP": tp, "FN": fn, "FP": fp, "SE (%)": se, "PP (%)": pp,
                "F-m (%)": 2 * se * pp / (se + pp), "MSE": (act - tp) ** 2 / act}

    tot = pd.DataFrame([
        {"Tập": "Bài báo · 14 bản ghi", "Thực": 30064, "TP": 30016, "FN": 35, "FP": 35,
         "SE (%)": PD.PAPER["results"]["SE"], "PP (%)": PD.PAPER["results"]["PP"], "F-m (%)": PD.PAPER["results"]["F-m"],
         "MSE": PD.PAPER["results"]["MSE"]},
        {"Tập": "App · cùng 14 bản ghi", **total(cmp)},
        {"Tập": "App · 48 bản ghi", **total(clean)}])
    st.dataframe(tot, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["SE (%)", "PP (%)", "F-m (%)"]}
                 | {"MSE": st.column_config.NumberColumn(format="%.4f")})
    st.caption("Lưu ý: số đỉnh 'thực' của bài báo khác nhãn PhysioNet vài nhịp; bảng 1 có dòng TP + FN ≠ thực "
               "(ví dụ 103: 2081 + 1). MSE của bài báo khớp công thức (thực − TP)²/thực trên tổng.")
    st.markdown("**FN và FP từng bản ghi (như hình 7)**")
    st.altair_chart(CH.rpeak_bar(clean), width="stretch")

    st.markdown("**Ảnh hưởng của nhiễu trắng tới bộ dò (48 bản ghi)**")
    rows = [{"Mức nhiễu": "Sạch" if s == "sạch" else f"SNR {s} dB", **total(g)} for s, g in ev.groupby("snr", sort=False)]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["SE (%)", "PP (%)", "F-m (%)"]})
    worst = clean.nsmallest(5, "F-m (%)")[["record", "SE (%)", "PP (%)", "FN", "FP"]]
    st.caption("Bản ghi khó nhất (F-m thấp nhất): " + ", ".join(
        f"{int(x.record)} ({x['SE (%)']:.1f}/{x['PP (%)']:.1f})" for _, x in worst.iterrows())
               + ". Thường là bản ghi nhiều ngoại tâm thu thất, QRS nhỏ hoặc nhiễu cơ.")
