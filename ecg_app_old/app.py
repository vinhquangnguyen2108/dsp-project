"""Web app phân tích tín hiệu ECG theo bài báo 17 (DWT -> Hilbert -> PCA).

Chạy:  streamlit run app.py
"""

import io

import numpy as np
import pandas as pd
import streamlit as st

from core import charts, coronary, diagnosis, paper_data, processing, st_data, synth

st.set_page_config(page_title="Phân tích ECG - Bài báo 17", page_icon=":material/cardiology:", layout="wide")

LEVEL_ICON = {"danger": ":material/emergency:", "warning": ":material/warning:", "normal": ":material/check_circle:"}
LEVEL_TEXT = {"danger": "Cảnh báo cao", "warning": "Cần lưu ý", "normal": "Bình thường"}
STEP_VIEW = "Phân tích từng bước"
ST_VIEW = "ST & động mạch vành"
FINDING_ALERT = {"high": (st.error, "Cảnh báo cao"), "medium": (st.warning, "Cần lưu ý"), "low": (st.info, "Theo dõi")}


# ----------------------------------------------------------------------------- tính toán (cache)
@st.cache_data(max_entries=48, show_spinner="Đang mô phỏng và phân tích tín hiệu...")
def run_synthetic(scenario, duration, hr, snr, blw, pl, seed):
    sig = synth.generate(scenario, duration=duration, hr=hr, snr_db=snr, baseline_wander=blw, powerline=pl, seed=seed)
    res = processing.analyze(sig.noisy, sig.fs)
    findings, hrv, feats, checks = diagnosis.diagnose(res)
    return sig, res, findings, hrv, feats, checks


@st.cache_data(max_entries=8, show_spinner="Đang phân tích tín hiệu tải lên...")
def run_upload(values: np.ndarray, fs: float):
    res = processing.analyze(values, fs)
    findings, hrv, feats, checks = diagnosis.diagnose(res)
    return res, findings, hrv, feats, checks


@st.cache_data(max_entries=24, show_spinner="Đang phân tích 12 chuyển đạo...")
def run_ptbxl(filename_hr: str, sex, age):
    rec = st_data.load_ptbxl(filename_hr)
    res = coronary.analyze_12lead(rec.signal, rec.fs, rec.leads, sex=sex, age=age)
    return rec, res


@st.cache_data(max_entries=6, show_spinner="Đang phân tích bản ghi Holter 2 giờ (≈ 7 000 nhịp)...")
def run_edb(record: str):
    rec, eps = st_data.load_edb(record)
    ml = processing.analyze_multilead(rec.signal, rec.fs, rec.leads)
    trend = st_data.st_trend(ml)
    det = st_data.detect_st_episodes(trend)
    exp = st_data.expert_episodes_df(eps, rec.leads, rec.fs)
    tab = coronary.lead_table(ml)
    slim = {"fs": ml["fs"], "leads": ml["leads"], "r_peaks": ml["r_peaks"], "median_pre_s": ml["median_pre_s"],
            "filtered_st": {L: ml["per_lead"][L]["filtered_st"] for L in ml["leads"]},
            "iso": {L: ml["per_lead"][L]["features"]["iso_mv"].to_numpy() for L in ml["leads"]}}
    return rec.comments, slim, trend, det, exp, st_data.episode_agreement(exp, det), tab


def read_csv(file) -> pd.DataFrame:
    raw = file.getvalue()
    df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
    if not any(isinstance(c, str) and not c.replace(".", "", 1).replace("-", "", 1).isdigit() for c in df.columns):
        df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", header=None)
        df.columns = [f"cot_{i}" for i in range(df.shape[1])]
    return df.select_dtypes("number")


def fmt(v, spec=".0f", unit=""):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:{spec}}{unit}"


# ----------------------------------------------------------------------------- sidebar
paper_tbl = paper_data.table_with_metrics()
truth, clean, source_label = None, None, ""

with st.sidebar:
    st.header("Dữ liệu đầu vào")
    source = st.segmented_control(
        "Nguồn tín hiệu", ["Bảng 1 bài báo", "Kịch bản bệnh lý", "Tải file CSV"],
        default="Bảng 1 bài báo", required=True, key="source")

    duration = st.slider("Độ dài đoạn phân tích (s)", 10, 60, 30, step=5)

    if source == "Bảng 1 bài báo":
        rec = st.selectbox(
            "Bản ghi MIT-BIH", paper_tbl["record"].tolist(), key="record",
            format_func=lambda r: f"{r} · {paper_tbl.set_index('record').loc[r, 'hr_bpm']:.0f} bpm"
                                  + (" · " + paper_data.RECORD_NOTES[r][0].upper() if r in paper_data.RECORD_NOTES else ""))
        row = paper_tbl.set_index("record").loc[rec]
        use_tbl_snr = st.toggle("Dùng SNR trong Bảng 1", value=True)
        snr = float(row["snr_db"]) if use_tbl_snr else st.slider("SNR (dB)", 0.0, 30.0, 12.0, 0.5)
        scenario, hr = row["profile"], float(row["hr_bpm"])
        st.caption(f"Nhịp tim = {int(row['actual_r_peaks'])} đỉnh R / 30 phút = **{hr:.1f} bpm**; SNR = **{snr:.2f} dB**.")
        if rec in paper_data.RECORD_NOTES:
            st.caption(paper_data.RECORD_NOTES[rec][1])
        source_label = f"Bản ghi {rec} (mô phỏng từ thông số Bảng 1)"
    elif source == "Kịch bản bệnh lý":
        scenario = st.selectbox("Kịch bản", list(synth.SCENARIOS), format_func=synth.SCENARIOS.get, key="scenario")
        hr = st.slider("Nhịp tim mô phỏng (bpm)", 30, 180, int(synth.DEFAULT_HR[scenario] or 72),
                       disabled=scenario == "vf", key=f"hr_{scenario}")
        snr = st.slider("SNR (dB)", 0.0, 30.0, 15.0, 0.5)
        source_label = f"Kịch bản: {synth.SCENARIOS[scenario]}"
    else:
        up = st.file_uploader("File CSV tín hiệu ECG (mV)", type=["csv", "txt"],
                              help="Một hoặc nhiều cột số; mỗi dòng là một mẫu. Ví dụ xuất từ PhysioNet/MIT-BIH.")
        fs_up = st.number_input("Tần số lấy mẫu fs (Hz)", 50, 2000, 360)

    if source != "Tải file CSV":
        with st.expander("Nhiễu & mô phỏng", icon=":material/tune:"):
            blw = st.checkbox("Trôi đường nền (BLW)", value=True)
            pl = st.checkbox("Nhiễu điện lưới 50 Hz", value=True)
            seed = st.number_input("Seed ngẫu nhiên", 0, 9999, 7)

# ----------------------------------------------------------------------------- header
st.title("Phân tích tín hiệu điện tim (ECG)")
st.caption(f"Theo bài báo 17 — *{paper_data.PAPER['title']}* ({paper_data.PAPER['authors']}, "
           f"{paper_data.PAPER['venue']}). Quy trình: **DWT → Biến đổi Hilbert → PCA**.")

# ----------------------------------------------------------------------------- chạy phân tích
if source == "Tải file CSV":
    if up is None:
        st.info("Tải lên file CSV ở thanh bên để phân tích, hoặc chọn nguồn **Bảng 1 bài báo** / **Kịch bản bệnh lý**.",
                icon=":material/upload_file:")
        st.stop()
    try:
        df_up = read_csv(up)
    except Exception as e:  # noqa: BLE001
        st.error(f"Không đọc được file: {e}")
        st.stop()
    if df_up.empty:
        st.error("File không có cột số nào.")
        st.stop()
    col = st.sidebar.selectbox("Cột tín hiệu", df_up.columns.tolist(), index=min(1, df_up.shape[1] - 1) if df_up.shape[1] > 1 else 0)
    values = df_up[col].dropna().to_numpy(float)[: int(duration * fs_up)]
    if np.nanmax(np.abs(values)) > 20:  # có thể là đơn vị ADC
        st.sidebar.caption("Biên độ lớn: đã tự chuẩn hóa về thang mV (giả định 200 ADC/mV).")
        values = values / 200.0
    res, findings, hrv, feats, checks = run_upload(values, float(fs_up))
    source_label = f"File tải lên: {up.name} (cột {col})"
else:
    sig, res, findings, hrv, feats, checks = run_synthetic(scenario, float(duration), hr, float(snr), blw, pl, int(seed))
    truth, clean = sig.r_peaks, sig.clean

fs = res["fs"]
n_sec = len(res["filtered"]) / fs

# ----------------------------------------------------------------------------- chẩn đoán
normal_beats = feats[~feats["is_pvc"]] if len(feats) else feats


def render_summary():
    with st.container(border=True):
        st.subheader("Dự đoán nguy cơ & cảnh báo sớm", anchor=False)
        st.caption(source_label)
        for f in findings:
            body = (f"**Dấu hiệu:** {f.evidence}\n\n**Gợi ý:** {f.advice}  \n"
                    f"*Độ tin cậy của dự đoán: {f.confidence} · Nhóm: {f.code}*")
            alert = {"danger": st.error, "warning": st.warning, "normal": st.success}[f.level]
            alert(body, title=f"{LEVEL_TEXT[f.level]} · {f.name}", icon=LEVEL_ICON[f.level])
        st.caption(":material/info: Đây là **dự đoán và cảnh báo** tự động từ luật đơn giản trên 1 chuyển đạo, "
                   "**không phải chẩn đoán**. Chỉ bác sĩ tim mạch mới có thể chẩn đoán. "
                   f"Xem các chỉ số dẫn tới từng cảnh báo ở phần **{STEP_VIEW}** bên dưới.")
    with st.container(horizontal=True):
        st.metric("Nhịp tim TB", fmt(hrv["hr_mean"], ".0f", " bpm"), border=True)
        st.metric("Số đỉnh R", f"{len(res['r_peaks'])}", border=True, help=f"Trong {n_sec:.0f} s tín hiệu")
        st.metric("SDNN", fmt(hrv["sdnn_ms"], ".0f", " ms"), border=True, help="Độ lệch chuẩn khoảng NN")
        st.metric("RMSSD", fmt(hrv["rmssd_ms"], ".0f", " ms"), border=True)
        st.metric("QRS trung vị", fmt(1000 * np.nanmedian(normal_beats["qrs_width_s"]) if len(normal_beats) else np.nan,
                                      ".0f", " ms"), border=True)
        st.metric("ST trung vị", fmt(np.nanmedian(normal_beats["st_dev_mv"]) if len(normal_beats) else np.nan,
                                     "+.2f", " mV"), border=True)


if st.session_state.get("view") == ST_VIEW:
    st.sidebar.info("Phần **ST & động mạch vành** dùng bộ dữ liệu PhysioNet riêng; các lựa chọn ở thanh bên không áp dụng.",
                    icon=":material/info:")
else:
    render_summary()

# ----------------------------------------------------------------------------- phân tích từng bước
def _bullets(items):
    st.markdown("\n".join(f"- {x}" for x in items))


def render_steps(start):
    thr = diagnosis.rr_thresholds(feats)
    nb = normal_beats
    is_vf = any(f.code == "VF" for f in findings)
    if is_vf:
        st.error("Tín hiệu không có phức bộ QRS rõ ràng nên các đỉnh R ở bước 2-5 không đáng tin; "
                 "cảnh báo dựa trên phân tích phổ (bước 6).", icon=":material/emergency:")

    # Bước 1
    with st.container(border=True):
        st.markdown("#### Bước 1 · Tiền xử lý tín hiệu bằng DWT")
        d = res["dwt"]
        st.markdown(f"Phân rã wavelet **{processing.WAVELET}** {d['level']} mức. Bỏ hệ số xấp xỉ "
                    f"A{d['level']} (< {fs / 2 ** (d['level'] + 1):.2f} Hz, trôi đường nền) và lấy ngưỡng garrote "
                    f"các hệ số chi tiết (λ = {d['threshold']:.3f}) để khử nhiễu. Tín hiệu sạch (xanh) là đầu vào "
                    f"để đo mọi chỉ số ở các bước sau.")
        st.altair_chart(charts.ecg_chart(res, feats.iloc[0:0], start, win_len, True, height=200),
                        alt="Tín hiệu ECG thô và sau lọc DWT")

    # Bước 2
    with st.container(border=True):
        st.markdown("#### Bước 2 · Phát hiện đỉnh R bằng đường bao Hilbert")
        st.markdown("Đường bao Hilbert (màu cam) của dải QRS 5-40 Hz nhô cao tại mỗi phức bộ QRS; "
                    "vượt ngưỡng thích nghi thì ghi nhận một **đỉnh R**. Các đỉnh được đánh số **R1, R2…**, "
                    "con số giữa hai đỉnh là **khoảng RR (ms)**. Khoảng tô cam là nhịp đến sớm, tô đỏ là khoảng ngưng. "
                    "Tam giác tím là sóng P.")
        st.altair_chart(charts.rpeak_chart(res, feats, thr, start, win_len),
                        alt="Tín hiệu ECG với các đỉnh R được đánh số và khoảng RR giữa các đỉnh")
        with st.container(horizontal=True):
            st.metric("Số đỉnh R", f"{len(res['r_peaks'])}", border=True, help=f"Trong {n_sec:.0f} s")
            st.metric("Nhịp tim TB", fmt(hrv["hr_mean"], ".0f", " bpm"), border=True,
                      help="= 60 / RR trung bình")
            st.metric("Nhịp min – max", f"{fmt(hrv['hr_min'])} – {fmt(hrv['hr_max'])} bpm", border=True)
            st.metric("Sóng P phát hiện", f"{len(res['p_waves'])}", border=True)

    # Bước 3
    hr, cv = hrv["hr_mean"], hrv["cv_rr"]
    rr = feats["rr_prev_s"].dropna() if len(feats) else pd.Series(dtype=float)
    n_prem, n_pause = int((rr < thr["premature"]).sum()), int((rr > thr["pause"]).sum())
    with st.container(border=True):
        st.markdown("#### Bước 3 · Phân tích khoảng RR: tần số và độ đều của nhịp")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Khoảng RR từng nhịp và ngưỡng của luật**")
            st.altair_chart(charts.rr_rule_chart(feats, thr), alt="Khoảng RR từng nhịp với ngưỡng đến sớm và ngưng")
        with c2:
            st.markdown("**Nhịp tim tức thời so với vùng 60-100 bpm**")
            st.altair_chart(charts.hr_band_chart(feats), alt="Nhịp tim tức thời theo thời gian")
        with st.container(horizontal=True):
            st.metric("RR trung vị", fmt(thr["median"], ".3f", " s"), border=True)
            st.metric("CV của RR nền", fmt(100 * cv if cv == cv else np.nan, ".1f", " %"), border=True,
                      help="Độ lệch chuẩn / trung bình khoảng NN (đã loại nhịp ngoại tâm thu). ≤ 10% là nhịp đều")
            st.metric("RMSSD", fmt(hrv["rmssd_ms"], ".0f", " ms"), border=True)
            st.metric("Nhịp đến sớm", f"{n_prem}", border=True, help=f"RR < {thr['premature']:.2f} s")
            st.metric("RR dài nhất", fmt(rr.max() if len(rr) else np.nan, ".2f", " s"), border=True,
                      help=f"Ngưỡng ngưng xoang {thr['pause']:.2f} s")
        notes = []
        if hr == hr:
            notes.append(f"Nhịp tim **{hr:.0f} bpm**: " + (
                "dưới 60 bpm, là dấu hiệu **nhịp chậm** (tiêu chí của BRADY, CHB)." if hr < 60 else
                "trên 100 bpm, là dấu hiệu **nhịp nhanh** (tiêu chí của TACHY, CHF)." if hr > 100 else
                "nằm trong vùng bình thường 60-100 bpm."))
        if cv == cv:
            notes.append(f"CV của RR nhịp nền (đã loại ngoại tâm thu) **{100 * cv:.1f}%**: " + (
                "nhịp **không đều**, là tiêu chí của AF và SA." if cv > 0.10 else "nhịp đều."))
        notes.append(f"**{n_prem}** nhịp đến sớm (RR < 85% trung vị): " + (
            "ứng viên ngoại tâm thu, sẽ kiểm tra hình thái ở bước 4-5." if n_prem else "không có."))
        notes.append(f"**{n_pause}** khoảng ngưng > {thr['pause']:.2f} s: " + (
            "dấu hiệu **ngưng xoang** (SSS)." if n_pause else "không có."))
        _bullets(notes)

    # Bước 4
    p_ratio = nb["has_p"].mean() if len(nb) else np.nan
    pr_std = nb["pr_s"].std() if len(nb) and nb["pr_s"].notna().sum() > 2 else np.nan
    qrs_med = np.nanmedian(nb["qrs_width_s"]) if len(nb) else np.nan
    st_med = np.nanmedian(nb["st_dev_mv"]) if len(nb) else np.nan
    with st.container(border=True):
        st.markdown("#### Bước 4 · Hình thái nhịp: sóng P, độ rộng QRS, đoạn ST")
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Nhịp trung vị và các vùng đo**")
            mb = charts.median_beat_chart(res, feats)
            if mb is None:
                st.info("Không đủ nhịp để dựng nhịp trung vị.")
            else:
                st.altair_chart(mb, alt="Nhịp tim trung vị với vùng đo sóng P, QRS, ST và T")
            st.caption("ST đo tại J+60 ms (J+40 ms khi nhịp > 100 bpm) trừ mức đẳng điện (20 ms phẳng nhất của đoạn PR); "
                       "J là điểm cuối QRS theo đường bao Hilbert. Kênh đo ST giữ nguyên dải tần thấp của DWT.")
        with c2:
            st.markdown("**Độ rộng QRS từng nhịp**")
            st.altair_chart(charts.beat_metric_chart(
                feats, "qrs_width_s", "QRS (ms)", 1000, rules=[(120, "QRS rộng ≥ 120 ms", charts.C_R)], height=250),
                alt="Độ rộng QRS từng nhịp với ngưỡng 120 ms")
            st.markdown("**Độ lệch ST từng nhịp**")
            st.altair_chart(charts.beat_metric_chart(
                feats, "st_dev_mv", "ST (mV)", 1, ".2f", band=(-0.08, 0.10),
                rules=[(0.10, "ST chênh lên ≥ +0.10 mV", charts.C_R), (-0.08, "ST chênh xuống ≤ −0.08 mV", "#1971c2")],
                height=250),
                alt="Độ lệch ST từng nhịp với vùng bình thường")
        with st.container(horizontal=True):
            st.metric("Nhịp có P đi trước", fmt(100 * p_ratio if p_ratio == p_ratio else np.nan, ".0f", " %"), border=True)
            st.metric("Độ lệch PR", fmt(1000 * pr_std if pr_std == pr_std else np.nan, ".0f", " ms"), border=True,
                      help="PR ổn định (< 30 ms) là P thật dẫn xuống thất")
            st.metric("QRS trung vị", fmt(1000 * qrs_med if qrs_med == qrs_med else np.nan, ".0f", " ms"), border=True)
            st.metric("ST trung vị", fmt(st_med, "+.2f", " mV"), border=True)
        notes = []
        if p_ratio == p_ratio:
            unstable = pr_std == pr_std and pr_std > 0.03
            notes.append(f"Sóng P trước **{100 * p_ratio:.0f}%** QRS" + (
                f", PR lệch {1000 * pr_std:.0f} ms" if pr_std == pr_std else "") + ": " + (
                "**mất sóng P ổn định** (tiêu chí AF; nếu nhịp chậm thì xét CHB)." if p_ratio < 0.4 or unstable
                else "có sóng P ổn định, nhịp xuất phát từ nút xoang."))
        if qrs_med == qrs_med:
            notes.append(f"QRS trung vị **{1000 * qrs_med:.0f} ms**: " + (
                "**≥ 120 ms, dẫn truyền trong thất chậm** (tiêu chí LBBB; nếu kèm nhịp chậm < 45 bpm thì gợi ý nhịp thoát của CHB). "
                "Khi QRS rộng, ST không được đánh giá." if qrs_med >= 0.12 else "hẹp, dẫn truyền bình thường."))
        if st_med == st_med and (qrs_med != qrs_med or qrs_med < 0.12):
            notes.append(f"ST trung vị **{st_med:+.2f} mV**: " + (
                "**lệch khỏi đường đẳng điện**, là tiêu chí của thiếu máu cơ tim (ISCH)."
                if st_med >= 0.10 or st_med <= -0.08 else "nằm trong vùng đẳng điện (−0.08…+0.10 mV)."))
        _bullets(notes)

    # Bước 5
    bp = res["beat_pca"]
    with st.container(border=True):
        st.markdown("#### Bước 5 · PCA: phát hiện nhịp lạc hình thái")
        if bp is None:
            st.info("Không đủ nhịp để thực hiện PCA.")
        else:
            c1, c2 = st.columns([3, 2])
            with c1:
                st.altair_chart(charts.pc_scatter(bp, feats), alt="Phân bố nhịp trên mặt phẳng PC1-PC2")
            with c2:
                n_out = int(feats["pca_outlier"].sum())
                st.markdown(f"Mỗi nhịp (cửa sổ −0.25…+0.45 s quanh R) là một vector. PCA giữ **{bp['k']} PC** "
                            f"(≥ 95% phương sai). Nhịp cùng hình thái tụ thành một cụm; nhịp nằm xa cụm "
                            f"(SPE/T² lớn hoặc tương quan với nhịp mẫu < 0.85) bị đánh dấu **ngoại lai** (hình thoi).")
                st.metric("Nhịp ngoại lai PCA", f"{n_out}/{len(feats)}", border=True)
                st.metric("Nhịp kết luận là PVC", f"{int(feats['is_pvc'].sum())}", border=True,
                          help="Đến sớm + QRS rộng + (không P / ngoại lai PCA / nghỉ bù)")

    # Bước 6
    with st.container(border=True):
        st.markdown("#### Bước 6 · Đối chiếu tiêu chí của từng nhóm bệnh")
        st.markdown("Mỗi nhóm bệnh là một luật gồm nhiều **tiêu chí** lấy từ các bước trên. Thanh biểu đồ là tỉ lệ "
                    "**dấu hiệu** đã thỏa (không tính điều kiện loại trừ). Chỉ khi đủ tổ hợp theo luật thì "
                    "nhóm đó mới **kích hoạt cảnh báo** (màu đỏ).")
        if checks:
            st.altair_chart(charts.criteria_score_chart(checks), alt="Tỉ lệ tiêu chí thỏa của từng nhóm bệnh")
        for c in sorted(checks, key=lambda c: (not c.triggered, -c.score)):
            sign = [x for x in c.criteria if not x.excl] or c.criteria
            state = "KÍCH HOẠT CẢNH BÁO" if c.triggered and c.code != "NSR" else (
                "THỎA" if c.triggered else "không kích hoạt")
            icon = (":material/check_circle:" if c.code == "NSR" else ":material/warning:") if c.triggered \
                else ":material/radio_button_unchecked:"
            with st.expander(f"{c.name} — {state} ({sum(x.met for x in sign)}/{len(sign)} dấu hiệu)",
                             expanded=c.triggered, icon=icon):
                st.markdown(f"**Cơ chế:** {c.mechanism}")
                st.markdown(f"**Luật kết hợp:** `{c.logic}`")
                st.table(pd.DataFrame([{
                    "#": f"({i + 1})", "Tiêu chí": x.label, "Giá trị đo": x.value, "Ngưỡng của luật": x.threshold,
                    "Thỏa?": "✅ Có" if x.met else "❌ Không",
                    "Vai trò": ", ".join(filter(None, [x.note, "điều kiện loại trừ" if x.excl else ""])) or "dấu hiệu",
                } for i, x in enumerate(c.criteria)]), hide_index=True)
                if c.triggered and c.code != "NSR":
                    st.markdown(":red[**→ Đủ tổ hợp tiêu chí: phát cảnh báo nguy cơ.**]")
                elif not c.triggered:
                    st.markdown(":gray[→ Chưa đủ tổ hợp tiêu chí: không cảnh báo.]")

    # Bước 7
    with st.container(border=True):
        st.markdown("#### Bước 7 · Kết luận dự đoán")
        warn = [f for f in findings if f.level != "normal"]
        if warn:
            top = "Cảnh báo cao" if any(f.level == "danger" for f in warn) else "Cần lưu ý"
            st.markdown(f"Mức cảnh báo cao nhất: **{top}**. Tín hiệu có dấu hiệu gợi ý: "
                        + "; ".join(f"**{f.name}** (độ tin cậy {f.confidence})" for f in warn) + ".")
        else:
            st.markdown(f"**{findings[0].name}**: {findings[0].evidence}")
        st.warning("Kết quả là **dự đoán và cảnh báo** từ luật đơn giản trên 1 chuyển đạo, không phải chẩn đoán y khoa. "
                   "Người có triệu chứng (đau ngực, hồi hộp, khó thở, ngất) cần đi khám bác sĩ tim mạch.",
                   icon=":material/info:")


# ----------------------------------------------------------------------------- ST & động mạch vành
def _lead_table_view(tab):
    show = tab.copy()
    show["Kết luận"] = show.apply(charts.lead_status, axis=1)
    st.dataframe(show[["lead", "st_j_mv", "st60_mv", "st_slope_mv_s", "t_amp_mv", "q_ms", "q_mv", "r_mv", "ste_thr_mv",
                       "Kết luận"]], hide_index=True, alt="Số đo ST, T, Q từng chuyển đạo", column_config={
        "lead": "Chuyển đạo",
        "st_j_mv": st.column_config.NumberColumn("ST tại J (mV)", format="%+.2f"),
        "st60_mv": st.column_config.NumberColumn("ST tại J+60 (mV)", format="%+.2f"),
        "st_slope_mv_s": st.column_config.NumberColumn("Độ dốc ST (mV/s)", format="%+.1f",
                                                       help="(ST J+80 − ST J) / 80 ms: > 0.5 dốc lên, < −0.5 dốc xuống"),
        "t_amp_mv": st.column_config.NumberColumn("Sóng T (mV)", format="%+.2f"),
        "q_ms": st.column_config.NumberColumn("Q (ms)", format="%.0f"),
        "q_mv": st.column_config.NumberColumn("Q sâu (mV)", format="%.2f"),
        "r_mv": st.column_config.NumberColumn("R (mV)", format="%.2f"),
        "ste_thr_mv": st.column_config.NumberColumn("Ngưỡng ST↑ (mV)", format="%.2f"),
    })


def render_st_view():
    st.markdown("Phân tích **đoạn ST** trên ECG thật có ST bất thường từ PhysioNet, để **gợi ý vùng cơ tim và động mạch "
                "vành có thể liên quan**. ST đo theo quy ước lâm sàng: đẳng điện là đoạn PR phẳng nhất, điểm J là cuối "
                "QRS (đường bao Hilbert), ST lấy tại **J+60 ms** (J+40 ms khi nhịp > 100 bpm), trên kênh DWT giữ nguyên dải "
                "tần thấp. Nhiều chuyển đạo dùng **chung một mốc đỉnh R**.")
    if not st_data.available():
        st.warning("Chưa có dữ liệu trong `sample_data/st_db/`. Xem README để tải bộ dữ liệu.", icon=":material/folder_off:")
        return
    src = st.segmented_control("Bộ dữ liệu", ["PTB-XL · 12 chuyển đạo", "European ST-T · Holter 2 giờ"],
                               default="PTB-XL · 12 chuyển đạo", required=True, key="st_src")
    st.caption(":material/info: Đây là **gợi ý và cảnh báo**, không phải chẩn đoán. Xác định động mạch thủ phạm cần bác sĩ "
               "đọc ECG 12 chuyển đạo, men tim, siêu âm tim và chụp mạch vành.")

    if src == "PTB-XL · 12 chuyển đạo":
        cat = st_data.ptbxl_catalog()
        c1, c2 = st.columns([1, 2])
        with c1:
            grp = st.selectbox("Nhóm (nhãn chuyên gia PTB-XL)", list(st_data.PTBXL_GROUPS), key="ptb_grp",
                               format_func=lambda g: f"{st_data.PTBXL_GROUPS[g]} ({(cat.group == g).sum()})")
        sub = cat[cat.group == grp]
        with c2:
            eid = st.selectbox("Bản ghi", sub.ecg_id.tolist(), key="ptb_rec",
                               format_func=lambda e: f"ecg_id {e} · " + sub.set_index("ecg_id").loc[e, "scp"])
        row = sub.set_index("ecg_id").loc[eid]
        sex = "F" if row.sex == 1 else "M"
        rec, res = run_ptbxl(row.filename_hr, sex, float(row.age))
        tab, finds = res["table"], res["findings"]
        st.caption(f"Nhãn PTB-XL: **{row.group_name}** · mã SCP `{row.scp}` · {('Nữ' if sex == 'F' else 'Nam')}, "
                   f"{row.age:.0f} tuổi · {rec.fs:.0f} Hz, {len(rec.signal) / rec.fs:.0f} s, "
                   f"{len(res['multilead']['r_peaks'])} nhịp. Kết luận gốc (tiếng Đức): *{row.report}*")

        with st.container(border=True):
            st.markdown("##### Gợi ý vùng tổn thương / động mạch vành")
            if not finds:
                st.success("Không có chuyển đạo liền kề nào đạt ngưỡng ST chênh lên, ST chênh xuống, T âm hay sóng Q bệnh lý.",
                           icon=":material/check_circle:")
            for f in sorted(finds, key=lambda f: ["high", "medium", "low"].index(f.level)):
                fn, lvl = FINDING_ALERT[f.level]
                fn(f"**{f.pattern}** ở {', '.join(f.leads)} → động mạch có thể liên quan: **{f.artery}**\n\n"
                   + "\n".join(f"- {e}" for e in f.evidence), title=f"{lvl} · {f.territory}",
                   icon=":material/cardiology:")
        st.markdown("**Nhịp trung vị 12 chuyển đạo** (vạch liền: điểm J, vạch đứt: điểm đo ST)")
        st.altair_chart(charts.twelve_lead_chart(res["multilead"], tab), alt="Nhịp trung vị của 12 chuyển đạo")
        c1, c2 = st.columns([3, 2])
        with c1, st.container(border=True):
            st.markdown("**Lệch ST từng chuyển đạo so với ngưỡng**")
            st.altair_chart(charts.st_lead_bar_chart(tab), alt="Lệch ST tại J và J+60 từng chuyển đạo")
            st.caption("Mỗi chuyển đạo 2 cột: **đậm** = ST tại J (xét chênh lên), **nhạt** = ST tại J+60 (xét chênh xuống). "
                       "Vạch đỏ ngắn: ngưỡng ST chênh lên của chuyển đạo (0.10 mV; V2-V3 theo giới, tuổi). "
                       "Cần ≥ 2 chuyển đạo **liền kề** đạt ngưỡng.")
        with c2, st.container(border=True):
            st.markdown("**Vùng chuyển đạo → động mạch hay gặp**")
            st.table(pd.DataFrame([{"Vùng": t["name"], "Chuyển đạo": ", ".join(t["leads"]), "Động mạch": t["artery"]}
                                   for t in coronary.TERRITORIES.values()]
                                  + [{"Vùng": "Thành sau", "Chuyển đạo": "V1-V3 (soi gương), V7-V9",
                                      "Động mạch": "LCX hoặc RCA"},
                                     {"Vùng": "Lan toả", "Chuyển đạo": "aVR ↑ + ≥ 6 chuyển đạo ↓",
                                      "Động mạch": "Thân chung / nhiều nhánh"}]), hide_index=True)
        _lead_table_view(tab)
        return

    # ---- European ST-T
    cat = st_data.edb_catalog()
    recname = st.selectbox("Bản ghi", cat.record.tolist(), key="edb_rec",
                           format_func=lambda r: f"{r} · {cat.set_index('record').loc[r, 'vessel'] or '—'} · "
                                                 f"{cat.set_index('record').loc[r, 'leads']}")
    info = cat.set_index("record").loc[recname]
    comments, ml, trend, det, exp, agr, tab = run_edb(recname)
    st.caption(f"Header: {info.diagnosis} · {info.age_sex} · {info.minutes:.0f} phút, 250 Hz, "
               f"{len(ml['r_peaks'])} nhịp được dò.")
    with st.container(horizontal=True):
        st.metric("Đoạn ST chuyên gia", agr["expert"], border=True)
        st.metric("Đoạn ST app phát hiện", agr["detected"], border=True,
                  help="|ΔST| ≥ 0.1 mV so với 30 s đầu, kéo dài ≥ 30 s")
        st.metric("Độ nhạy theo đoạn", fmt(agr["se"], ".0f", " %"), border=True)
        st.metric("Độ dự đoán dương", fmt(agr["pp"], ".0f", " %"), border=True,
                  help="Đoạn app báo nhưng chuyên gia không đánh dấu thường do đổi tư thế / trục điện tim")
    with st.container(border=True):
        st.markdown("**Xu hướng ΔST theo thời gian** (dải xanh: ±0.1 mV; trên: đoạn của chuyên gia; dưới: đoạn app phát hiện)")
        st.altair_chart(charts.st_trend_chart(trend, exp, det), alt="Xu hướng lệch ST theo thời gian của từng chuyển đạo")
    if len(exp):
        opts = list(range(len(exp)))
        k = st.selectbox("So sánh hình dạng nhịp tại một đoạn ST của chuyên gia", opts, key="edb_ep",
                         format_func=lambda i: f"{exp.iloc[i].lead} · {'chênh lên' if exp.iloc[i].dir == '+' else 'chênh xuống'}"
                                               f" · phút {exp.iloc[i].start_s / 60:.1f}–{exp.iloc[i].end_s / 60:.1f}"
                                               f" · cực đại {exp.iloc[i].peak_mv:+.2f} mV")
        e = exp.iloc[k]
        fs, r, lead = ml["fs"], ml["r_peaks"], e.lead
        x, iso = ml["filtered_st"][lead], ml["iso"][lead]

        def beat_at(t0, t1):
            m = (r >= t0 * fs) & (r < t1 * fs)
            if m.sum() < 3:
                return None
            return processing.median_beat(x, r[m], fs) - float(np.nanmedian(iso[m]))
        mid = (e.start_s + e.end_s) / 2
        beats = {"Tham chiếu (30 s đầu)": beat_at(0, 30), f"Giữa đoạn ST (phút {mid / 60:.1f})": beat_at(mid - 15, mid + 15)}
        c1, c2 = st.columns([3, 2])
        with c1, st.container(border=True):
            ch = charts.beat_compare_chart(beats, fs, ml["median_pre_s"])
            if ch is not None:
                st.altair_chart(ch, alt="So sánh nhịp trung vị lúc tham chiếu và trong đoạn ST")
        with c2:
            region = {"III": "Thành dưới → RCA hoặc LCX", "I": "Thành bên cao → LCX / nhánh chéo",
                      "V1": "Vách → LAD", "V2": "Vách – trước → LAD", "V3": "Thành trước → LAD",
                      "V4": "Thành trước → LAD", "V5": "Thành bên → LCX / LAD", "V6": "Thành bên → LCX"}
            nl = coronary.norm_lead(lead)
            st.markdown(f"Chuyển đạo **{lead}** nhìn vùng: **{region.get(nl, '—')}**.")
            st.markdown(f"Chẩn đoán chụp mạch trong header: **{info.vessel or info.diagnosis}**.")
            st.caption("Holter chỉ có 2 chuyển đạo nên không thể định vị động mạch thủ phạm; đối chiếu này chỉ để "
                       "quan sát vùng mà chuyển đạo phản ánh. Muốn truy động mạch cần dữ liệu 12 chuyển đạo (tab PTB-XL).")
    st.markdown("**Số đo trung vị trên toàn bản ghi 2 giờ**")
    _lead_table_view(tab)


# ----------------------------------------------------------------------------- tabs chi tiết
view = st.segmented_control(
    "Phần phân tích",
    [STEP_VIEW, ST_VIEW, "Tín hiệu ECG", "Tiền xử lý DWT", "Biến đổi Hilbert", "PCA", "Nhịp tim (HRV)",
     "Đánh giá phát hiện R", "Bài báo 17"],
    default=STEP_VIEW, required=True, key="view", label_visibility="collapsed")

win_len = min(10.0, n_sec)
if view in (STEP_VIEW, "Tín hiệu ECG", "Biến đổi Hilbert", "Tiền xử lý DWT"):
    start = st.slider("Cửa sổ hiển thị bắt đầu tại (s)", 0.0, max(n_sec - win_len, 0.0), 0.0, 0.5,
                      disabled=n_sec <= win_len)

if view == STEP_VIEW:
    render_steps(start)

elif view == ST_VIEW:
    render_st_view()

elif view == "Tín hiệu ECG":
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c2:
        show_raw = st.toggle("Hiện tín hiệu thô", value=True)
        show_clean = st.toggle("Hiện tín hiệu gốc (sạch)", value=False, disabled=clean is None)
    with c1:
        st.markdown("Đỉnh R: :red[● nhịp thường (N)] · :orange[● ngoại tâm thu (V)] · :violet[▼ sóng P]")
    st.altair_chart(charts.ecg_chart(res, feats, start, win_len, show_raw, clean if show_clean else None),
                    alt="Tín hiệu ECG với các đỉnh R và sóng P được phát hiện")
    with st.container(border=True):
        st.markdown("**Phổ mật độ công suất (Welch)**")
        st.altair_chart(charts.psd_chart(*res["psd"]), alt="Phổ công suất tín hiệu ECG sau lọc")
        st.caption(f"Tần số trội {fmt(res['dominant_freq'], '.1f', ' Hz')} · độ nhọn (kurtosis) "
                   f"{fmt(res['kurtosis'], '.1f')} — ECG có QRS rõ thường kurtosis > 5; rung thất < 4.")

elif view == "Tiền xử lý DWT":
    d = res["dwt"]
    st.markdown(f"Wavelet **{processing.WAVELET}**, phân rã **{d['level']} mức** (công thức 1-2). "
                f"Hệ số xấp xỉ A{d['level']} (0-{fs / 2 ** (d['level'] + 1):.2f} Hz) bị loại để khử trôi đường nền; "
                f"hệ số chi tiết được lấy ngưỡng *garrote* với ngưỡng phổ quát "
                f"λ = σ·√(2 ln N) = **{d['threshold']:.3f}** (σ = {d['sigma']:.4f}).")
    if clean is not None:
        c = clean - np.mean(clean)
        snr_in = processing.snr_db(c, res["raw"] - np.mean(res["raw"]))
        snr_out = processing.snr_db(c, res["filtered"] - np.mean(res["filtered"]))
        mse = float(np.mean((res["filtered"] - np.mean(res["filtered"]) - c) ** 2))
        with st.container(horizontal=True):
            st.metric("SNR trước lọc", f"{snr_in:.2f} dB", border=True)
            st.metric("SNR sau lọc DWT", f"{snr_out:.2f} dB", border=True)
            st.metric("MSE sau lọc", f"{mse:.4f} mV²", border=True)
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Năng lượng hệ số theo mức**")
        st.altair_chart(charts.band_energy_chart(d["bands"]), alt="Năng lượng hệ số DWT theo mức trước và sau lấy ngưỡng")
    with c2, st.container(border=True):
        st.markdown("**|Hệ số chi tiết| theo thời gian** (tương tự hình 2)")
        st.altair_chart(charts.dwt_scalogram(d["coeffs"], d["level"], fs, len(res["raw"])),
                        alt="Biểu đồ hệ số DWT tuyệt đối theo thời gian và mức")
    st.altair_chart(charts.ecg_chart(res, feats.iloc[0:0], start, win_len, True), alt="So sánh tín hiệu thô và sau lọc DWT")

elif view == "Biến đổi Hilbert":
    disp = res["loop_dispersion"]
    st.markdown("Tín hiệu giải tích **z(t) = x(t) + j·H{x}(t)** (công thức 3) cho đường bao |z| và pha tức thời. "
                "Theo bài báo: với người **bình thường** các vòng quỹ đạo chồng khít quanh gốc 0 (hình 3), "
                "với người **bất thường** các vòng tản mát, lệch khỏi gốc (hình 4).")
    c1, c2 = st.columns([2, 3])
    with c1, st.container(border=True):
        st.markdown("**Quỹ đạo Hilbert (Re z, Im z)**")
        st.altair_chart(charts.hilbert_loop_chart(res["hilbert"]["analytic"], fs, start, win_len),
                        alt="Quỹ đạo pha của tín hiệu giải tích Hilbert")
        verdict = "chồng khít → giống hình 3 (bình thường)" if disp < 0.5 else "tản mát → giống hình 4 (bất thường)"
        st.metric("Chỉ số phân tán vòng", fmt(disp, ".2f"), help="Độ lệch trung bình giữa quỹ đạo từng nhịp và quỹ đạo trung bình (chuẩn hóa)")
        st.caption(f"Ngưỡng tham khảo 0.50 — hiện tại: {verdict}. Chỉ số chỉ mang tính minh họa: "
                   "nhiễu mạnh (SNR thấp) cũng làm chỉ số tăng.")
    with c2, st.container(border=True):
        st.markdown("**Đường bao Hilbert dùng phát hiện QRS**")
        st.altair_chart(charts.envelope_chart(res, start, win_len), alt="Đường bao Hilbert và tín hiệu ECG")
        st.markdown("**Tần số tức thời**")
        st.altair_chart(charts.inst_freq_chart(res, start, win_len), alt="Tần số tức thời từ pha Hilbert")

elif view == "PCA":
    bp, fp = res["beat_pca"], res["feature_pca"]
    if bp is None:
        st.warning("Không đủ nhịp để thực hiện PCA.")
    else:
        st.markdown(f"Ma trận nhịp **{res['beat_matrix'].shape[0]} nhịp × {res['beat_matrix'].shape[1]} mẫu** "
                    f"(cửa sổ −0.25 s … +0.45 s quanh đỉnh R). Hiệp phương sai **Cov = PPᵀ/(N−1)** (công thức 4), "
                    f"phân rã trị riêng; giữ **{bp['k']} PC** đạt ≥ 95% phương sai. "
                    f"Nhịp có thống kê SPE/T² ngoại lai được đánh dấu bất thường về hình thái.")
        with st.container(horizontal=True):
            st.metric("PC giữ lại (≥95%)", f"{bp['k']}", border=True)
            st.metric("Phương sai PC1", f"{100 * bp['ratio'][0]:.1f}%", border=True)
            st.metric("Nhịp ngoại lai PCA", f"{int(feats['pca_outlier'].sum())}", border=True)
            if fp is not None:
                st.metric("Giảm số đặc trưng", f"{fp['reduction_pct']:.1f}%", border=True,
                          help=f"PCA trên {fp['n_features']} đặc trưng nhịp; bài báo: 31.77%")
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            st.markdown("**Phương sai giải thích (scree)**")
            st.altair_chart(charts.scree_chart(bp), alt="Biểu đồ phương sai giải thích của các thành phần chính")
        with c2, st.container(border=True):
            st.markdown("**Không gian PC1 – PC2**")
            st.altair_chart(charts.pc_scatter(bp, feats), alt="Phân bố nhịp tim trên mặt phẳng PC1-PC2")
        c3, c4 = st.columns(2)
        with c3, st.container(border=True):
            st.markdown("**Chồng nhịp và nhịp trung bình**")
            st.altair_chart(charts.beats_overlay(res["beat_matrix"], bp, feats, fs), alt="Các nhịp tim chồng lên nhau")
        with c4, st.container(border=True):
            st.markdown("**3 vector riêng đầu tiên**")
            st.altair_chart(charts.eigvec_chart(bp, fs), alt="Ba vector riêng đầu tiên của PCA")
        if fp is not None:
            with st.expander("PCA trên vector đặc trưng (giảm chiều như bài báo)"):
                st.markdown(f"{fp['n_features']} đặc trưng: `{', '.join(fp['features'])}` → giữ {fp['k']} PC "
                            f"(≥95% phương sai) → giảm **{fp['reduction_pct']:.1f}%** số đặc trưng "
                            f"(bài báo: {paper_data.PAPER['pca_feature_reduction_pct']}%).")
                st.altair_chart(charts.scree_chart(fp), alt="Scree plot PCA trên vector đặc trưng")

elif view == "Nhịp tim (HRV)":
    c1, c2 = st.columns([3, 2])
    with c1, st.container(border=True):
        st.markdown("**Biểu đồ khoảng RR (tachogram)**")
        st.altair_chart(charts.tachogram(feats), alt="Khoảng RR theo thời gian")
    with c2, st.container(border=True):
        st.markdown("**Biểu đồ Poincaré**")
        st.altair_chart(charts.poincare(feats), alt="Biểu đồ Poincaré RRn và RRn+1")
    st.table(pd.DataFrame({
        "Chỉ số": ["Nhịp tim TB / min / max", "SDNN", "RMSSD", "pNN50", "Hệ số biến thiên RR",
                   "SD1 / SD2 (Poincaré)", "Nhịp có sóng P đi trước", "Số ngoại tâm thu thất"],
        "Giá trị": [f"{fmt(hrv['hr_mean'])} / {fmt(hrv['hr_min'])} / {fmt(hrv['hr_max'])} bpm",
                    fmt(hrv["sdnn_ms"], ".1f", " ms"), fmt(hrv["rmssd_ms"], ".1f", " ms"), fmt(hrv["pnn50"], ".1f", " %"),
                    fmt(100 * hrv["cv_rr"], ".1f", " %") if not np.isnan(hrv["cv_rr"]) else "—",
                    f"{fmt(hrv['sd1_ms'], '.1f')} / {fmt(hrv['sd2_ms'], '.1f')} ms",
                    fmt(100 * normal_beats["has_p"].mean() if len(normal_beats) else np.nan, ".0f", " %"),
                    f"{int(feats['is_pvc'].sum()) if len(feats) else 0}"],
        "Ngưỡng tham khảo": ["60-100 bpm", "> 50 ms (dài hạn)", "20-90 ms", "—", "< 10 % (nhịp đều)", "—", "≈ 100 %", "0"],
    }), hide_index=True)
    st.markdown("**Đặc trưng từng nhịp**")
    show = feats.drop(columns=["sample"]) if len(feats) else feats
    st.dataframe(show, hide_index=True, alt="Bảng đặc trưng từng nhịp tim", column_config={
        "beat": "Nhịp", "time_s": st.column_config.NumberColumn("t (s)", format="%.2f"),
        "rr_prev_s": st.column_config.NumberColumn("RR trước (s)", format="%.3f"),
        "rr_next_s": st.column_config.NumberColumn("RR sau (s)", format="%.3f"),
        "r_amp_mv": st.column_config.NumberColumn("Biên độ R (mV)", format="%.2f"),
        "qrs_width_s": st.column_config.NumberColumn("QRS (s)", format="%.3f"),
        "st_dev_mv": st.column_config.NumberColumn("ST (mV)", format="%+.2f"),
        "t_amp_mv": st.column_config.NumberColumn("T (mV)", format="%+.2f"),
        "has_p": "Có P", "pr_s": st.column_config.NumberColumn("PR (s)", format="%.3f"),
        "pca_outlier": "Ngoại lai PCA", "is_pvc": "PVC", "label": "Nhãn",
    })
    st.download_button("Tải bảng đặc trưng (CSV)", feats.to_csv(index=False).encode("utf-8-sig"),
                       "ecg_beat_features.csv", "text/csv", icon=":material/download:")

elif view == "Đánh giá phát hiện R":
    if truth is None:
        st.info("Tín hiệu tải lên không có nhãn đỉnh R chuẩn nên không tính được TP/FP/FN.", icon=":material/info:")
    elif len(truth) == 0:
        st.info("Kịch bản rung thất không có phức bộ QRS nên không có đỉnh R chuẩn để đánh giá.", icon=":material/info:")
    else:
        m = processing.match_peaks(res["r_peaks"], truth, fs)
        st.markdown("So khớp đỉnh R phát hiện với đỉnh R chuẩn của tín hiệu mô phỏng (dung sai ±75 ms), "
                    "tính theo công thức (5)-(8) của bài báo.")
        with st.container(horizontal=True):
            st.metric("Đỉnh R thực", m["actual"], border=True)
            st.metric("TP", m["tp"], border=True)
            st.metric("FN", m["fn"], border=True)
            st.metric("FP", m["fp"], border=True)
        res_df = pd.DataFrame({
            "Chỉ số": ["Độ nhạy SE (%)", "Độ dự đoán dương PP (%)", "F-measure (%)", "MSE"],
            "App (đoạn hiện tại)": [m["se"], m["pp"], m["fm"], m["mse"]],
            "Bài báo (14 bản ghi)": [99.88, 99.88, 99.88, 0.0766],
        })
        st.dataframe(res_df, hide_index=True, alt="So sánh hiệu năng phát hiện đỉnh R với bài báo",
                     column_config={"App (đoạn hiện tại)": st.column_config.NumberColumn(format="%.4f"),
                                    "Bài báo (14 bản ghi)": st.column_config.NumberColumn(format="%.4f")})
        with st.expander("Kiểm tra trên toàn bộ 14 bản ghi Bảng 1 (mô phỏng)"):
            if st.toggle("Chạy đánh giá hàng loạt", key="batch"):
                rows = []
                for _, r in paper_tbl.iterrows():
                    s2, r2, *_ = run_synthetic(r["profile"], float(duration), float(r["hr_bpm"]), float(r["snr_db"]),
                                               True, True, int(seed) if source != "Tải file CSV" else 7)
                    mm = processing.match_peaks(r2["r_peaks"], s2.r_peaks, s2.fs)
                    rows.append({"Bản ghi": int(r["record"]), "Thực": mm["actual"], "TP": mm["tp"], "FN": mm["fn"],
                                 "FP": mm["fp"], "SE (%)": mm["se"], "PP (%)": mm["pp"], "F-m (%)": mm["fm"]})
                bt = pd.DataFrame(rows)
                st.dataframe(bt, hide_index=True, alt="Kết quả phát hiện đỉnh R trên 14 bản ghi mô phỏng")
                tp, fn, fpp = bt["TP"].sum(), bt["FN"].sum(), bt["FP"].sum()
                st.caption(f"Tổng: SE = {100 * tp / (tp + fn):.2f}% · PP = {100 * tp / (tp + fpp):.2f}%")

elif view == "Bài báo 17":
    P = paper_data.PAPER
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader(P["title"], anchor=False)
        st.caption(f"{P['authors']} · {P['venue']} · Dữ liệu: {P['dataset']}")
        st.markdown(
            "**Phương pháp**: (1) DWT tiền xử lý — khử trôi đường nền & nhiễu; "
            "(2) Biến đổi Hilbert — ước lượng phổ, trích đặc trưng (đường bao, tần số tức thời); "
            "(3) PCA — giảm chiều đặc trưng theo phương sai, phát hiện đỉnh R và loạn nhịp từ trị riêng/vector riêng.\n\n"
            f"**Kết quả**: SE = {P['results']['SE']}%, PP = {P['results']['PP']}%, F-m = {P['results']['F-m']}%, "
            f"MSE = {P['results']['MSE']}; PCA giảm {P['pca_feature_reduction_pct']}% số đặc trưng, giữ "
            f"{P['pca_variance_kept']} phương sai; tỉ lệ FP = FN = {P['fp_fn_pct']}%.")
    with c2, st.container(border=True):
        st.markdown("**Kết luận: dự đoán / cảnh báo được bệnh gì?**")
        st.markdown(
            "- **Rung nhĩ (AF)** — sóng f, RR không đều (hình 5, bản ghi 102)\n"
            "- **Thiếu máu cơ tim (Ischemia)** — điểm J bất thường (hình 6, bản ghi 114)\n"
            "- **Nhịp nhanh / nhịp chậm** — từ nhịp tim tính theo đỉnh R\n"
            "- Mở rộng cho 9 nhóm: NSR, CHF, AF, VF, PVC, LBBB, CHB, ISCH, SSS")
    st.markdown("**Bảng 1 — TP, FP, FN sau khi áp dụng PCA** (kèm SE/PP/F-m/MSE tính lại theo công thức 5-8)")
    st.dataframe(paper_tbl, hide_index=True, alt="Bảng 1 của bài báo với các chỉ số tính lại", column_config={
        "record": "Bản ghi", "actual_r_peaks": "Đỉnh R thực", "tp": "TP", "fn": "FN", "fp": "FP",
        "snr_db": st.column_config.NumberColumn("SNR (dB)", format="%.2f"),
        "hr_bpm": st.column_config.NumberColumn("Nhịp tim (bpm)", format="%.1f"),
        "se_pct": st.column_config.NumberColumn("SE (%)", format="%.2f"),
        "pp_pct": st.column_config.NumberColumn("PP (%)", format="%.2f"),
        "fm_pct": st.column_config.NumberColumn("F-m (%)", format="%.2f"),
        "mse": st.column_config.NumberColumn("MSE", format="%.4f"), "profile": "Hồ sơ mô phỏng",
    })
    st.caption("Tổng 14 bản ghi: 30,064 đỉnh R thực, 30,016 TP, 35 FN, 35 FP, SNR TB 7.61 dB. "
               "Lưu ý: một số dòng trong bảng gốc có TP + FN ≠ số đỉnh thực (sai lệch nhỏ của bài báo).")
    with st.container(border=True):
        st.markdown("**FN và FP theo bản ghi** (tương tự hình 7)")
        st.altair_chart(charts.paper_fnfp_chart(paper_tbl), alt="Số nhịp FN và FP theo bản ghi")
    st.markdown("**9 nhóm loạn nhịp nêu trong bài báo**")
    st.table(pd.DataFrame(list(paper_data.ARRHYTHMIA_CLASSES.items()), columns=["Mã", "Tên"]), hide_index=True)
