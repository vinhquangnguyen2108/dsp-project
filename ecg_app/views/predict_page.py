import numpy as np
import pandas as pd
import streamlit as st

from core import charts as CH
from core import experiments as E
from core import features as F
from core import io_mitbih as M
from core import predict as P

LEVEL = {"alert": (st.error, ":material/emergency:", "Nên tham khảo bác sĩ"),
         "warn": (st.warning, ":material/warning:", "Cần lưu ý"),
         "info": (st.info, ":material/info:", "Thông tin")}


@st.cache_data(show_spinner="Đang đọc file…", max_entries=8)
def load_sample(path: str) -> P.EcgInput:
    return P.read_wfdb_path(path)


@st.cache_data(show_spinner="Đang đọc file…", max_entries=8)
def load_wfdb(files: dict) -> P.EcgInput:
    return P.read_wfdb_upload(files)


@st.cache_data(show_spinner="Đang đọc file…", max_entries=8)
def load_csv(b: bytes, fs: float, unit: str, col: str, name: str, lead_name: str) -> P.EcgInput:
    return P.read_csv_bytes(b, fs, unit, col, name, None if lead_name == P.UNKNOWN_LEAD else lead_name)


@st.cache_data(show_spinner="Đang phân tích: DWT → dò R → đặc trưng → mô hình…", max_entries=16)
def run(_inp: P.EcgInput, key: str, lead: int, start: float, dur: float) -> dict:
    return P.analyze(_inp, lead, start, dur)


def _input() -> tuple[P.EcgInput | None, str]:
    mode = st.radio("Nguồn tín hiệu", ["Bản ghi mẫu có sẵn", "Tải file WFDB (.hea + .dat)", "Tải file CSV"],
                    horizontal=True)
    if mode == "Bản ghi mẫu có sẵn":
        samples = P.sample_records()
        if not samples:
            st.info("Chưa có bản ghi nào trong data/. Xem README để tải dữ liệu.")
            return None, ""
        labels = [s[0] for s in samples]
        i = st.selectbox("Bản ghi", range(len(samples)), format_func=lambda k: labels[k],
                         index=labels.index(next((x for x in labels if "208" in x or "200" in x), labels[0])))
        return load_sample(str(samples[i][1])), str(samples[i][1])
    if mode.startswith("Tải file WFDB"):
        up = st.file_uploader("Chọn cùng lúc các file của một bản ghi: .hea, .dat (và .atr nếu có, để so với nhãn chuyên gia)",
                              type=["hea", "dat", "atr"], accept_multiple_files=True)
        if not up:
            st.caption("Ví dụ: 100.hea + 100.dat + 100.atr. Tải dữ liệu mẫu theo hướng dẫn trong README.")
            return None, ""
        files = {f.name: f.getvalue() for f in up}
        try:
            return load_wfdb(files), "wfdb:" + "|".join(f"{n}:{len(b)}" for n, b in sorted(files.items()))
        except Exception as e:  # noqa: BLE001
            st.error(f"Không đọc được file WFDB: {e}")
            return None, ""
    up = st.file_uploader("File CSV / TXT: mỗi hàng một mẫu, cột tín hiệu là số (có thể kèm cột thời gian)",
                          type=["csv", "txt"])
    if not up:
        st.caption("Ví dụ cột: time_s, ecg_mv. Dấu phân cách , ; hoặc tab đều được.")
        return None, ""
    b = up.getvalue()
    try:
        cols = P.csv_columns(b)
    except Exception as e:  # noqa: BLE001
        st.error(f"Không đọc được CSV: {e}")
        return None, ""
    c1, c2, c3, c4 = st.columns(4)
    fs = c1.number_input("Tần số lấy mẫu (Hz)", 50.0, 5000.0, 360.0, step=1.0)
    unit = c2.selectbox("Đơn vị", ["mV", "µV", "V"])
    guess = next((c for c in cols if c.lower() not in ("time", "time_s", "t", "sample")), cols[0] if cols else None)
    col = c3.selectbox("Cột tín hiệu", cols, index=cols.index(guess) if guess in cols else 0)
    lead_name = c4.selectbox("Chuyển đạo đã ghi", [P.UNKNOWN_LEAD, "II", "I", "III", "V1", "V2", "V5", "Khác"],
                             help="Mô hình học trên chuyển đạo II (MLII). Chọn đúng để app cảnh báo phù hợp.")
    try:
        return (load_csv(b, fs, unit, col, up.name, lead_name),
                f"csv:{up.name}:{len(b)}:{fs}:{unit}:{col}:{lead_name}")
    except Exception as e:  # noqa: BLE001
        st.error(f"Không đọc được CSV: {e}")
        return None, ""


def render():
    st.title("6 · Dự đoán từ file điện tâm đồ")
    st.warning(P.DISCLAIMER, icon=":material/gpp_maybe:")
    if not E.model_ready():
        st.error("Chưa có mô hình. Chạy `python tools/run_all.py --model` (cần chạy run_all.py trước ít nhất một lần).")
        return
    _, meta = P.load_model()
    with st.expander("Mô hình dùng để dự đoán", expanded=False):
        mm = meta["metrics"]
        gnames = " + ".join("{} ({})".format(g, F.GROUPS[g]["name"]) for g in meta["groups"])
        st.markdown(
            f"Random Forest, nhóm đặc trưng **{gnames}** "
            f"(chọn tự động bằng kiểm định chéo theo bệnh nhân). Huấn luyện trên {meta['trained_on']}, "
            f"đánh giá trên {meta['evaluated_on']}: F1 vĩ mô **{mm['macro_f1']:.1f}%**.")
        st.dataframe(pd.DataFrame({"Lớp": [M.CLASS_NAMES[c] for c in M.CLASSES],
                                   "Độ nhạy Se (%)": [mm[f"Se_{c}"] for c in M.CLASSES],
                                   "+P (%)": [mm[f"P_{c}"] for c in M.CLASSES]}),
                     hide_index=True, width="content",
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["Độ nhạy Se (%)", "+P (%)"]})
        st.caption(f"Nhịp bất thường chỉ được tính là 'chắc chắn' khi xác suất ≥ {meta.get('tau', 0.5):.0%} "
                   "(ngưỡng chọn bằng kiểm định chéo trên DS1). Mức cảnh báo dựa trên số nhịp chắc chắn. "
                   "Mô hình chỉ học 4 loại nhịp; không phát hiện được nhồi máu, block nhánh, suy tim…")

    inp, key = _input()
    if inp is None:
        return

    # ---- chọn kênh và đoạn
    c1, c2, c3 = st.columns(3)
    lead = c1.selectbox("Chuyển đạo", range(len(inp.leads)), index=P.preferred_lead(inp.leads),
                        format_func=lambda i: inp.leads[i])
    total_min = inp.duration_s / 60
    if total_min > P.MAX_MIN:
        dur_min = c2.selectbox("Độ dài phân tích (phút)", [1, 5, 10, 30], index=2)
        start_min = c3.slider("Bắt đầu tại phút", 0.0, float(total_min - dur_min), 0.0, 1.0)
    else:
        dur_min, start_min = total_min, 0.0
        c2.metric("Thời lượng", f"{inp.duration_s:.0f} s")
        c3.metric("Tần số lấy mẫu", f"{inp.fs:g} Hz", "lấy mẫu lại về 360 Hz" if inp.fs != P.FS else None,
                  delta_color="off", delta_arrow="off")
    try:
        res = run(inp, key, lead, start_min * 60, dur_min * 60)
    except ValueError as e:
        st.error(str(e))
        return
    for w in res["warnings"]:
        st.warning(w, icon=":material/info:")

    # ---- tóm tắt
    s = res["summary"]
    st.header("Tóm tắt")
    m = st.columns(6)
    m[0].metric("Số nhịp", s["n_beats"])
    m[1].metric("Nhịp tim trung vị", f"{s['hr_median']:.0f} /phút", f"{s['hr_min']:.0f}–{s['hr_max']:.0f}", delta_color="off", delta_arrow="off")
    for c, k in zip(m[2:], M.CLASSES):
        c.metric(f"Nhịp {k}", f"{s['counts'][k]}", f"{s['pct'][k]:.1f}%", delta_color="off", delta_arrow="off")

    st.header("Gợi ý")
    for sug in res["suggestions"]:
        fn, icon, lv = LEVEL[sug["level"]]
        fn(f"**{lv} · {sug['title']}**\n\n{sug['detail']}\n\n*Nguồn: {sug['source']}. {sug['evidence']}*", icon=icon)

    # ---- tín hiệu
    st.header("Tín hiệu và nhịp được phân loại")
    b = res["beats"].copy()
    b["y"] = res["filtered"][b["sample"].to_numpy()]
    t0, seg = res["start_s"], res["dur_s"]
    ab = b[b["pred"] != "N"]
    c1, c2 = st.columns([1, 2])
    jump = c1.selectbox("Đi tới nhịp bất thường", ["—"] + [f"{r.time_s:.1f} s · {r.pred} ({r.prob:.0%})" for r in ab.itertuples()][:500])
    default = t0 if jump == "—" else max(t0, float(jump.split(" s")[0]) - 4)
    win = 10.0
    start = c2.slider("Cửa sổ 10 s bắt đầu tại (s)", float(t0), float(max(t0, t0 + seg - win)),
                      float(min(default, t0 + seg - win)), 0.5, key=f"win_{key}_{lead}_{jump}")
    a = int((start - t0) * P.FS)
    e = a + int(win * P.FS)
    t = t0 + np.arange(a, min(e, len(res["filtered"]))) / P.FS
    bw = b[(b["time_s"] >= start) & (b["time_s"] < start + win)]
    st.altair_chart(CH.pred_signal_chart(t, res["filtered"][a:e], bw, meta.get("tau", 0.5)), width="stretch")
    st.caption("Tín hiệu sau lọc DWT, đã lấy mẫu lại 360 Hz. Ký hiệu đặc = mô hình chắc chắn, rỗng = không chắc.")

    st.subheader("Khoảng RR theo thời gian")
    st.altair_chart(CH.rr_timeline_chart(b, res["af_windows"]), width="stretch")
    st.caption("Mỗi chấm là một nhịp. Nhịp đến sớm nằm thấp (RR ngắn). Dải nền cam = cửa sổ 32 nhịp mà luật rung nhĩ "
               "cho là RR không đều (nRMSSD > 0.10 và entropy > 0.70).")

    # ---- so với chuyên gia
    ref = res.get("reference")
    if ref:
        st.header("So sánh với nhãn chuyên gia")
        if "beats" in ref:
            d = ref["detection"]
            cc = st.columns(4)
            cc[0].metric("Dò đỉnh R · SE", f"{d['SE (%)']:.2f}%")
            cc[1].metric("Dò đỉnh R · PP", f"{d['PP (%)']:.2f}%")
            cc[2].metric("F1 vĩ mô phân loại", f"{ref['beats']['macro_f1']:.1f}%")
            cc[3].metric("Độ chính xác", f"{ref['beats']['acc']:.1f}%")
            c1, c2 = st.columns(2)
            c1.altair_chart(CH.confusion_chart(ref["beats"]["cm"], M.CLASSES, height=320), width="content")
            rc = ref["ref_counts"]
            c2.dataframe(pd.DataFrame({"Lớp": M.CLASSES, "Chuyên gia": [rc[c] for c in M.CLASSES],
                                       "Dự đoán": [s["counts"][c] for c in M.CLASSES],
                                       "Se (%)": [ref["beats"][f"Se_{c}"] for c in M.CLASSES],
                                       "+P (%)": [ref["beats"][f"P_{c}"] for c in M.CLASSES]}),
                         hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["Se (%)", "+P (%)"]})
            c2.caption(f"{ref['n_matched']} nhịp khớp được với nhãn (±75 ms).")
        if "rhythm_pct" in ref:
            st.markdown("**Nhịp điệu theo chuyên gia (% thời gian):** " + ", ".join(
                f"{k} {v:.0f}%" for k, v in sorted(ref["rhythm_pct"].items(), key=lambda kv: -kv[1]))
                + f" · Luật rung nhĩ của app: {s['af_pct']:.0f}% cửa sổ dương tính.")
            st.caption("AFIB = rung nhĩ, AFL = cuồng nhĩ, N = nhịp xoang, B = nhịp đôi thất, T = nhịp ba thất, "
                       "VT = nhịp nhanh thất, SBR = nhịp chậm xoang, NOD = nhịp bộ nối.")

    st.download_button("Tải bảng dự đoán từng nhịp (CSV)",
                       b.drop(columns=["y"]).to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"du_doan_{res['name']}.csv", mime="text/csv")
