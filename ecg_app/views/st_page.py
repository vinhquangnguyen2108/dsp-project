"""Trang 7 · ST & động mạch vành: đo đoạn ST trên ECG thật, gợi ý vùng cơ tim và động mạch có thể liên quan."""
import numpy as np
import pandas as pd
import streamlit as st

from core import charts as CH
from core import coronary as C
from core import st_data as S
from core import st_processing as SP

FINDING_ALERT = {"high": (st.error, "Cảnh báo cao"), "medium": (st.warning, "Cần lưu ý"), "low": (st.info, "Theo dõi")}
PTB, EDB = "PTB-XL · ECG 12 chuyển đạo", "European ST-T · Holter 2 giờ"


@st.cache_data(max_entries=24, show_spinner="Đang phân tích 12 chuyển đạo…")
def run_ptbxl(filename_hr: str, sex, age):
    rec = S.load_ptbxl(filename_hr)
    return rec, C.analyze_12lead(rec.signal, rec.fs, rec.leads, sex=sex, age=age)


@st.cache_data(max_entries=6, show_spinner="Đang phân tích bản ghi Holter 2 giờ (khoảng 7 000 nhịp, chừng nửa phút)…")
def run_edb(record: str):
    rec, eps = S.load_edb(record)
    ml = SP.analyze_multilead(rec.signal, rec.fs, rec.leads)
    trend = S.st_trend(ml)
    det = S.detect_st_episodes(trend)
    exp = S.expert_episodes_df(eps, rec.leads, rec.fs)
    tab = C.lead_table(ml)
    slim = {"fs": ml["fs"], "leads": ml["leads"], "r_peaks": ml["r_peaks"], "median_pre_s": ml["median_pre_s"],
            "filtered_st": {L: ml["per_lead"][L]["filtered_st"] for L in ml["leads"]},
            "iso": {L: ml["per_lead"][L]["features"]["iso_mv"].to_numpy() for L in ml["leads"]}}
    return slim, trend, det, exp, S.episode_agreement(exp, det), tab


def _fmt(v, f=".0f", unit=""):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:{f}}{unit}"


def _lead_table_view(tab):
    show = tab.copy()
    show["Kết luận"] = show.apply(CH.lead_status, axis=1)
    st.dataframe(show[["lead", "st_j_mv", "st60_mv", "st_slope_mv_s", "t_amp_mv", "q_ms", "q_mv", "r_mv", "ste_thr_mv",
                       "Kết luận"]], hide_index=True, width="stretch", column_config={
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


def _ptbxl():
    cat = S.ptbxl_catalog()
    c1, c2 = st.columns([1, 2])
    with c1:
        grp = st.selectbox("Nhóm (nhãn chuyên gia PTB-XL)", list(S.PTBXL_GROUPS), key="ptb_grp",
                           format_func=lambda g: f"{S.PTBXL_GROUPS[g]} ({(cat.group == g).sum()})")
    sub = cat[cat.group == grp]
    with c2:
        eid = st.selectbox("Bản ghi", sub.ecg_id.tolist(), key="ptb_rec",
                           format_func=lambda e: f"ecg_id {e} · " + str(sub.set_index("ecg_id").loc[e, "scp"]))
    row = sub.set_index("ecg_id").loc[eid]
    sex = "F" if row.sex == 1 else "M"
    rec, res = run_ptbxl(row.filename_hr, sex, float(row.age))
    tab, finds = res["table"], res["findings"]
    st.caption(f"Nhãn PTB-XL: **{row.group_name}** · mã SCP `{row.scp}` · {'Nữ' if sex == 'F' else 'Nam'}, "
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
    st.altair_chart(CH.twelve_lead_chart(res["multilead"], tab))
    c1, c2 = st.columns([3, 2])
    with c1, st.container(border=True):
        st.markdown("**Lệch ST từng chuyển đạo so với ngưỡng**")
        st.altair_chart(CH.st_lead_bar_chart(tab), width="stretch")
        st.caption("Mỗi chuyển đạo 2 cột: **đậm** = ST tại J (xét chênh lên), **nhạt** = ST tại J+60 (xét chênh xuống). "
                   "Vạch đỏ ngắn: ngưỡng ST chênh lên của chuyển đạo (0.10 mV; V2-V3 theo giới, tuổi). "
                   "Cần ≥ 2 chuyển đạo **liền kề** đạt ngưỡng.")
    with c2, st.container(border=True):
        st.markdown("**Vùng chuyển đạo → động mạch hay gặp**")
        st.table(pd.DataFrame([{"Vùng": t["name"], "Chuyển đạo": ", ".join(t["leads"]), "Động mạch": t["artery"]}
                               for t in C.TERRITORIES.values()]
                              + [{"Vùng": "Thành sau", "Chuyển đạo": "V1-V3 (soi gương), V7-V9",
                                  "Động mạch": "LCX hoặc RCA"},
                                 {"Vùng": "Lan toả", "Chuyển đạo": "aVR ↑ + ≥ 6 chuyển đạo ↓",
                                  "Động mạch": "Thân chung / nhiều nhánh"}]), hide_index=True)
    _lead_table_view(tab)


def _edb():
    cat = S.edb_catalog()
    recname = st.selectbox("Bản ghi", cat.record.tolist(), key="edb_rec",
                           format_func=lambda r: f"{r} · {cat.set_index('record').loc[r, 'vessel'] or '—'} · "
                                                 f"{cat.set_index('record').loc[r, 'leads']}")
    info = cat.set_index("record").loc[recname]
    ml, trend, det, exp, agr, tab = run_edb(recname)
    st.caption(f"Header: {info.diagnosis} · {info.age_sex} · {info.minutes:.0f} phút, 250 Hz, "
               f"{len(ml['r_peaks'])} nhịp được dò.")
    with st.container(horizontal=True):
        st.metric("Đoạn ST chuyên gia", agr["expert"], border=True)
        st.metric("Đoạn ST app phát hiện", agr["detected"], border=True,
                  help="|ΔST| ≥ 0.1 mV so với 30 s đầu, kéo dài ≥ 30 s")
        st.metric("Độ nhạy theo đoạn", _fmt(agr["se"], ".0f", " %"), border=True)
        st.metric("Độ dự đoán dương", _fmt(agr["pp"], ".0f", " %"), border=True,
                  help="Đoạn app báo nhưng chuyên gia không đánh dấu thường do đổi tư thế / trục điện tim")
    with st.container(border=True):
        st.markdown("**Xu hướng ΔST theo thời gian** (dải xanh: ±0.1 mV; trên: đoạn của chuyên gia; dưới: đoạn app phát hiện)")
        st.altair_chart(CH.st_trend_chart(trend, exp, det))
    if len(exp):
        k = st.selectbox("So sánh hình dạng nhịp tại một đoạn ST của chuyên gia", list(range(len(exp))), key="edb_ep",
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
            return SP.median_beat(x, r[m], fs) - float(np.nanmedian(iso[m]))
        mid = (e.start_s + e.end_s) / 2
        beats = {"Tham chiếu (30 s đầu)": beat_at(0, 30), f"Giữa đoạn ST (phút {mid / 60:.1f})": beat_at(mid - 15, mid + 15)}
        c1, c2 = st.columns([3, 2])
        with c1, st.container(border=True):
            ch = CH.beat_compare_chart(beats, fs, ml["median_pre_s"])
            if ch is not None:
                st.altair_chart(ch, width="stretch")
        with c2:
            region = {"III": "Thành dưới → RCA hoặc LCX", "I": "Thành bên cao → LCX / nhánh chéo",
                      "V1": "Vách → LAD", "V2": "Vách – trước → LAD", "V3": "Thành trước → LAD",
                      "V4": "Thành trước → LAD", "V5": "Thành bên → LCX / LAD", "V6": "Thành bên → LCX"}
            st.markdown(f"Chuyển đạo **{lead}** nhìn vùng: **{region.get(C.norm_lead(lead), '—')}**.")
            st.markdown(f"Chẩn đoán chụp mạch trong header: **{info.vessel or info.diagnosis}**.")
            st.caption("Holter chỉ có 2 chuyển đạo nên không thể định vị động mạch thủ phạm; đối chiếu này chỉ để "
                       "quan sát vùng mà chuyển đạo phản ánh. Muốn truy động mạch cần dữ liệu 12 chuyển đạo (PTB-XL). "
                       "ST chênh xuống nói chung không chỉ ra được nhánh nào bị hẹp.")
    st.markdown("**Số đo trung vị trên toàn bản ghi 2 giờ**")
    _lead_table_view(tab)


def render():
    st.title("ST & động mạch vành")
    st.markdown("Phân tích **đoạn ST** trên ECG thật có ST bất thường từ PhysioNet, để **gợi ý vùng cơ tim và động mạch "
                "vành có thể liên quan**. ST đo theo quy ước lâm sàng: đẳng điện là đoạn PR phẳng nhất, điểm J là cuối "
                "QRS (đường bao Hilbert), ST lấy tại **J+60 ms** (J+40 ms khi nhịp > 100 lần/phút), trên kênh DWT giữ "
                "nguyên dải tần thấp. Nhiều chuyển đạo dùng **chung một mốc đỉnh R**.")
    if not S.available():
        st.error("Chưa có dữ liệu trong `sample_data/st_db/`. Xem mục *Dữ liệu ST* trong README.",
                 icon=":material/folder_off:")
        return
    st.caption(":material/info: Đây là **gợi ý và cảnh báo**, không phải chẩn đoán. Xác định động mạch thủ phạm cần bác sĩ "
               "đọc ECG 12 chuyển đạo, men tim, siêu âm tim và chụp mạch vành. Kiểm chứng: `python tools/eval_st.py`.")
    src = st.segmented_control("Bộ dữ liệu", [PTB, EDB], default=PTB, required=True, key="st_src")
    if src == PTB:
        _ptbxl()
    else:
        _edb()
