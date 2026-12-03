"""Gợi ý vùng cơ tim / động mạch vành có thể liên quan từ ECG nhiều chuyển đạo.

CHỈ LÀ DỰ ĐOÁN VÀ CẢNH BÁO, KHÔNG PHẢI CHẨN ĐOÁN. Xác định động mạch thủ phạm cần
ECG 12 chuyển đạo đọc bởi bác sĩ, men tim, siêu âm tim và chụp mạch vành.

Ngưỡng theo Định nghĩa toàn cầu lần thứ 4 về nhồi máu cơ tim (Thygesen và cs.,
Circulation 2018;138:e618-e651) và khuyến cáo AHA/ACCF/HRS 2009 về ECG thiếu máu
(Wagner và cs., Circulation 2009;119:e262-e270):
- ST chênh lên mới tại điểm J ở >= 2 chuyển đạo liền kề: >= 0.1 mV; riêng V2-V3:
  >= 0.2 mV (nam >= 40 tuổi), >= 0.25 mV (nam < 40), >= 0.15 mV (nữ).
- ST chênh xuống ngang/dốc xuống >= 0.05 mV ở >= 2 chuyển đạo liền kề.
- T âm > 0.1 mV ở >= 2 chuyển đạo liền kề có R ưu thế.
- Q bệnh lý: V2-V3 Q >= 20 ms hoặc QS; các chuyển đạo khác Q >= 30 ms và >= 0.1 mV, hoặc QS.
Quy ước vùng -> động mạch hay gặp (Wagner 2009; Zimetbaum & Josephson, NEJM 2003;348:933):
V1-V4 -> LAD; II, III, aVF -> RCA (đa số) hoặc LCX; I, aVL, V5-V6 -> LCX hoặc nhánh chéo LAD;
ST chênh xuống V1-V3 đơn độc -> thành sau (LCX/RCA); ST chênh xuống lan toả + ST chênh lên aVR
-> tổn thương thân chung / nhiều nhánh.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import signal as sps

from . import st_processing as P

ALIASES = {"AVR": "aVR", "AVL": "aVL", "AVF": "aVF", "MLIII": "III", "D3": "III", "MLII": "II", "MLI": "I",
           "D1": "I", "D2": "II"}
LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

TERRITORIES = {
    "ANT": {"name": "Vách – thành trước", "leads": ["V1", "V2", "V3", "V4"], "artery": "LAD (động mạch liên thất trước)"},
    "INF": {"name": "Thành dưới", "leads": ["II", "III", "aVF"], "artery": "RCA (đa số) hoặc LCX"},
    "LAT": {"name": "Thành bên", "leads": ["I", "aVL", "V5", "V6"], "artery": "LCX hoặc nhánh chéo của LAD"},
}
# cặp chuyển đạo liền kề (theo vị trí giải phẫu)
CONTIG = [("V1", "V2"), ("V2", "V3"), ("V3", "V4"), ("V4", "V5"), ("V5", "V6"),
          ("I", "aVL"), ("II", "aVF"), ("III", "aVF"), ("II", "III"), ("I", "V6"), ("aVL", "V5")]


def norm_lead(name: str) -> str:
    n = name.strip().upper()
    return ALIASES.get(n, n if not n.startswith("V") else n)


def ste_threshold(lead: str, sex: str | None = None, age: float | None = None) -> float:
    if lead in ("V2", "V3"):
        if sex in ("F", "nữ", 1, "1"):
            return 0.15
        if age is not None and np.isfinite(age) and age < 40:
            return 0.25
        return 0.20
    return 0.10


def _qrs_morphology(mb: np.ndarray, mq: np.ndarray, fs: float, pre_s: float) -> dict:
    """Q / R / S trên nhịp trung vị: khởi đầu & kết thúc QRS theo đường bao Hilbert."""
    nan = {"q_mv": np.nan, "q_ms": np.nan, "r_mv": np.nan, "s_mv": np.nan, "qs": False}
    if not np.all(np.isfinite(mb)):
        return nan
    c = int(pre_s * fs)
    env = np.abs(sps.hilbert(mq))
    w0, w1 = c - int(0.12 * fs), c + int(0.12 * fs)
    e = env[w0:w1]
    m = int(np.argmax(e))
    lft, rgt = m, m
    while lft > 0 and e[lft - 1] > 0.25 * e[m]:
        lft -= 1
    while rgt < len(e) - 1 and e[rgt + 1] > 0.25 * e[m]:
        rgt += 1
    on, off = w0 + lft, w0 + rgt
    iso = float(np.mean(mb[max(0, on - 2):on + 1]))  # mốc: điểm khởi đầu QRS (nối PR-QRS)
    seg = mb[on:off + 1] - iso
    if len(seg) < 3:
        return nan
    r_mv, s_mv = float(seg.max()), float(seg.min())
    k_r = int(np.argmax(seg))
    qs = bool(r_mv < 0.05 and s_mv <= -0.3)
    q_mv, q_ms = 0.0, 0.0
    if qs:
        q_mv, q_ms = -s_mv, (off - on) / fs * 1000
    elif k_r > 0:
        pre = seg[:k_r]
        if pre.min() < -0.02:
            # Q = đoạn âm liên tục ngay trước khi tín hiệu cắt lên đường đẳng điện để tạo sóng R
            k = k_r - 1
            while k >= 0 and pre[k] >= 0:
                k -= 1
            end = k
            while k >= 0 and pre[k] < 0:
                k -= 1
            run = pre[k + 1:end + 1]
            if len(run):
                q_mv = float(-run.min())
                q_ms = len(run) / fs * 1000
    return {"q_mv": q_mv, "q_ms": q_ms, "r_mv": r_mv, "s_mv": s_mv, "qs": qs}


def lead_table(ml: dict, sex: str | None = None, age: float | None = None) -> pd.DataFrame:
    fs = ml["fs"]
    rows = []
    for raw_name in ml["leads"]:
        L = norm_lead(raw_name)
        d = ml["per_lead"][raw_name]
        f = d["features"]
        med = lambda c: float(np.nanmedian(f[c])) if len(f) and f[c].notna().any() else np.nan  # noqa: E731
        mo = _qrs_morphology(d["median_beat"], d["median_qrs"], fs, ml["median_pre_s"])
        st_j, st60, slope, t_amp = med("st_j_mv"), med("st_dev_mv"), med("st_slope_mv_s"), med("t_amp_mv")
        thr = ste_threshold(L, sex, age)
        r_dom = bool(np.isfinite(mo["r_mv"]) and mo["r_mv"] >= 0.3 and mo["r_mv"] >= abs(mo["s_mv"]))
        ste = bool(np.isfinite(st_j) and st_j >= thr)
        std = bool(np.isfinite(st60) and st60 <= -0.05 and np.isfinite(st_j) and st_j <= -0.03
                   and np.isfinite(slope) and slope <= 0.5)
        twi = bool(r_dom and np.isfinite(t_amp) and t_amp <= -0.1)
        if L in ("V2", "V3"):
            pq = bool(mo["qs"] or (mo["q_ms"] >= 20 and mo["q_mv"] >= 0.05))
        else:
            pq = bool(mo["qs"] or (mo["q_ms"] >= 30 and mo["q_mv"] >= 0.1))
        if L in ("aVR", "V1"):  # QS / Q sâu ở aVR, V1 là bình thường
            pq = False
        if L == "aVR":
            twi = False
        rows.append({"lead": L, "st_j_mv": st_j, "st60_mv": st60, "st_slope_mv_s": slope, "t_amp_mv": t_amp,
                     "q_mv": mo["q_mv"], "q_ms": mo["q_ms"], "qs": mo["qs"], "r_mv": mo["r_mv"], "s_mv": mo["s_mv"],
                     "ste_thr_mv": thr, "STE": ste, "STD": std, "TWI": twi, "Q": pq})
    df = pd.DataFrame(rows)
    df["_o"] = df["lead"].map({k: i for i, k in enumerate(LEAD_ORDER)}).fillna(99)
    return df.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def _contig_hits(tab: pd.DataFrame, col: str, leads: list[str]) -> list[str]:
    pos = set(tab.loc[tab[col] & tab["lead"].isin(leads), "lead"])
    hit = set()
    for a, b in CONTIG:
        if a in pos and b in pos:
            hit |= {a, b}
    return [x for x in LEAD_ORDER if x in hit]


@dataclass
class TerritoryFinding:
    code: str
    territory: str
    artery: str
    level: str                     # "high" | "medium" | "low"
    pattern: str                   # mô tả dạng thay đổi
    leads: list[str]
    evidence: list[str] = field(default_factory=list)


def assess(tab: pd.DataFrame) -> list[TerritoryFinding]:
    present = set(tab["lead"])
    out: list[TerritoryFinding] = []
    val = tab.set_index("lead")
    fmt = lambda L, c: f"{L} {val.at[L, c]:+.2f} mV"  # noqa: E731
    std_all = list(tab.loc[tab["STD"], "lead"])

    for code, t in TERRITORIES.items():
        leads = [x for x in t["leads"] if x in present]
        if len(leads) < 2:
            continue
        ste = _contig_hits(tab, "STE", leads)
        q = _contig_hits(tab, "Q", leads)
        std = _contig_hits(tab, "STD", leads)
        twi = _contig_hits(tab, "TWI", leads)
        if ste:
            ev = ["ST chênh lên tại J: " + ", ".join(fmt(L, "st_j_mv") for L in ste)]
            artery = t["artery"]
            if code == "INF":
                recip = [L for L in ("I", "aVL") if L in std_all]
                lat_ste = [L for L in ("I", "aVL", "V5", "V6") if L in present and val.at[L, "STE"]]
                if "II" in present and "III" in present and val.at["III", "st_j_mv"] > val.at["II", "st_j_mv"] or recip:
                    artery = "Nghiêng về RCA"
                    ev.append("ST III > ST II" + (f"; soi gương ST chênh xuống ở {', '.join(recip)}" if recip else ""))
                elif lat_ste:
                    artery = "Nghiêng về LCX"
                    ev.append(f"Kèm ST chênh lên vùng bên ({', '.join(lat_ste)})")
            recip_any = [L for L in std_all if L not in t["leads"]]
            if recip_any:
                ev.append(f"Thay đổi soi gương (ST chênh xuống): {', '.join(recip_any)}")
            out.append(TerritoryFinding(f"STE_{code}", t["name"], artery, "high",
                                        "Dạng tổn thương cấp (ST chênh lên)", ste, ev))
        if q:
            ev = ["Q bệnh lý: " + ", ".join(f"{L} {val.at[L, 'q_ms']:.0f} ms/{val.at[L, 'q_mv']:.2f} mV"
                                           + (" (QS)" if val.at[L, "qs"] else "") for L in q)]
            out.append(TerritoryFinding(f"Q_{code}", t["name"], t["artery"], "medium",
                                        "Dấu vết nhồi máu cũ (sóng Q)", q, ev))
        if (std or twi) and not ste:
            ev = []
            if std:
                ev.append("ST chênh xuống ngang/dốc xuống: " + ", ".join(fmt(L, "st60_mv") for L in std))
            if twi:
                ev.append("T âm (chuyển đạo R ưu thế): " + ", ".join(fmt(L, "t_amp_mv") for L in twi))
            out.append(TerritoryFinding(f"ISC_{code}", t["name"], t["artery"], "low",
                                        "Thay đổi kiểu thiếu máu (ST chênh xuống / T âm)", sorted(set(std + twi), key=LEAD_ORDER.index),
                                        ev + ["Lưu ý: ST chênh xuống ít có giá trị định vị động mạch"]))

    # Thành sau: ST chênh xuống V1-V3 đơn độc, không ST chênh lên vùng trước
    post = [L for L in ("V1", "V2", "V3") if L in std_all]
    if len(post) >= 2 and not any(f.code == "STE_ANT" for f in out):
        out.append(TerritoryFinding("POST", "Thành sau", "LCX hoặc RCA (nhánh sau)", "medium",
                                    "ST chênh xuống V1-V3 (có thể là soi gương của ST chênh lên thành sau)", post,
                                    ["Nên đo thêm chuyển đạo V7-V9"]))
    # Thân chung / nhiều nhánh
    deep = list(tab.loc[(tab["st60_mv"] <= -0.1) & (tab["lead"] != "aVR"), "lead"])
    if "aVR" in present and val.at["aVR", "st_j_mv"] >= 0.1 and len(deep) >= 6:
        out.append(TerritoryFinding("LM", "Lan toả", "Thân chung LCA hoặc bệnh nhiều nhánh", "high",
                                    "ST chênh lên aVR + ST chênh xuống lan toả", ["aVR"] + deep,
                                    [f"aVR {val.at['aVR', 'st_j_mv']:+.2f} mV; ST chênh xuống ≥ 0.1 mV ở {len(deep)} chuyển đạo"]))
    return out


def analyze_12lead(sig: np.ndarray, fs: float, leads: list[str], sex=None, age=None) -> dict:
    ml = P.analyze_multilead(sig, fs, leads)
    tab = lead_table(ml, sex, age)
    return {"multilead": ml, "table": tab, "findings": assess(tab)}
