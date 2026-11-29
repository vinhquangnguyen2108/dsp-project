"""Bộ dữ liệu ECG có ST bất thường (PhysioNet) và theo dõi xu hướng ST.

Nguồn (tải về sample_data/st_db/, giữ nguyên giấy phép gốc):
- European ST-T Database (edb, v1.0.0) — Taddei và cs., Eur Heart J 1992;13:1164-72.
  ODC-By 1.0. 12/90 bản ghi Holter 2 giờ, 250 Hz, 2 chuyển đạo, có chú thích đoạn ST
  của chuyên gia và chẩn đoán động mạch vành trong header.
- PTB-XL (v1.0.3) — Wagner và cs., Sci Data 2020;7:154. CC-BY 4.0.
  112/21 799 bản ghi 10 s, 12 chuyển đạo, 500 Hz, chọn theo nhóm vùng nhồi máu / thiếu máu.
Trích dẫn chung: Goldberger và cs., PhysioBank, PhysioToolkit, PhysioNet. Circulation 2000;101:e215.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import wfdb_io as W

ROOT = Path(__file__).resolve().parent.parent / "sample_data" / "st_db"
EDB = ROOT / "edb"
PTBXL = ROOT / "ptbxl"

PTBXL_GROUPS = {
    "NORM": "ECG bình thường",
    "ANT_MI": "Nhồi máu thành trước (thường LAD)",
    "INF_MI": "Nhồi máu thành dưới (thường RCA)",
    "LAT_MI": "Nhồi máu thành bên / sau (thường LCX)",
    "ISC_ANT": "Thiếu máu ST-T trước / bên",
    "ISC_INF": "Thiếu máu ST-T thành dưới",
}


def available() -> bool:
    return EDB.exists() and any(EDB.glob("*.hea")) and (PTBXL / "selection.csv").exists()


def edb_catalog() -> pd.DataFrame:
    rows = []
    for hea in sorted(EDB.glob("*.hea")):
        h = W.read_header(hea)
        info = [c for c in h["comments"] if not c.lower().startswith(("recorder", "medication"))]
        age_sex = next((c for c in info if c.lower().startswith("age")), "")
        dx = [c for c in info if c != age_sex]
        vessel = next((c for c in dx if "vessel" in c.lower() or "normal coronary" in c.lower()), "")
        rows.append({"record": hea.stem, "leads": " / ".join(s["lead"] for s in h["signals"]),
                     "vessel": vessel, "diagnosis": "; ".join(dx), "age_sex": age_sex,
                     "minutes": h["n_samp"] / h["fs"] / 60})
    return pd.DataFrame(rows)


def ptbxl_catalog() -> pd.DataFrame:
    df = pd.read_csv(PTBXL / "selection.csv")
    df["group_name"] = df["group"].map(PTBXL_GROUPS)
    return df


def load_edb(record: str):
    rec = W.read_record(EDB / record)
    ann = W.read_annotations(EDB / f"{record}.atr")
    eps = W.st_episodes(ann, len(rec.signal))
    return rec, eps


def load_ptbxl(filename_hr: str):
    return W.read_record(PTBXL / filename_hr)


# ----------------------------------------------------------------------------- xu hướng ST (Holter)
def st_trend(ml: dict, ref_s: float = 30.0, smooth_s: float = 30.0) -> pd.DataFrame:
    """ΔST từng nhịp so với mức tham chiếu (trung vị ST trong ref_s giây đầu), làm trơn trung vị trượt."""
    fs = ml["fs"]
    out = []
    for lead in ml["leads"]:
        f = ml["per_lead"][lead]["features"][["time_s", "st_dev_mv", "rr_prev_s"]].copy()
        ref = float(np.nanmedian(f.loc[f.time_s <= ref_s, "st_dev_mv"]))
        f["d_st"] = f["st_dev_mv"] - ref
        k = max(int(round(smooth_s / max(np.nanmedian(f["rr_prev_s"]), 0.3))), 3)
        f["d_st_smooth"] = f["d_st"].rolling(k, center=True, min_periods=max(k // 3, 1)).median()
        f["lead"] = lead
        f["ref_mv"] = ref
        out.append(f)
    return pd.concat(out, ignore_index=True)


def detect_st_episodes(trend: pd.DataFrame, thr: float = 0.10, min_s: float = 30.0, gap_s: float = 30.0) -> pd.DataFrame:
    """Đoạn ST theo tiêu chí kiểu European ST-T: |ΔST| ≥ 0.1 mV kéo dài ≥ 30 s (gộp khoảng hở < 30 s)."""
    rows = []
    for lead, g in trend.groupby("lead", sort=False):
        t, v = g["time_s"].to_numpy(), g["d_st_smooth"].to_numpy()
        for sign in (1, -1):
            on = np.nan_to_num(sign * v) >= thr
            segs, i = [], 0
            while i < len(on):
                if on[i]:
                    j = i
                    while j + 1 < len(on) and on[j + 1]:
                        j += 1
                    segs.append([t[i], t[j]])
                    i = j + 1
                else:
                    i += 1
            merged = []
            for s in segs:
                if merged and s[0] - merged[-1][1] < gap_s:
                    merged[-1][1] = s[1]
                else:
                    merged.append(s)
            for a, b in merged:
                if b - a >= min_s:
                    m = (t >= a) & (t <= b)
                    rows.append({"lead": lead, "dir": "+" if sign > 0 else "-", "start_s": a, "end_s": b,
                                 "peak_mv": float(sign * np.nanmax(sign * v[m]))})
    return pd.DataFrame(rows, columns=["lead", "dir", "start_s", "end_s", "peak_mv"])


def episode_agreement(expert: pd.DataFrame, detected: pd.DataFrame) -> dict:
    """Độ nhạy / độ dự đoán dương theo đoạn: hai đoạn khớp khi cùng chuyển đạo, cùng chiều và chồng thời gian."""
    def overlap(a, b):
        return (a.lead == b.lead) and (a.dir == b.dir) and (min(a.end_s, b.end_s) > max(a.start_s, b.start_s))
    tp_e = sum(any(overlap(e, d) for d in detected.itertuples()) for e in expert.itertuples())
    tp_d = sum(any(overlap(d, e) for e in expert.itertuples()) for d in detected.itertuples())
    return {"expert": len(expert), "detected": len(detected), "hit": tp_e,
            "se": 100 * tp_e / len(expert) if len(expert) else np.nan,
            "pp": 100 * tp_d / len(detected) if len(detected) else np.nan}


def expert_episodes_df(eps: list[dict], leads: list[str], fs: float) -> pd.DataFrame:
    return pd.DataFrame([{"lead": leads[e["chan"]], "dir": e["dir"], "start_s": e["start"] / fs, "end_s": e["end"] / fs,
                          "peak_mv": (e.get("peak_uv") or np.nan) / 1000 if e.get("peak_uv") is not None else np.nan}
                         for e in eps], columns=["lead", "dir", "start_s", "end_s", "peak_mv"])
