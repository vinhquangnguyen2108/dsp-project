"""Dự đoán từ một file ECG bất kỳ: đọc → chuẩn hóa → DWT → dò R (Hilbert) → đặc trưng → mô hình → gợi ý.

KẾT QUẢ CHỈ LÀ DỰ ĐOÁN VÀ GỢI Ý PHỤC VỤ HỌC TẬP, KHÔNG PHẢI CHẨN ĐOÁN Y KHOA.

Hai nguồn gợi ý được tách bạch:
1. Mô hình học máy (RF, huấn luyện trên MIT-BIH DS1): lớp từng nhịp N / S / V / F.
2. Luật đơn giản trên khoảng RR: nhịp nhanh / chậm, khoảng ngừng, RR bất thường kiểu rung nhĩ.
"""
from __future__ import annotations

import io
import json
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sps

from . import experiments as E
from . import features as F
from . import io_mitbih as M
from . import preprocess as PP
from . import rpeak as RP
from . import wfdb_io as W

FS = M.FS
MAX_MIN = 31.0                 # phân tích tối đa 31 phút mỗi lần (đủ một bản ghi MIT-BIH 30:06)
PREFERRED_LEADS = ["MLII", "II", "ML2", "ECG II", "LEAD II", "V5", "ML5", "ECG1", "ECG", "I"]
LEAD_OK = {"MLII", "II", "ML2", "ECG II", "LEAD II"}
UNKNOWN_LEAD = "Không rõ"
DISCLAIMER = ("Kết quả chỉ là **dự đoán và gợi ý** của một mô hình học tập, có thể sai. "
              "Không dùng để tự chẩn đoán hay thay thế ý kiến bác sĩ.")

AF_WIN, AF_STEP = 32, 16
AF_NRMSSD, AF_ENTROPY = 0.10, 0.70   # ngưỡng mỗi cửa sổ (theo Dash et al. 2009, nới cho cửa sổ ngắn)
# Ngưỡng % cửa sổ cho cả bản ghi, kiểm chứng trên 48 bản ghi MIT-BIH: bản ghi có rung nhĩ ≥ 41%,
# bản ghi không rung nhĩ ≤ 34% (200: nhịp đôi thất), đa số < 20%.
AF_ALERT_PCT, AF_WARN_PCT = 40.0, 15.0


@dataclass
class EcgInput:
    name: str
    fs: float
    signal: np.ndarray                  # (n, kênh), mV
    leads: list[str]
    ann_sample: np.ndarray | None = None   # nhãn từng nhịp (theo fs gốc)
    ann_symbol: np.ndarray | None = None
    rhythm: list[tuple[int, str]] = field(default_factory=list)  # (mẫu, nhãn nhịp điệu "(AFIB"...)
    source: str = ""

    @property
    def duration_s(self) -> float:
        return len(self.signal) / self.fs


# ----------------------------------------------------------------------------- đọc file
def _annotations(path: Path) -> tuple[np.ndarray | None, np.ndarray | None, list]:
    if not path.exists():
        return None, None, []
    ann = W.read_annotations(path)
    beats = [a for a in ann if a["sym"] in M.AAMI]
    rhythm = [(a["sample"], a["aux"]) for a in ann if a["aux"].startswith("(")]
    if not beats:
        return None, None, rhythm
    return (np.array([a["sample"] for a in beats], int), np.array([a["sym"] for a in beats]), rhythm)


def read_wfdb_path(base: str | Path, source: str = "") -> EcgInput:
    base = Path(base)
    rec = W.read_record(base)
    # .atr: nhãn từng nhịp (mitdb, incartdb, svdb) và/hoặc nhãn nhịp điệu "(AFIB"… (afdb chỉ có nhịp điệu).
    s, y, rh = _annotations(base.parent / (base.name + ".atr"))
    return EcgInput(name=base.name, fs=rec.fs, signal=rec.signal, leads=rec.leads, ann_sample=s, ann_symbol=y,
                    rhythm=rh, source=source or str(base.parent.name))


def read_wfdb_upload(files: dict[str, bytes]) -> EcgInput:
    """files: {tên file: nội dung}. Cần ít nhất .hea và file tín hiệu mà header trỏ tới."""
    heas = [n for n in files if n.lower().endswith(".hea")]
    if not heas:
        raise ValueError("Thiếu file .hea (header WFDB).")
    with tempfile.TemporaryDirectory() as d:
        for n, b in files.items():
            (Path(d) / Path(n).name).write_bytes(b)
        stem = Path(heas[0]).stem
        h = W.read_header(Path(d) / heas[0])
        missing = {s["file"] for s in h["signals"]} - {Path(n).name for n in files}
        if missing:
            raise ValueError(f"Thiếu file tín hiệu {', '.join(sorted(missing))} mà {heas[0]} tham chiếu.")
        return read_wfdb_path(Path(d) / stem, source="tải lên")


def read_csv_bytes(b: bytes, fs: float, unit: str = "mV", column: str | None = None,
                   name: str = "upload.csv", lead_name: str | None = None) -> EcgInput:
    """lead_name: chuyển đạo người dùng khai (CSV không ghi chuyển đạo); None = không rõ."""
    df = pd.read_csv(io.BytesIO(b), sep=None, engine="python")
    num = df.select_dtypes("number")
    if num.empty:
        raise ValueError("Không tìm thấy cột số trong file CSV.")
    time_like = [c for c in num.columns if str(c).lower().strip() in ("time", "time_s", "t", "thoi_gian", "sample")]
    cols = [c for c in num.columns if c not in time_like] or list(num.columns)
    if column is not None:
        cols = [column]
    scale = {"mV": 1.0, "µV": 1e-3, "V": 1e3}[unit]
    sig = num[cols].to_numpy(float) * scale
    leads = [lead_name or UNKNOWN_LEAD] if len(cols) == 1 else [str(c) for c in cols]
    return EcgInput(name=name, fs=float(fs), signal=sig, leads=leads, source="CSV tải lên")


def csv_columns(b: bytes) -> list[str]:
    df = pd.read_csv(io.BytesIO(b), sep=None, engine="python", nrows=50)
    return [str(c) for c in df.select_dtypes("number").columns]


def preferred_lead(leads: list[str]) -> int:
    up = [lead.upper().strip() for lead in leads]
    for p in PREFERRED_LEADS:
        if p in up:
            return up.index(p)
    return 0


def lead_warning(lead: str) -> str | None:
    if lead.upper().strip() in LEAD_OK:
        return None
    if lead == UNKNOWN_LEAD:
        return ("Không rõ chuyển đạo của file. Mô hình học trên chuyển đạo II/MLII; nếu file ghi chuyển đạo khác, "
                "kết quả phân loại kém tin cậy hơn.")
    return (f"Chuyển đạo '{lead}' không phải II/MLII như dữ liệu huấn luyện. Hình dạng QRS khác nên các đặc trưng "
            "dạng sóng (nhóm E) và kết quả phân loại kém tin cậy hơn.")


def sample_records() -> list[tuple[str, Path]]:
    """Các bản ghi có sẵn trong data/ để demo (mitdb chỉ lấy DS2: mô hình chưa thấy)."""
    out = []
    for r in M.DS2:
        if (M.MITDB_DIR / f"{r}.hea").exists():
            out.append((f"MIT-BIH {r} (DS2, chưa dùng huấn luyện)", M.MITDB_DIR / str(r)))
    for db, label in [("incartdb", "INCART"), ("svdb", "MIT-BIH SVDB"), ("afdb", "MIT-BIH AFDB"), ("nsrdb", "MIT-BIH NSRDB")]:
        d = M.ROOT / "data" / db
        if d.exists():
            for h in sorted(d.glob("*.hea")):
                if (d / (h.stem + ".dat")).exists():
                    out.append((f"{label} {h.stem}", d / h.stem))
    return out


# ----------------------------------------------------------------------------- mô hình
_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is None:
        import joblib
        _MODEL = (joblib.load(E.MODEL_PATH), json.loads(E.MODEL_META.read_text(encoding="utf-8")))
    return _MODEL


# ----------------------------------------------------------------------------- phân tích
def resample(x: np.ndarray, fs: float, fs_out: float = FS) -> np.ndarray:
    if abs(fs - fs_out) < 1e-6:
        return x
    fr = Fraction(fs_out / fs).limit_denominator(1000)
    return sps.resample_poly(x, fr.numerator, fr.denominator)


def af_windows(rr: np.ndarray, t: np.ndarray) -> pd.DataFrame:
    """Chỉ số bất thường RR trên cửa sổ 32 nhịp (trượt 16): nRMSSD và entropy Shannon chuẩn hóa.

    Rung nhĩ: RR vừa dao động mạnh (nRMSSD cao) vừa ngẫu nhiên (entropy cao). Ngoại tâm thu xen kẽ đều
    (nhịp đôi) cho nRMSSD cao nhưng entropy thấp (RR chỉ có 2 giá trị). Bỏ 2 RR lớn nhất và 2 nhỏ nhất
    mỗi cửa sổ để vài ngoại tâm thu lẻ không làm sai chỉ số.
    """
    rows = []
    for i in range(0, len(rr) - AF_WIN + 1, AF_STEP):
        w = rr[i:i + AF_WIN]
        ws = np.sort(w)[2:-2]
        keep = (w >= ws[0]) & (w <= ws[-1])
        wk = w[keep]
        nrmssd = np.sqrt(np.mean(np.diff(wk) ** 2)) / np.mean(wk)
        hist, _ = np.histogram(wk, bins=16)
        p = hist[hist > 0] / hist.sum()
        ent = float(-np.sum(p * np.log(p)) / np.log(16))
        rows.append({"t_start": t[i], "t_end": t[min(i + AF_WIN, len(t) - 1)], "nrmssd": nrmssd, "entropy": ent,
                     "af": bool(nrmssd > AF_NRMSSD and ent > AF_ENTROPY)})
    return pd.DataFrame(rows)


def _runs(labels: np.ndarray, cls: str) -> list[tuple[int, int]]:
    """Các chuỗi liên tiếp của lớp cls: [(chỉ số đầu, độ dài)]."""
    out, i = [], 0
    while i < len(labels):
        if labels[i] == cls:
            j = i
            while j < len(labels) and labels[j] == cls:
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def _bigeminy(labels: np.ndarray, cls: str = "V", min_cycles: int = 4) -> int:
    """Số lần xuất hiện mẫu N-X-N-X… liên tục ≥ min_cycles chu kỳ."""
    s = "".join("X" if c == cls else ("N" if c == "N" else "?") for c in labels)
    return s.count("NX" * min_cycles)


def analyze(inp: EcgInput, lead: int | None = None, start_s: float = 0.0, dur_s: float | None = None) -> dict:
    lead = preferred_lead(inp.leads) if lead is None else lead
    dur_s = min(dur_s or inp.duration_s, MAX_MIN * 60, inp.duration_s - start_s)
    a, b = int(start_s * inp.fs), int((start_s + dur_s) * inp.fs)
    x = np.asarray(inp.signal[a:b, lead], float)
    if np.isnan(x).any():
        ok = ~np.isnan(x)
        x = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    if len(x) < 10 * inp.fs:
        raise ValueError("Đoạn tín hiệu quá ngắn: cần ít nhất 10 giây.")
    x = resample(x, inp.fs)
    x = x - np.median(x)
    warnings = []
    if (w := lead_warning(inp.leads[lead])):
        warnings.append(w)
    if inp.fs < 100:
        warnings.append(f"Tần số lấy mẫu {inp.fs:g} Hz thấp: hình dạng QRS bị mất chi tiết.")
    amp = np.percentile(np.abs(x), 99)
    if amp < 0.1 or amp > 10:
        warnings.append(f"Biên độ đỉnh ~{amp:.2f} mV bất thường. Kiểm tra lại đơn vị (mV / µV).")

    d = PP.dwt_denoise(x, FS)
    peaks, env = RP.detect(d["filtered"], d["qrs_band"], FS)
    if len(peaks) < 8:
        raise ValueError("Dò được quá ít đỉnh R. Tín hiệu có thể không phải ECG hoặc nhiễu quá mạnh.")
    feats = F.extract(d["filtered"], peaks, FS)
    model, meta = load_model()
    proba = model.predict_proba(feats)
    classes = list(model.classes_)
    pred = np.array(classes)[proba.argmax(axis=1)]
    beats = pd.DataFrame({"beat": feats["idx"].to_numpy() + 1, "sample": feats["sample"].to_numpy(),
                          "time_s": start_s + feats["sample"].to_numpy() / FS, "pred": pred,
                          "prob": proba.max(axis=1), "rr_pre_s": feats["rr_pre"].to_numpy()})
    for i, c in enumerate(classes):
        beats[f"p_{c}"] = proba[:, i]

    rr = np.diff(peaks) / FS
    t_rr = start_s + peaks[1:] / FS
    # Luật rung nhĩ chỉ dùng RR giữa hai nhịp không phải V/F: ngoại tâm thu thất làm RR dao động
    # nhưng không phải rung nhĩ (kiểm chứng: 200, 208, 228 bị báo nhầm khi dùng mọi RR).
    lab_all = np.full(len(peaks), "N", dtype=object)
    lab_all[feats["idx"].to_numpy()] = pred
    ect = np.isin(lab_all, ["V", "F"])
    ok = ~(ect[:-1] | ect[1:])
    afw = (af_windows(rr[ok], t_rr[ok]) if ok.sum() >= AF_WIN
           else pd.DataFrame(columns=["t_start", "t_end", "nrmssd", "entropy", "af"]))
    res = {"name": inp.name, "lead": inp.leads[lead], "fs_in": inp.fs, "start_s": start_s, "dur_s": dur_s,
           "x": x, "filtered": d["filtered"], "peaks": peaks, "beats": beats, "rr": rr, "t_rr": t_rr,
           "af_windows": afw, "warnings": warnings, "meta": meta}
    res["summary"] = summarize(res)
    res["suggestions"] = suggest(res)
    if inp.ann_sample is not None or inp.rhythm:
        res["reference"] = compare_reference(inp, res, a, b)
    return res


def summarize(res: dict) -> dict:
    b, rr = res["beats"], res["rr"]
    counts = b["pred"].value_counts().reindex(M.CLASSES, fill_value=0)
    hr = 60 / np.median(rr)
    afw = res["af_windows"]
    return {"n_beats": len(res["peaks"]), "n_classified": len(b), "hr_median": hr,
            "hr_min": 60 / np.percentile(rr, 99), "hr_max": 60 / np.percentile(rr, 1),
            "counts": counts.to_dict(), "pct": (100 * counts / max(len(b), 1)).to_dict(),
            "pauses": int((rr > 2.0).sum()), "longest_rr": float(rr.max()),
            "af_pct": 100 * float(afw["af"].mean()) if len(afw) else 0.0,
            "low_conf_pct": 100 * float((b["prob"] < 0.5).mean())}


def suggest(res: dict) -> list[dict]:
    """Danh sách gợi ý. level: 'info' (bình thường), 'warn' (lưu ý), 'alert' (nên tham khảo bác sĩ)."""
    s, b, meta = res["summary"], res["beats"], res["meta"]["metrics"]
    tau = res["meta"].get("tau", 0.5)
    lab = b["pred"].to_numpy()
    sure = np.where((lab != "N") & (b["prob"].to_numpy() < tau), "N", lab)   # nhịp bất thường chắc chắn
    out = []

    def rel(c):
        return f"Độ tin cậy mô hình với lớp {c} trên bệnh nhân mới (DS2): độ nhạy {meta[f'Se_{c}']:.0f}%, +P {meta[f'P_{c}']:.0f}%."

    # ---- nhịp tim (luật)
    hr = s["hr_median"]
    if hr > 100:
        out.append({"level": "warn", "source": "Luật RR", "title": f"Nhịp nhanh (~{hr:.0f} lần/phút)",
                    "detail": "Nhịp tim trung vị > 100 lần/phút trong đoạn phân tích.", "evidence": f"RR trung vị {60 / hr:.2f} s"})
    elif hr < 60:
        out.append({"level": "warn", "source": "Luật RR", "title": f"Nhịp chậm (~{hr:.0f} lần/phút)",
                    "detail": "Nhịp tim trung vị < 60 lần/phút. Có thể bình thường ở người tập luyện hoặc khi ngủ.",
                    "evidence": f"RR trung vị {60 / hr:.2f} s"})
    if s["pauses"]:
        out.append({"level": "alert" if s["longest_rr"] > 3 else "warn", "source": "Luật RR",
                    "title": f"Khoảng ngừng tim ({s['pauses']} lần RR > 2 s)",
                    "detail": "Có khoảng giữa hai nhịp dài bất thường (gợi ý ngừng xoang hoặc block). Cũng có thể do bộ dò bỏ sót nhịp ở đoạn nhiễu.",
                    "evidence": f"RR dài nhất {s['longest_rr']:.2f} s"})
    # ---- rung nhĩ (luật)
    if s["af_pct"] >= AF_ALERT_PCT:
        out.append({"level": "alert", "source": "Luật RR", "title": "Gợi ý rung nhĩ (RR không đều hoàn toàn)",
                    "detail": f"{s['af_pct']:.0f}% cửa sổ 32 nhịp có RR vừa dao động mạnh vừa ngẫu nhiên. "
                              "Khi có rung nhĩ, nhịp đến sớm hàng loạt nên lớp S của mô hình kém tin cậy.",
                    "evidence": f"nRMSSD > {AF_NRMSSD}, entropy > {AF_ENTROPY}"})
    elif s["af_pct"] >= AF_WARN_PCT:
        out.append({"level": "warn", "source": "Luật RR", "title": "RR không đều từng đoạn",
                    "detail": f"{s['af_pct']:.0f}% cửa sổ có RR không đều kiểu rung nhĩ: có thể là cơn rung nhĩ ngắn hoặc ngoại tâm thu dày.",
                    "evidence": f"nRMSSD > {AF_NRMSSD}, entropy > {AF_ENTROPY}"})
    # ---- ngoại tâm thu (mô hình)
    for c, name, short in [("V", "Ngoại tâm thu thất", "PVC"), ("S", "Ngoại tâm thu trên thất", "PAC/PJC")]:
        n, pct = s["counts"][c], s["pct"][c]
        if c == "S" and s["af_pct"] >= AF_ALERT_PCT:
            continue
        if n == 0:
            continue
        n_sure = int((sure == c).sum())
        pct_sure = 100 * n_sure / max(len(lab), 1)
        runs = _runs(sure, c) or [(0, 0)]
        longest = max(L for _, L in runs)
        level = "alert" if (pct_sure > 10 or longest >= 3) else "warn" if pct_sure > 1 else "info"
        detail = (f"{n} nhịp ({pct:.1f}%) được dự đoán là {name.lower()} ({short}); "
                  f"{n_sure} nhịp trong đó mô hình chắc chắn (xác suất ≥ {tau:.0%}).")
        if longest >= 3:
            i0 = runs[[L for _, L in runs].index(longest)][0]
            detail += (f" Có chuỗi {longest} nhịp liên tiếp lúc {b['time_s'].iloc[i0]:.1f} s "
                       f"(gợi ý cơn nhịp nhanh {'thất' if c == 'V' else 'trên thất'} ngắn).")
        elif longest == 2:
            detail += " Có cặp đôi (2 nhịp liên tiếp)."
        if c == "V" and _bigeminy(sure, "V"):
            detail += " Có đoạn nhịp đôi thất (N-V-N-V…)."
        out.append({"level": level, "source": "Mô hình RF", "title": f"{name} — {n} nhịp", "detail": detail,
                    "evidence": rel(c)})
    if s["counts"]["F"]:
        out.append({"level": "info", "source": "Mô hình RF", "title": f"Nhịp hỗn hợp (F) — {s['counts']['F']} nhịp",
                    "detail": "Nhịp hòa trộn giữa dẫn truyền bình thường và ổ thất. Lớp này rất ít mẫu huấn luyện.",
                    "evidence": rel("F")})
    if not [o for o in out if o["level"] != "info"]:
        out.insert(0, {"level": "info", "source": "Mô hình + luật", "title": "Không thấy dấu hiệu bất thường rõ",
                       "detail": f"{s['pct']['N']:.0f}% nhịp được dự đoán bình thường, nhịp tim {hr:.0f} lần/phút, RR đều.",
                       "evidence": rel("N")})
    if s["low_conf_pct"] > 20:
        out.append({"level": "warn", "source": "Chất lượng", "title": "Nhiều nhịp mô hình không chắc chắn",
                    "detail": f"{s['low_conf_pct']:.0f}% nhịp có xác suất lớp cao nhất < 50%. Tín hiệu có thể nhiễu hoặc khác dữ liệu huấn luyện.",
                    "evidence": ""})
    order = {"alert": 0, "warn": 1, "info": 2}
    return sorted(out, key=lambda o: order[o["level"]])


def compare_reference(inp: EcgInput, res: dict, a: int, b: int) -> dict:
    """So sánh với nhãn chuyên gia nếu file có kèm (.atr)."""
    out = {}
    ratio = FS / inp.fs
    if inp.ann_sample is not None:
        m = (inp.ann_sample >= a) & (inp.ann_sample < b)
        ref_s = np.round((inp.ann_sample[m] - a) * ratio).astype(int)
        ref_c = np.array([M.AAMI[s] for s in inp.ann_symbol[m]])
        out["detection"] = RP.match(res["peaks"], ref_s, FS)
        bt = res["beats"]
        tol = int(0.075 * FS)
        j = np.searchsorted(ref_s, bt["sample"].to_numpy())
        cand = np.stack([np.clip(j - 1, 0, len(ref_s) - 1), np.clip(j, 0, len(ref_s) - 1)], axis=1)
        dist = np.abs(ref_s[cand] - bt["sample"].to_numpy()[:, None])
        k = cand[np.arange(len(bt)), dist.argmin(axis=1)]
        ok = dist.min(axis=1) <= tol
        true = np.where(ok, ref_c[k], "")
        sel = ok & np.isin(true, M.CLASSES)
        from .classify import evaluate
        out["beats"] = evaluate(true[sel], bt["pred"].to_numpy()[sel])
        out["n_matched"] = int(sel.sum())
        out["ref_counts"] = pd.Series(ref_c).value_counts().reindex(M.CLASSES + ["Q"], fill_value=0).to_dict()
    if inp.rhythm:
        rh = sorted(inp.rhythm)
        t0, t1 = a / inp.fs, b / inp.fs
        spans = []
        for i, (s, lab) in enumerate(rh):
            e = rh[i + 1][0] if i + 1 < len(rh) else len(inp.signal)
            lo, hi = max(s / inp.fs, t0), min(e / inp.fs, t1)
            if hi > lo:
                spans.append({"rhythm": lab.strip("(").strip("\x00"), "seconds": hi - lo})
        if spans:
            sp = pd.DataFrame(spans).groupby("rhythm")["seconds"].sum()
            out["rhythm_pct"] = (100 * sp / sp.sum()).round(1).to_dict()
    return out
