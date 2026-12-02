"""Dự đoán nguy cơ & cảnh báo sớm dựa trên luật (rule-based) từ đặc trưng đỉnh R, RR, QRS, ST, sóng P.

Mỗi luật trả về danh sách tiêu chí (giá trị đo, ngưỡng, có thỏa hay không) để giải thích từng bước.
Đây là DỰ ĐOÁN / CẢNH BÁO phục vụ học tập - KHÔNG phải chẩn đoán y khoa.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Finding:
    code: str          # mã nhóm (NSR, AF, PVC, ...)
    name: str          # tên tiếng Việt
    level: str         # "normal" | "warning" | "danger"
    confidence: str    # "cao" | "trung bình" | "thấp"
    evidence: str      # dấu hiệu quan sát được từ tín hiệu
    advice: str        # gợi ý hành động


@dataclass
class Criterion:
    label: str                 # tiêu chí
    value: str                 # giá trị đo được
    threshold: str             # ngưỡng của luật
    met: bool                  # tiêu chí có thỏa không
    note: str = ""             # vai trò trong luật (bắt buộc / thay thế...)
    excl: bool = False         # điều kiện loại trừ / điều kiện đánh giá (không tính vào điểm dấu hiệu)


@dataclass
class RuleCheck:
    code: str
    name: str
    logic: str                 # cách kết hợp tiêu chí
    mechanism: str             # cơ chế sinh lý: vì sao các chỉ số này cấu thành bệnh
    criteria: list[Criterion] = field(default_factory=list)
    triggered: bool = False

    @property
    def score(self) -> float:
        sign = [c for c in self.criteria if not c.excl] or self.criteria
        return sum(c.met for c in sign) / len(sign) if sign else 0.0


RULE_INFO = {
    "VF": ("Rung thất (VF)",
           "Tâm thất co bóp hỗn loạn, không còn phức bộ QRS: tín hiệu thành dao động gần hình sin 4-8 Hz, "
           "biên độ phân bố \"bẹt\" (kurtosis thấp) và năng lượng phổ dồn vào một dải hẹp."),
    "CHB": ("Block nhĩ-thất hoàn toàn (CHB)",
            "Xung động từ nhĩ không truyền xuống thất: nhĩ (sóng P) và thất (QRS) đập độc lập. "
            "Hệ quả: khoảng PR thay đổi liên tục, số sóng P nhiều hơn số QRS, thất đập chậm theo nhịp thoát."),
    "SSS": ("Ngưng xoang / Suy nút xoang (SSS)",
            "Nút xoang tạm ngừng phát xung nên có khoảng RR kéo dài bất thường (> 2 s), không có nhịp nào xen vào."),
    "AF": ("Rung nhĩ (AF)",
           "Nhĩ rung hỗn loạn (sóng f) thay cho sóng P, nút nhĩ-thất nhận xung ngẫu nhiên. Hệ quả: "
           "mất sóng P ổn định và khoảng RR không đều hoàn toàn (hình 5, bản ghi 102)."),
    "SA": ("Loạn nhịp xoang (SA)",
           "Nhịp vẫn xuất phát từ nút xoang (có sóng P, PR ổn định) nhưng tần số dao động theo hô hấp, "
           "nên RR không đều mà sóng P vẫn còn."),
    "PVC": ("Ngoại tâm thu thất (PVC)",
            "Một ổ lạc chỗ ở thất phát xung sớm. Xung lan qua cơ tim (không qua hệ dẫn truyền) nên nhịp đó "
            "đến sớm, QRS rộng và biến dạng, không có P đi trước, thường kèm nghỉ bù."),
    "LBBB": ("Block nhánh trái (LBBB)",
             "Nhánh trái bó His bị chặn nên thất trái khử cực muộn, lan chậm qua cơ tim. QRS kéo dài ≥ 120 ms."),
    "ISCH": ("Thiếu máu cơ tim (ISCH)",
             "Vùng cơ tim thiếu máu tạo dòng tổn thương nên điểm J và đoạn ST lệch khỏi đường đẳng điện "
             "(hình 6, bản ghi 114)."),
    "CHF": ("Gợi ý suy tim sung huyết (CHF)",
            "Tim suy bù bằng cường giao cảm: nhịp nhanh, biến thiên nhịp tim giảm mạnh; điện thế QRS thấp "
            "có thể do giãn buồng tim hoặc tràn dịch."),
    "BRADY": ("Nhịp chậm (Bradycardia)", "Tần số phát xung < 60 bpm (nút xoang chậm hoặc dẫn truyền bị chặn)."),
    "TACHY": ("Nhịp nhanh (Tachycardia)", "Tần số phát xung > 100 bpm (gắng sức, sốt, cường giáp, mất nước...)."),
    "NSR": ("Nhịp xoang bình thường (NSR)",
            "Mọi chỉ số nằm trong giới hạn: 60-100 bpm, RR đều, có sóng P trước QRS, QRS hẹp, ST đẳng điện."),
}


def _f(v, spec=".0f", unit=""):
    try:
        if v is None or np.isnan(v):
            return "—"
    except TypeError:
        pass
    return f"{v:{spec}}{unit}"


def _check(code, logic, criteria, triggered) -> RuleCheck:
    name, mech = RULE_INFO[code]
    return RuleCheck(code, name, logic, mech, criteria, bool(triggered))


def hrv_metrics(feats: pd.DataFrame, fs: float) -> dict:
    out = {"n_beats": len(feats), "hr_mean": np.nan, "hr_min": np.nan, "hr_max": np.nan,
           "sdnn_ms": np.nan, "rmssd_ms": np.nan, "pnn50": np.nan, "cv_rr": np.nan,
           "sd1_ms": np.nan, "sd2_ms": np.nan}
    rr = feats["rr_prev_s"].dropna().to_numpy()
    if len(rr) < 2:
        return out
    # NN: loại nhịp ngoại tâm thu và nhịp ngay sau nó
    ect = feats["is_pvc"].to_numpy() if "is_pvc" in feats else np.zeros(len(feats), bool)
    ok = ~(ect | np.r_[False, ect[:-1]])
    nn = feats.loc[ok, "rr_prev_s"].dropna().to_numpy()
    if len(nn) < 2:
        nn = rr
    d = np.diff(nn)
    hr = 60 / rr
    out.update({
        "hr_mean": 60 / rr.mean(), "hr_min": hr.min(), "hr_max": hr.max(),
        "sdnn_ms": 1000 * nn.std(ddof=1), "rmssd_ms": 1000 * np.sqrt(np.mean(d ** 2)) if len(d) else np.nan,
        "pnn50": 100 * np.mean(np.abs(d) > 0.05) if len(d) else np.nan,
        "cv_rr": nn.std(ddof=1) / nn.mean(),
        "sd1_ms": 1000 * np.std(d, ddof=1) / np.sqrt(2) if len(d) > 1 else np.nan,
    })
    if len(d) > 1:
        out["sd2_ms"] = 1000 * np.sqrt(max(2 * nn.var(ddof=1) - (np.std(d, ddof=1) ** 2) / 2, 0))
    return out


def rr_thresholds(feats: pd.DataFrame) -> dict:
    """Ngưỡng RR dùng trong các luật (để vẽ lên biểu đồ)."""
    rr = feats["rr_prev_s"].dropna() if len(feats) else pd.Series(dtype=float)
    med = float(rr.median()) if len(rr) else np.nan
    return {"median": med, "premature": 0.85 * med, "comp_pause": 1.15 * med,
            "pause": max(2.0, 1.8 * med) if not np.isnan(med) else 2.0}


def _pvc_parts(f: pd.DataFrame) -> dict:
    thr = rr_thresholds(f)
    med_w = np.nanmedian(f["qrs_width_s"]) if f["qrs_width_s"].notna().any() else np.nan
    premature = (f["rr_prev_s"] < thr["premature"]).to_numpy()
    wide_thr = max(0.12, 1.25 * med_w) if not np.isnan(med_w) else 0.12
    wide = (f["qrs_width_s"] > wide_thr).to_numpy()
    support = (~f["has_p"].astype(bool) | f["pca_outlier"].astype(bool) | (f["rr_next_s"] > thr["comp_pause"])).to_numpy()
    return {"premature": premature, "wide": wide, "support": support, "wide_thr": wide_thr}


def classify_beats(feats: pd.DataFrame) -> pd.DataFrame:
    f = feats.copy()
    if f.empty:
        f["is_pvc"] = []
        f["label"] = []
        return f
    p = _pvc_parts(f)
    f["is_pvc"] = p["premature"] & p["wide"] & p["support"]
    f["label"] = np.where(f["is_pvc"], "V", "N")
    return f


def diagnose(result: dict) -> tuple[list[Finding], dict, pd.DataFrame, list[RuleCheck]]:
    """Trả về (cảnh báo, chỉ số HRV, đặc trưng từng nhịp, danh sách kiểm tra tiêu chí từng bệnh)."""
    fs = result["fs"]
    feats = classify_beats(result["features"])
    hrv = hrv_metrics(feats, fs)
    findings: list[Finding] = []
    checks: list[RuleCheck] = []
    n = len(feats)
    dur = len(result["filtered"]) / fs

    # 1) Rung thất: dao động hỗn loạn, không có QRS rõ (kurtosis thấp, phổ tập trung 3-8 Hz)
    kurt, dom, conc = result["kurtosis"], result["dominant_freq"], result["spectral_concentration"]
    vf_c = [
        Criterion("Độ nhọn tín hiệu (kurtosis)", _f(kurt, ".1f"), "< 4 (ECG có QRS rõ: > 5)", bool(kurt < 4.0)),
        Criterion("Tần số trội của phổ", _f(dom, ".1f", " Hz"), "3 – 8.5 Hz", bool(3.0 <= dom <= 8.5)),
        Criterion("Năng lượng tập trung quanh tần số trội (±1 Hz)", _f(100 * conc, ".0f", " %"), "> 35 %", bool(conc > 0.35)),
    ]
    is_vf = all(c.met for c in vf_c)
    checks.append(_check("VF", "(1) VÀ (2) VÀ (3)", vf_c, is_vf))
    if is_vf:
        findings.append(Finding(
            "VF", "Dấu hiệu rung thất (VF)", "danger", "cao",
            f"Không có phức bộ QRS rõ ràng; kurtosis = {kurt:.1f} (ECG bình thường > 5); "
            f"tần số trội {dom:.1f} Hz, {100 * conc:.0f}% năng lượng quanh tần số này.",
            "Mẫu tín hiệu này tương ứng loạn nhịp nguy kịch. Nếu là tín hiệu thật của người bệnh: gọi cấp cứu ngay."))
        return findings, hrv, feats, checks

    if n < 3 or dur < 4:
        findings.append(Finding("N/A", "Không đủ dữ liệu để dự đoán", "warning", "thấp",
                                f"Chỉ phát hiện {n} đỉnh R trong {dur:.1f} s.",
                                "Cần tín hiệu dài hơn (≥ 10 s) và chất lượng tốt hơn."))
        return findings, hrv, feats, checks

    hr = hrv["hr_mean"]
    normal = feats[~feats["is_pvc"]]
    p_ratio = normal["has_p"].mean() if len(normal) else 0.0
    pr_std = normal["pr_s"].std() if normal["pr_s"].notna().sum() > 2 else np.nan
    p_count = len(result["p_waves"])
    qrs_med = np.nanmedian(normal["qrs_width_s"]) if len(normal) else np.nan
    st_med = np.nanmedian(normal["st_dev_mv"]) if len(normal) else np.nan
    r_med = np.nanmedian(np.abs(normal["r_amp_mv"])) if len(normal) else np.nan
    rr = feats["rr_prev_s"].dropna()
    thr = rr_thresholds(feats)
    med_rr = thr["median"]
    max_rr = rr.max() if len(rr) else np.nan
    n_pvc = int(feats["is_pvc"].sum())
    cv = hrv["cv_rr"]
    rmssd_rel = hrv["rmssd_ms"] / (1000 * med_rr) if med_rr else np.nan
    pr_std_ms = 1000 * pr_std if not np.isnan(pr_std) else np.nan

    # 2) Block tim hoàn toàn: nhịp thất chậm, P không liên quan QRS (PR thay đổi), số P > số QRS
    pr_var = bool(not np.isnan(pr_std) and pr_std > 0.04)
    p_excess = bool(p_count > 1.15 * n and p_ratio < 0.7)
    enough_p = bool(p_count >= 0.5 * n)
    escape = bool(hr < 45 and qrs_med >= 0.12 and p_count >= 0.8 * n and p_ratio < 0.8)
    is_chb = bool(hr < 50 and (((pr_var or p_excess) and enough_p) or escape))
    checks.append(_check("CHB", "(1) VÀ [ ((2) HOẶC (3)) VÀ (4)  —  HOẶC (5) ]", [
        Criterion("Nhịp thất trung bình", _f(hr, ".0f", " bpm"), "< 50 bpm", bool(hr < 50), "bắt buộc"),
        Criterion("Độ lệch khoảng PR giữa các nhịp", _f(pr_std_ms, ".0f", " ms"), "> 40 ms (PR không cố định)", pr_var,
                  "phân ly nhĩ-thất"),
        Criterion("Số sóng P / số QRS", f"{p_count}/{n} = {p_count / n:.2f}×; P trước QRS {100 * p_ratio:.0f}%",
                  "> 1.15× và P trước QRS < 70%", p_excess, "phân ly nhĩ-thất"),
        Criterion("Đủ sóng P để đánh giá", f"{p_count} sóng P", f"≥ 50% số QRS (≥ {0.5 * n:.0f})", enough_p, excl=True),
        Criterion("Nhịp thoát thất", f"HR {hr:.0f} bpm, QRS {_f(1000 * qrs_med, '.0f')} ms",
                  "HR < 45, QRS ≥ 120 ms, P ≥ 0.8×QRS, P trước QRS < 80%", escape, "thay thế"),
    ], is_chb))
    if is_chb:
        findings.append(Finding(
            "CHB", "Nguy cơ block nhĩ-thất hoàn toàn (CHB)", "danger", "trung bình",
            f"Nhịp thất chậm {hr:.0f} bpm; {p_count} sóng P / {n} phức bộ QRS; "
            f"khoảng PR không cố định (độ lệch {_f(pr_std_ms, '.0f')} ms), gợi ý phân ly nhĩ-thất.",
            "Nên đi khám tim mạch sớm; bác sĩ có thể chỉ định ECG 12 chuyển đạo, Holter."))

    # 3) Hội chứng suy nút xoang: ngưng xoang > 2 s
    pauses = rr[rr > thr["pause"]]
    has_pause = bool(len(pauses))
    checks.append(_check("SSS", "(1)", [
        Criterion("Khoảng RR dài nhất", f"{_f(max_rr, '.2f', ' s')} ({len(pauses)} khoảng ngưng)",
                  f"> {thr['pause']:.2f} s (= max(2 s; 1.8 × RR trung vị {_f(med_rr, '.2f')} s))", has_pause),
    ], has_pause))
    if has_pause:
        findings.append(Finding(
            "SSS", "Nguy cơ ngưng xoang / suy nút xoang (SSS)", "danger", "trung bình",
            f"{len(pauses)} khoảng ngưng, dài nhất {max_rr:.2f} s (RR trung vị {med_rr:.2f} s).",
            "Nên theo dõi Holter 24h và khám chuyên khoa nhịp tim."))

    # 4) Rung nhĩ: RR không đều + mất sóng P
    rr_mad_cv = 1.4826 * np.median(np.abs(rr - med_rr)) / med_rr if len(rr) > 3 else 0.0
    c_cv, c_rmssd, c_mad = bool(cv > 0.10), bool(rmssd_rel > 0.08), bool(rr_mad_cv > 0.07)
    irregular = c_cv and c_rmssd and c_mad
    # Sóng f có thể bị nhận nhầm là P; P thật có khoảng PR ổn định (độ lệch < 30 ms)
    p_unreliable = bool(p_ratio < 0.4 or (not np.isnan(pr_std) and pr_std > 0.03))
    is_af = irregular and p_unreliable and not has_pause
    checks.append(_check("AF", "(1) VÀ (2) VÀ (3) VÀ (4) VÀ (5)", [
        Criterion("Hệ số biến thiên RR (CV)", _f(100 * cv, ".1f", " %"), "> 10 %", c_cv, "RR không đều"),
        Criterion("RMSSD / RR trung vị", _f(100 * rmssd_rel, ".1f", " %"), "> 8 %", c_rmssd, "RR không đều"),
        Criterion("Độ phân tán RR bền vững (MAD/trung vị)", _f(100 * rr_mad_cv, ".1f", " %"), "> 7 %", c_mad,
                  "RR không đều, không bị 1-2 nhịp lạc chi phối"),
        Criterion("Sóng P không ổn định", f"P trước QRS {100 * p_ratio:.0f}%, PR lệch {_f(pr_std_ms, '.0f')} ms",
                  "P < 40% HOẶC PR lệch > 30 ms", p_unreliable, "mất sóng P / sóng f"),
        Criterion("Không có ngưng xoang", "có ngưng" if has_pause else "không", "không có khoảng ngưng", not has_pause,
                  "loại trừ SSS", excl=True),
    ], is_af))
    if is_af:
        findings.append(Finding(
            "AF", "Nguy cơ rung nhĩ (AF)", "danger", "cao" if cv > 0.15 else "trung bình",
            f"Khoảng RR không đều hoàn toàn (CV = {100 * cv:.1f}%, RMSSD = {hrv['rmssd_ms']:.0f} ms); "
            f"không có sóng P ổn định (PR lệch {_f(pr_std_ms, '.0f')} ms, "
            f"P trước {100 * p_ratio:.0f}% nhịp), có thể là sóng f như hình 5 (bản ghi 102).",
            "Nên khám tim mạch để xác nhận; rung nhĩ làm tăng nguy cơ đột quỵ."))

    is_sa = irregular and not p_unreliable and not has_pause and n_pvc == 0
    checks.append(_check("SA", "(1) VÀ (2) VÀ (3) VÀ (4)", [
        Criterion("RR không đều", f"CV {_f(100 * cv, '.1f')}%, RMSSD/RR {_f(100 * rmssd_rel, '.1f')}%, MAD {100 * rr_mad_cv:.1f}%",
                  "thỏa cả 3 tiêu chí RR của AF", irregular),
        Criterion("Sóng P ổn định", f"P trước QRS {100 * p_ratio:.0f}%, PR lệch {_f(pr_std_ms, '.0f')} ms",
                  "P ≥ 40% VÀ PR lệch ≤ 30 ms", not p_unreliable),
        Criterion("Không có ngưng xoang", "có ngưng" if has_pause else "không", "không", not has_pause, excl=True),
        Criterion("Không có ngoại tâm thu", f"{n_pvc} PVC", "0", n_pvc == 0, excl=True),
    ], is_sa))
    if is_sa:
        findings.append(Finding(
            "SA", "Loạn nhịp xoang (SA)", "warning", "thấp",
            f"RR dao động (CV = {100 * cv:.1f}%) nhưng vẫn có sóng P ở {100 * p_ratio:.0f}% nhịp.",
            "Thường lành tính (liên quan hô hấp); chỉ cần theo dõi nếu có triệu chứng."))

    # 5) Ngoại tâm thu thất (khi rung nhĩ, chỉ tính nhịp vừa rộng vừa bị PCA đánh dấu ngoại lai)
    parts = _pvc_parts(feats)
    outl = feats["pca_outlier"].astype(bool).to_numpy()
    if is_af:
        feats["is_pvc"] = feats["is_pvc"] & feats["pca_outlier"].astype(bool)
        feats["label"] = np.where(feats["is_pvc"], "V", "N")
        n_pvc = int(feats["is_pvc"].sum())
    pvc_c = [
        Criterion("Nhịp đến sớm", f"{int(parts['premature'].sum())} nhịp",
                  f"RR < 85% trung vị (< {_f(thr['premature'], '.2f')} s)", bool(parts["premature"].any()), "mỗi nhịp"),
        Criterion("QRS rộng / biến dạng", f"{int(parts['wide'].sum())} nhịp",
                  f"QRS > {1000 * parts['wide_thr']:.0f} ms", bool(parts["wide"].any()), "mỗi nhịp"),
        Criterion("Không có P / ngoại lai PCA / nghỉ bù", f"{int(parts['support'].sum())} nhịp",
                  f"ít nhất 1 trong 3 (nghỉ bù: RR sau > {_f(thr['comp_pause'], '.2f')} s)",
                  bool(parts["support"].any()), "mỗi nhịp"),
    ]
    logic = "Mỗi nhịp: (1) VÀ (2) VÀ (3)"
    if is_af:
        pvc_c.append(Criterion("Ngoại lai hình thái PCA (do đang có AF)", f"{int(outl.sum())} nhịp",
                               "SPE/T² ngoại lai hoặc tương quan mẫu < 0.85", bool(outl.any()), "mỗi nhịp"))
        logic += " VÀ (4)"
    pvc_c.append(Criterion("Số nhịp thỏa đồng thời các tiêu chí", f"{n_pvc}/{n} nhịp ({100 * n_pvc / n:.0f}%)",
                           "≥ 1 nhịp (> 20%: mức cảnh báo cao)", n_pvc > 0))
    logic += f"; cảnh báo khi ({len(pvc_c)}) ≥ 1 nhịp"
    checks.append(_check("PVC", logic, pvc_c, n_pvc > 0))
    if n_pvc:
        burden = 100 * n_pvc / n
        lbl = feats["label"].tolist()
        bigeminy = any(lbl[i:i + 4] == ["N", "V", "N", "V"] for i in range(len(lbl) - 3))
        trigeminy = any(lbl[i:i + 6] == ["N", "N", "V", "N", "N", "V"] for i in range(len(lbl) - 5))
        pattern = " - nhịp đôi" if bigeminy else (" - nhịp ba" if trigeminy else "")
        findings.append(Finding(
            "PVC", f"Dấu hiệu ngoại tâm thu thất (PVC{pattern})", "danger" if burden > 20 else "warning",
            "cao" if n_pvc >= 2 else "trung bình",
            f"{n_pvc}/{n} nhịp ({burden:.0f}%) đến sớm, QRS rộng/biến dạng, không có sóng P hoặc "
            f"được PCA đánh dấu ngoại lai về hình thái.",
            "Nếu xuất hiện thường xuyên hoặc có hồi hộp, nên khám tim mạch (Holter 24h, điện giải đồ)."))

    # 6) Block nhánh trái: QRS rộng ở nhịp nền
    is_lbbb = bool(qrs_med >= 0.12 and not is_chb)
    checks.append(_check("LBBB", "(1) VÀ (2)", [
        Criterion("QRS trung vị của nhịp nền", _f(1000 * qrs_med, ".0f", " ms"), "≥ 120 ms", bool(qrs_med >= 0.12)),
        Criterion("Không có block nhĩ-thất hoàn toàn", "có CHB" if is_chb else "không", "không có CHB", not is_chb,
                  "QRS rộng do nhịp thoát thất", excl=True),
    ], is_lbbb))
    if is_lbbb:
        findings.append(Finding(
            "LBBB", "Dấu hiệu block nhánh trái (LBBB) / rối loạn dẫn truyền trong thất", "warning", "trung bình",
            f"QRS trung vị = {1000 * qrs_med:.0f} ms (≥ 120 ms) ở các nhịp nền.",
            "Cần ECG 12 chuyển đạo để phân biệt LBBB/RBBB; nên khám nếu dấu hiệu mới xuất hiện."))

    # 7) Thiếu máu cơ tim: lệch điểm J / đoạn ST
    # (không đánh giá ST khi QRS rộng: đoạn ST thay đổi thứ phát do rối loạn dẫn truyền)
    narrow = bool(qrs_med < 0.12)
    st_dev = bool(st_med >= 0.10 or st_med <= -0.08)
    is_isch = narrow and st_dev
    checks.append(_check("ISCH", "(1) VÀ (2)", [
        Criterion("QRS hẹp (đánh giá được ST)", _f(1000 * qrs_med, ".0f", " ms"), "< 120 ms", narrow,
                  "QRS rộng làm ST thay đổi thứ phát", excl=True),
        Criterion("Lệch ST trung vị tại J+60 ms (J+40 khi HR > 100)", _f(st_med, "+.2f", " mV"), "≥ +0.10 mV HOẶC ≤ −0.08 mV", st_dev),
    ], is_isch))
    if is_isch:
        kind = "chênh lên" if st_med > 0 else "chênh xuống"
        findings.append(Finding(
            "ISCH", f"Nguy cơ thiếu máu cơ tim (ST {kind})", "danger", "trung bình",
            f"Độ lệch ST/điểm J trung vị = {st_med:+.2f} mV so với đường đẳng điện (như hình 6, bản ghi 114).",
            "Nếu có đau ngực, khó thở: đi cấp cứu ngay. Bác sĩ cần ECG 12 chuyển đạo và men tim để xác nhận."))

    # 8) Suy tim sung huyết (gợi ý): nhịp nhanh + HRV rất thấp + điện thế QRS thấp
    is_chf = bool(hr > 90 and hrv["sdnn_ms"] < 20 and r_med < 0.6 and n >= 10)
    checks.append(_check("CHF", "(1) VÀ (2) VÀ (3) VÀ (4)", [
        Criterion("Nhịp tim trung bình", _f(hr, ".0f", " bpm"), "> 90 bpm", bool(hr > 90)),
        Criterion("SDNN (biến thiên nhịp tim)", _f(hrv["sdnn_ms"], ".1f", " ms"), "< 20 ms", bool(hrv["sdnn_ms"] < 20)),
        Criterion("Biên độ R trung vị", _f(r_med, ".2f", " mV"), "< 0.6 mV (điện thế thấp)", bool(r_med < 0.6)),
        Criterion("Đủ số nhịp", f"{n} nhịp", "≥ 10", n >= 10, excl=True),
    ], is_chf))
    if is_chf:
        findings.append(Finding(
            "CHF", "Gợi ý nguy cơ suy tim sung huyết (CHF)", "warning", "thấp",
            f"Nhịp nhanh {hr:.0f} bpm, biến thiên nhịp tim rất thấp (SDNN = {hrv['sdnn_ms']:.1f} ms), "
            f"điện thế QRS thấp ({r_med:.2f} mV).",
            "ECG đơn thuần không đủ để kết luận CHF: cần siêu âm tim, NT-proBNP."))

    # 9) Tần số tim
    sinus = p_ratio >= 0.6
    is_brady = bool(hr < 60 and not is_chb)
    is_tachy = bool(hr > 100)
    checks.append(_check("BRADY", "(1) VÀ (2)", [
        Criterion("Nhịp tim trung bình", _f(hr, ".0f", " bpm"), "< 60 bpm", bool(hr < 60)),
        Criterion("Không có block nhĩ-thất hoàn toàn", "có CHB" if is_chb else "không", "không có CHB", not is_chb, excl=True),
    ], is_brady))
    checks.append(_check("TACHY", "(1)", [
        Criterion("Nhịp tim trung bình", _f(hr, ".0f", " bpm"), "> 100 bpm", is_tachy),
    ], is_tachy))
    if is_brady:
        findings.append(Finding(
            "BRADY", f"Nhịp chậm{' xoang' if sinus else ''} (Bradycardia)", "warning", "cao",
            f"Nhịp tim trung bình {hr:.0f} bpm (< 60 bpm).",
            "Có thể bình thường ở vận động viên/khi ngủ; nên khám nếu chóng mặt, ngất."))
    elif is_tachy:
        findings.append(Finding(
            "TACHY", f"Nhịp nhanh{' xoang' if sinus else ''} (Tachycardia)", "warning", "cao",
            f"Nhịp tim trung bình {hr:.0f} bpm (> 100 bpm).",
            "Tìm nguyên nhân: sốt, thiếu máu, cường giáp, mất nước, lo âu..."))

    is_nsr = not findings
    checks.append(_check("NSR", "Không luật cảnh báo nào ở trên được kích hoạt", [
        Criterion("Nhịp tim trung bình", _f(hr, ".0f", " bpm"), "60 – 100 bpm", bool(60 <= hr <= 100)),
        Criterion("RR đều", _f(100 * cv, ".1f", " %"), "CV ≤ 10 %", bool(cv <= 0.10)),
        Criterion("Có sóng P trước QRS", f"{100 * p_ratio:.0f} %", "≥ 60 %", bool(p_ratio >= 0.6)),
        Criterion("QRS hẹp", _f(1000 * qrs_med, ".0f", " ms"), "< 120 ms", narrow),
        Criterion("ST đẳng điện", _f(st_med, "+.2f", " mV"), "−0.08 … +0.10 mV", not st_dev),
        Criterion("Không có ngoại tâm thu / ngưng xoang", f"{n_pvc} PVC, {len(pauses)} ngưng", "0", n_pvc == 0 and not has_pause),
    ], is_nsr))
    if is_nsr:
        findings.append(Finding(
            "NSR", "Chưa thấy dấu hiệu bất thường (nhịp xoang bình thường)", "normal", "cao",
            f"Nhịp tim {hr:.0f} bpm, đều (CV RR = {100 * cv:.1f}%), sóng P trước {100 * p_ratio:.0f}% QRS, "
            f"QRS {1000 * qrs_med:.0f} ms, ST {st_med:+.2f} mV.",
            "Không có cảnh báo trên đoạn tín hiệu này."))
    return findings, hrv, feats, checks
