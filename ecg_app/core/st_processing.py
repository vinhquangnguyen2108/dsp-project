"""Kênh đo đoạn ST và phân tích nhiều chuyển đạo (trang 7 · ST & động mạch vành).

Khác bộ xử lý của phần phân loại nhịp (preprocess.py, rpeak.py) ở ba điểm, đã kiểm chứng trên European ST-T:
1. DWT tạo thêm kênh `filtered_st`: chỉ lấy ngưỡng các dải >= 15 Hz, giữ nguyên dải thấp chứa đoạn ST
   (sai số ST do lọc 0.004 mV thay vì 0.016 mV khi lấy ngưỡng mọi dải).
2. Dò R hai bước + loại sóng T kiểu Pan-Tompkins: ST chênh lên làm sóng T cao vọt, dễ bị bắt nhầm thành R.
3. Đo ST theo quy ước lâm sàng: đẳng điện = đoạn PR phẳng nhất, J = cuối QRS theo đường bao Hilbert,
   ST tại J+60 ms (J+40 ms khi nhịp > 100 lần/phút).
Nhiều chuyển đạo dùng chung một mốc đỉnh R (dò trên tổng đường bao của mọi chuyển đạo).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pywt
from scipy import signal as sps
from scipy.ndimage import maximum_filter1d

WAVELET = "db4"
ST_SAFE_HZ = 15.0  # chỉ khử nhiễu (ngưỡng) các dải >= 15 Hz cho kênh đo ST
T_REJECT_RR = 0.5  # loại sóng T trong cửa sổ max(360 ms, 0.5·RR trung vị) ...
T_REJECT_SLOPE = 0.6  # ... nếu độ dốc < 60 % độ dốc trung vị
R_FINE_S = 0.04  # bán kính tinh chỉnh đỉnh R quanh cực đại dải QRS


def dwt_denoise(x: np.ndarray, fs: float, wavelet: str = WAVELET) -> dict:
    x = np.asarray(x, float)
    w = pywt.Wavelet(wavelet)
    max_lvl = pywt.dwt_max_level(len(x), w.dec_len)
    level = int(np.clip(np.ceil(np.log2(fs)), 1, max(max_lvl, 1)))
    coeffs = pywt.wavedec(x, w, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(len(x)))

    new = [np.zeros_like(coeffs[0])]  # bỏ xấp xỉ -> loại BLW
    for d in coeffs[1:]:
        new.append(pywt.threshold(d, thr, mode="garrote"))
    filtered = pywt.waverec(new, w)[: len(x)]

    # Kênh "chẩn đoán ST": chỉ ngưỡng các mức chi tiết cao tần (>= ST_SAFE_HZ), giữ nguyên dải thấp
    # chứa đoạn ST / sóng T. Kiểm chứng: garrote trên mọi mức làm hụt 3-10 % biên độ ST.
    st_keep = [np.zeros_like(coeffs[0])]
    for i, d in enumerate(coeffs[1:]):
        j = level - i
        st_keep.append(new[i + 1] if fs / 2 ** (j + 1) >= ST_SAFE_HZ else d)
    filtered_st = pywt.waverec(st_keep, w)[: len(x)]

    bands = []
    for i, d in enumerate(coeffs[1:]):
        j = level - i  # mức chi tiết
        bands.append({
            "level": f"D{j}", "f_low": fs / 2 ** (j + 1), "f_high": fs / 2 ** j,
            "energy": float(np.sum(d ** 2)), "kept": float(np.sum(new[i + 1] ** 2)),
        })
    bands.append({"level": f"A{level}", "f_low": 0.0, "f_high": fs / 2 ** (level + 1),
                  "energy": float(np.sum(coeffs[0] ** 2)), "kept": 0.0})

    # Tái tạo riêng dải QRS (khoảng 5-45 Hz) để phát hiện đỉnh R
    qrs = [np.zeros_like(c) for c in new]
    for i in range(1, len(new)):
        j = level - (i - 1)
        lo, hi = fs / 2 ** (j + 1), fs / 2 ** j
        if hi > 5 and lo < 40:
            qrs[i] = new[i]
    qrs_band = pywt.waverec(qrs, w)[: len(x)]

    return {"filtered": filtered, "filtered_st": filtered_st, "qrs_band": qrs_band, "coeffs": coeffs, "level": level,
            "threshold": thr, "sigma": sigma, "bands": pd.DataFrame(bands)}


def hilbert_features(x: np.ndarray, fs: float) -> dict:
    z = sps.hilbert(x)
    env = np.abs(z)
    phase = np.unwrap(np.angle(z))
    inst_f = np.r_[np.diff(phase) * fs / (2 * np.pi), np.nan]
    return {"analytic": z, "envelope": env, "phase": phase, "inst_freq": inst_f}


def qrs_envelope(qrs_band: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Đường bao Hilbert (làm trơn 80 ms) của đạo hàm dải QRS, và |đạo hàm| (độ dốc)."""
    d = np.gradient(qrs_band) * fs
    env = np.abs(sps.hilbert(d))
    win = max(int(0.08 * fs), 1)
    return np.convolve(env, np.ones(win) / win, mode="same"), np.abs(d)


def pick_r_peaks(env_s: np.ndarray, slope: np.ndarray, qrs_ref: np.ndarray, filtered_ref: np.ndarray,
                 fs: float) -> np.ndarray:
    """Chọn đỉnh R từ đường bao: ngưỡng thích nghi, tinh chỉnh vị trí, loại sóng T.

    - Tinh chỉnh 2 bước: cực đại |dải QRS| trong ±80 ms, rồi cực đại |tín hiệu| trong cửa sổ
      lùi 80 ms nhưng chỉ tiến 40 ms: sóng T cao khi ST chênh lên không còn "hút" vị trí đỉnh.
    - Loại sóng T kiểu Pan-Tompkins: ứng viên cách R trước < max(360 ms, 0.5·RR trung vị)
      và độ dốc < 60 % độ dốc trung vị 8 nhịp gần nhất -> coi là sóng T.
      (Kiểm chứng trên European ST-T, bản ghi e0129: Se 19-70 % -> 91-100 %.)
    """
    local_max = maximum_filter1d(env_s, size=int(2.5 * fs))
    thr = np.maximum(0.30 * local_max, 0.15 * np.percentile(env_s, 99))
    cand, _ = sps.find_peaks(env_s, height=thr, distance=int(0.25 * fs))
    half, fine = int(0.08 * fs), max(int(R_FINE_S * fs), 1)
    peaks: list[int] = []
    sl: list[float] = []
    for c in cand:
        lo, hi = max(0, c - half), min(len(filtered_ref), c + half)
        if hi <= lo:
            continue
        k0 = lo + int(np.argmax(np.abs(qrs_ref[lo:hi])))
        a, b = max(0, k0 - half), min(len(filtered_ref), k0 + fine)  # lùi 80 ms, tiến 40 ms: T luôn ở sau
        k = a + int(np.argmax(np.abs(filtered_ref[a:b])))
        s = float(slope[lo:hi].max())
        if peaks:
            rr_med = np.median(np.diff(peaks[-9:])) if len(peaks) > 2 else 0.8 * fs
            if (k - peaks[-1]) < max(0.36 * fs, T_REJECT_RR * rr_med) and s < T_REJECT_SLOPE * np.median(sl[-8:]):
                continue  # sóng T
            if k - peaks[-1] < 0.2 * fs:  # gộp đỉnh quá gần nhau: giữ đỉnh dốc hơn
                if s > sl[-1]:
                    peaks[-1], sl[-1] = k, s
                continue
        peaks.append(k)
        sl.append(s)
    return np.array(peaks, dtype=int)


def detect_r_peaks(filtered: np.ndarray, qrs_band: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Đường bao Hilbert của đạo hàm dải QRS + ngưỡng thích nghi + loại sóng T."""
    env_s, slope = qrs_envelope(qrs_band, fs)
    return pick_r_peaks(env_s, slope, qrs_band, filtered, fs), env_s


def detect_p_waves(filtered: np.ndarray, r_peaks: np.ndarray, fs: float) -> np.ndarray:
    """Tìm sóng P ngoài vùng QRS và T."""
    if len(r_peaks) == 0:
        return np.array([], int)
    b, a = sps.butter(3, 15, btype="low", fs=fs)  # chỉ lọc thông thấp: tránh dao động do QRS
    lp = sps.filtfilt(b, a, filtered)
    mask = np.ones(len(lp), bool)
    for i, r in enumerate(r_peaks):
        rr_next = (r_peaks[i + 1] - r) / fs if i < len(r_peaks) - 1 else 1.0
        t_end = min(0.45, max(0.22, rr_next - 0.26))  # vùng sóng T co theo RR
        mask[max(0, r - int(0.09 * fs)): r + int(t_end * fs)] = False
    r_amp = np.median(np.abs(filtered[r_peaks]))
    prom = max(0.045, 0.055 * r_amp)
    pk, _ = sps.find_peaks(lp, prominence=prom, wlen=int(0.24 * fs))
    return pk[mask[pk]]


def isoelectric_level(x: np.ndarray, r: int, fs: float) -> float:
    """Mức đẳng điện: 20 ms phẳng nhất của đoạn PR (R-120 … R-40 ms)."""
    lo, hi = r - int(0.12 * fs), r - int(0.04 * fs)
    wl = max(int(0.02 * fs), 2)
    if lo < 0 or hi - lo <= wl:
        return float(np.mean(x[max(0, r - int(0.10 * fs)):max(1, r - int(0.07 * fs))]))
    dy = np.abs(np.diff(x[lo:hi + 1]))
    sm = np.convolve(dy, np.ones(wl) / wl, mode="valid")
    p0 = lo + int(np.argmin(sm))
    return float(np.mean(x[p0:p0 + wl]))


def st_measure(x: np.ndarray, r: int, j: int, fs: float, rr: float) -> dict:
    """Đo ST theo quy ước lâm sàng trên tín hiệu x (kênh filtered_st).

    - Đẳng điện: đoạn PR phẳng nhất.  - J: kết thúc QRS (đường bao Hilbert < 25 % đỉnh).
    - ST đo tại J+60 ms (J+40 ms khi RR < 0.6 s, tức HR > 100: tránh chạm sóng T).
    - Độ dốc ST: (ST(J+80) - J) / 80 ms -> phân loại dốc lên / ngang / dốc xuống.
    """
    n = len(x)
    off = 0.04 if (np.isfinite(rr) and rr < 0.6) else 0.06
    s = j + int(off * fs)
    e80 = j + int(0.08 * fs)
    if j <= 0 or e80 + 2 >= n:
        return {"st_dev_mv": np.nan, "st_j_mv": np.nan, "st_slope_mv_s": np.nan, "j_offset_s": np.nan,
                "st_point_s": np.nan, "iso_mv": np.nan}
    iso = isoelectric_level(x, r, fs)
    lv = lambda k: float(np.mean(x[max(0, k - 2):k + 3]))  # noqa: E731
    st_j, st_s, st_80 = lv(j) - iso, lv(s) - iso, lv(e80) - iso
    return {"st_dev_mv": st_s, "st_j_mv": st_j, "st_slope_mv_s": (st_80 - st_j) / 0.08,
            "j_offset_s": (j - r) / fs, "st_point_s": (s - r) / fs, "iso_mv": iso}


def beat_features(filtered: np.ndarray, qrs_band: np.ndarray, r_peaks: np.ndarray,
                  p_waves: np.ndarray, fs: float, filtered_st: np.ndarray | None = None) -> pd.DataFrame:
    n = len(filtered)
    xst = filtered if filtered_st is None else filtered_st
    env_q = np.abs(sps.hilbert(qrs_band))
    inst = hilbert_features(filtered, fs)
    rows = []
    for i, r in enumerate(r_peaks):
        rr_prev = (r - r_peaks[i - 1]) / fs if i > 0 else np.nan
        rr_next = (r_peaks[i + 1] - r) / fs if i < len(r_peaks) - 1 else np.nan
        b_lo, b_hi = r - int(0.10 * fs), r - int(0.07 * fs)
        base = float(np.mean(filtered[max(0, b_lo):max(1, b_hi)])) if b_lo > 0 else 0.0

        w0, w1 = max(0, r - int(0.15 * fs)), min(n, r + int(0.15 * fs))
        e = env_q[w0:w1]
        qrs_w, j_idx = np.nan, r + int(0.04 * fs)
        if len(e) > 3:
            m = int(np.argmax(e))
            above = e > 0.25 * e[m]
            lft = m
            while lft > 0 and above[lft - 1]:
                lft -= 1
            rgt = m
            while rgt < len(e) - 1 and above[rgt + 1]:
                rgt += 1
            qrs_w = (rgt - lft) / fs
            j_idx = int(np.clip(w0 + rgt, r + int(0.02 * fs), r + int(0.16 * fs)))

        stm = st_measure(xst, r, j_idx, fs, rr_prev)
        t_lo, t_hi = r + int(0.15 * fs), min(n, r + int(0.42 * fs))
        if t_hi > t_lo:
            seg = filtered[t_lo:t_hi] - base
            t_amp = float(seg[np.argmax(np.abs(seg))])
        else:
            t_amp = np.nan

        has_p, pr = False, np.nan
        if len(p_waves):
            c = p_waves[(p_waves >= r - int(0.30 * fs)) & (p_waves <= r - int(0.11 * fs))]
            if len(c):
                has_p, pr = True, (r - c[-1]) / fs

        q0, q1 = max(0, r - int(0.05 * fs)), min(n, r + int(0.05 * fs))
        rows.append({
            "beat": i + 1, "sample": int(r), "time_s": r / fs,
            "rr_prev_s": rr_prev, "rr_next_s": rr_next,
            "r_amp_mv": float(filtered[r] - base), "qrs_width_s": qrs_w,
            **stm, "t_amp_mv": t_amp, "has_p": has_p, "pr_s": pr,
            "hilbert_env_peak": float(np.max(inst["envelope"][q0:q1])) if q1 > q0 else np.nan,
            "inst_freq_qrs_hz": float(np.nanmean(inst["inst_freq"][q0:q1])) if q1 > q0 else np.nan,
            "beat_energy": float(np.sum(filtered[q0:q1] ** 2)),
        })
    return pd.DataFrame(rows)


def median_beat(x: np.ndarray, r_peaks: np.ndarray, fs: float, pre: float = 0.30, post: float = 0.55) -> np.ndarray:
    a, b = int(pre * fs), int(post * fs)
    B = [x[r - a: r + b] for r in r_peaks if r - a >= 0 and r + b <= len(x)]
    return np.median(np.vstack(B), axis=0) if B else np.full(a + b, np.nan)


def analyze_multilead(sig: np.ndarray, fs: float, leads: list[str]) -> dict:
    """Phân tích nhiều chuyển đạo dùng CHUNG vị trí R.

    Đỉnh R được dò trên tổng đường bao Hilbert (chuẩn hoá theo phân vị 99) của mọi chuyển đạo:
    một chuyển đạo có QRS nhỏ hoặc sóng T cao (như MLIII của e0129) không làm hỏng mốc thời gian.
    ST, J, T của từng chuyển đạo được đo trên kênh filtered_st của chính chuyển đạo đó.
    """
    sig = np.asarray(sig, float)
    per = []
    env_sum, slope_sum, qrs_sum, filt_sum = 0.0, 0.0, 0.0, 0.0
    for i in range(sig.shape[1]):
        x = sig[:, i] - np.median(sig[:, i])
        d = dwt_denoise(x, fs)
        env_s, slope = qrs_envelope(d["qrs_band"], fs)
        k = max(np.percentile(env_s, 99), 1e-9)
        env_sum = env_sum + env_s / k
        slope_sum = slope_sum + slope / k
        # cực tính khác nhau giữa các chuyển đạo -> cộng trị tuyệt đối để tinh chỉnh vị trí
        qrs_sum = qrs_sum + np.abs(d["qrs_band"]) / k
        filt_sum = filt_sum + np.abs(d["filtered"]) / max(np.percentile(np.abs(d["filtered"]), 99), 1e-9)
        per.append((x, d))
    r = pick_r_peaks(env_sum, slope_sum, qrs_sum, filt_sum, fs)
    out = {}
    for lead, (x, d) in zip(leads, per):
        feats = beat_features(d["filtered"], d["qrs_band"], r, np.array([], int), fs, d["filtered_st"])
        out[lead] = {"raw": x, "filtered": d["filtered"], "filtered_st": d["filtered_st"], "qrs_band": d["qrs_band"],
                     "features": feats,
                     "median_beat": median_beat(d["filtered_st"], r, fs),
                     "median_qrs": median_beat(d["qrs_band"], r, fs)}
    return {"fs": fs, "leads": list(leads), "r_peaks": r, "detector_env": env_sum, "per_lead": out,
            "median_pre_s": 0.30}


def match_peaks(detected: np.ndarray, truth: np.ndarray, fs: float, tol: float = 0.075) -> dict:
    tol_n = int(tol * fs)
    used = np.zeros(len(detected), bool)
    tp = 0
    for t in truth:
        if len(detected) == 0:
            break
        d = np.abs(detected - t)
        d[used] = 10 ** 9
        j = int(np.argmin(d))
        if d[j] <= tol_n:
            used[j] = True
            tp += 1
    fn = len(truth) - tp
    fp = int((~used).sum())
    se = 100 * tp / (tp + fn) if tp + fn else np.nan
    pp = 100 * tp / (tp + fp) if tp + fp else np.nan
    fm = 2 * pp * se / (pp + se) if (pp + se) else np.nan
    mse = (len(truth) - tp) ** 2 / len(truth) if len(truth) else np.nan
    return {"actual": len(truth), "tp": tp, "fn": fn, "fp": fp, "se": se, "pp": pp, "fm": fm, "mse": mse}


def detect_single(x: np.ndarray, fs: float) -> np.ndarray:
    """Dò đỉnh R trên một chuyển đạo bằng bộ dò của kênh ST (dùng cho đánh giá)."""
    x = np.asarray(x, float)
    d = dwt_denoise(x - np.median(x), fs)
    return detect_r_peaks(d["filtered"], d["qrs_band"], fs)[0]
