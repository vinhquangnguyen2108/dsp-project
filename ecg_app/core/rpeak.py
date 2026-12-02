"""Dò đỉnh R bằng đường bao Hilbert + đánh giá theo công thức (5)-(8) của bài báo 17.

Biến đổi Hilbert (công thức 3): z(t) = x(t) + j·H{x}(t), H{x} = x * 1/(πt).
- |z|  : biên độ tức thời (đường bao)  -> dò đỉnh R
- arg z: pha tức thời, đạo hàm pha / 2π = tần số tức thời
- quỹ đạo (Re z, Im z): "vòng" Hilbert như hình 3 (bình thường) và hình 4 (bất thường)
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy.ndimage import maximum_filter1d

T_REJECT_RR = 0.5    # loại sóng T trong cửa sổ max(360 ms, 0.5·RR trung vị) ...
T_REJECT_SLOPE = 0.6  # ... nếu độ dốc < 60 % độ dốc trung vị
R_FINE_S = 0.04


def analytic(x: np.ndarray, fs: float) -> dict:
    z = sps.hilbert(x)
    phase = np.unwrap(np.angle(z))
    inst_f = np.r_[np.diff(phase) * fs / (2 * np.pi), np.nan]
    return {"z": z, "envelope": np.abs(z), "phase": phase, "inst_freq": inst_f}


def qrs_envelope(qrs_band: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Đường bao Hilbert (làm trơn 80 ms) của đạo hàm dải QRS, và |đạo hàm| (độ dốc)."""
    d = np.gradient(qrs_band) * fs
    env = np.abs(sps.hilbert(d))
    win = max(int(0.08 * fs), 1)
    return np.convolve(env, np.ones(win) / win, mode="same"), np.abs(d)


def detect(filtered: np.ndarray, qrs_band: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (vị trí đỉnh R, đường bao dùng để dò).

    1. Đường bao Hilbert của đạo hàm dải QRS.
    2. Ngưỡng thích nghi = max(30% cực đại cục bộ 2.5 s, 15% phân vị 99), khoảng cách tối thiểu 250 ms.
    3. Tinh chỉnh: cực đại |dải QRS| trong ±80 ms, rồi cực đại |tín hiệu đã lọc| (lùi 80 ms, tiến 40 ms).
    4. Loại sóng T (kiểu Pan-Tompkins): quá gần R trước và độ dốc < 60% trung vị.
    """
    env_s, slope = qrs_envelope(qrs_band, fs)
    local_max = maximum_filter1d(env_s, size=int(2.5 * fs))
    thr = np.maximum(0.30 * local_max, 0.15 * np.percentile(env_s, 99))
    cand, _ = sps.find_peaks(env_s, height=thr, distance=int(0.25 * fs))
    half, fine = int(0.08 * fs), max(int(R_FINE_S * fs), 1)
    n = len(filtered)
    peaks: list[int] = []
    sl: list[float] = []
    for c in cand:
        lo, hi = max(0, c - half), min(n, c + half)
        if hi <= lo:
            continue
        k0 = lo + int(np.argmax(np.abs(qrs_band[lo:hi])))
        a, b = max(0, k0 - half), min(n, k0 + fine)
        k = a + int(np.argmax(np.abs(filtered[a:b])))
        s = float(slope[lo:hi].max())
        if peaks:
            rr_med = np.median(np.diff(peaks[-9:])) if len(peaks) > 2 else 0.8 * fs
            if (k - peaks[-1]) < max(0.36 * fs, T_REJECT_RR * rr_med) and s < T_REJECT_SLOPE * np.median(sl[-8:]):
                continue
            if k - peaks[-1] < 0.2 * fs:
                if s > sl[-1]:
                    peaks[-1], sl[-1] = k, s
                continue
        peaks.append(k)
        sl.append(s)
    return np.array(peaks, dtype=int), env_s


def match(detected: np.ndarray, truth: np.ndarray, fs: float, tol: float = 0.075) -> dict:
    """So khớp đỉnh dò được với nhãn chuyên gia (±tol giây), tính công thức (5)-(8).

    SE = TP/(TP+FN), PP = TP/(TP+FP), F-m = 2·SE·PP/(SE+PP), MSE = (thực - TP)^2 / thực
    (MSE kiểm lại khớp bảng 1: (30064-30016)^2/30064 = 0.0766).
    """
    detected = np.sort(np.asarray(detected))
    tol_n = int(tol * fs)
    used = np.zeros(len(detected), bool)
    tp = 0
    for t in truth:
        i = np.searchsorted(detected, t)
        best, bd = -1, tol_n + 1
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(detected) and not used[j] and abs(detected[j] - t) < bd:
                best, bd = j, abs(detected[j] - t)
        if best >= 0 and bd <= tol_n:
            used[best] = True
            tp += 1
    fn, fp = len(truth) - tp, int((~used).sum())
    se = 100 * tp / (tp + fn) if tp + fn else np.nan
    pp = 100 * tp / (tp + fp) if tp + fp else np.nan
    fm = 2 * pp * se / (pp + se) if (pp + se) else np.nan
    mse = (len(truth) - tp) ** 2 / len(truth) if len(truth) else np.nan
    return {"Thực": len(truth), "TP": tp, "FN": fn, "FP": fp, "SE (%)": se, "PP (%)": pp, "F-m (%)": fm,
            "MSE": mse}


def loop_metrics(z_beat: np.ndarray) -> dict:
    """Chỉ số của "vòng" Hilbert một nhịp (hình 3/4 bài báo).

    Vòng bình thường bao quanh gốc tọa độ: tâm vòng gần gốc so với bán kính.
    - lệch tâm = |trung bình z| / trung bình |z|  (0 = vòng bao đúng gốc)
    - diện tích vòng (công thức shoelace) chuẩn hóa theo bán kính^2.
    """
    r = np.abs(z_beat)
    rm = max(float(np.mean(r)), 1e-12)
    x, y = z_beat.real, z_beat.imag
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return {"lech_tam": float(abs(np.mean(z_beat)) / rm), "dien_tich": area / rm ** 2}
