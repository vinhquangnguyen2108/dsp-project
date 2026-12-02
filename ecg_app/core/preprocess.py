"""Tiền xử lý bằng DWT (bài báo 17, mục II.B).

Hai việc trên cây lọc db4:
1. Loại trôi đường nền (BLW): bỏ hệ số xấp xỉ A_L ở mức cao nhất (dải < fs/2^(L+1), cỡ < 0.35 Hz).
2. Khử nhiễu: ngưỡng phổ quát (Donoho) thr = sigma·sqrt(2 ln N), sigma = median(|D1|)/0.6745,
   áp dụng ngưỡng garrote lên các hệ số chi tiết D1..DL.

Ngoài tín hiệu đã lọc, hàm còn tái tạo riêng "dải QRS" (các mức chi tiết nằm trong ~5-40 Hz)
để dò đỉnh R ở bước sau.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pywt

WAVELET = "db4"


def dwt_denoise(x: np.ndarray, fs: float, wavelet: str = WAVELET, level: int | None = None) -> dict:
    x = np.asarray(x, float)
    w = pywt.Wavelet(wavelet)
    max_lvl = pywt.dwt_max_level(len(x), w.dec_len)
    if level is None:
        level = int(np.ceil(np.log2(fs)))          # 360 Hz -> 9 mức, A9 < 0.35 Hz
    level = int(np.clip(level, 1, max(max_lvl, 1)))
    coeffs = pywt.wavedec(x, w, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(len(x)))

    new = [np.zeros_like(coeffs[0])]  # bỏ A_L -> loại BLW
    new += [pywt.threshold(d, thr, mode="garrote") for d in coeffs[1:]]
    filtered = pywt.waverec(new, w)[: len(x)]

    bands, qrs = [], [np.zeros_like(c) for c in new]
    for i, d in enumerate(coeffs[1:], start=1):
        j = level - (i - 1)                         # coeffs[1] là D_L, coeffs[-1] là D1
        lo, hi = fs / 2 ** (j + 1), fs / 2 ** j
        bands.append({"Mức": f"D{j}", "f thấp (Hz)": lo, "f cao (Hz)": hi,
                      "Năng lượng": float(np.sum(d ** 2)), "Giữ lại": float(np.sum(new[i] ** 2))})
        if hi > 5 and lo < 40:
            qrs[i] = new[i]
    bands.append({"Mức": f"A{level}", "f thấp (Hz)": 0.0, "f cao (Hz)": fs / 2 ** (level + 1),
                  "Năng lượng": float(np.sum(coeffs[0] ** 2)), "Giữ lại": 0.0})
    qrs_band = pywt.waverec(qrs, w)[: len(x)]
    return {"filtered": filtered, "qrs_band": qrs_band, "coeffs": coeffs, "level": level,
            "threshold": thr, "sigma": sigma, "bands": pd.DataFrame(bands)}


def add_noise(x: np.ndarray, snr_db: float, seed: int = 0, fs: float = 360.0,
              blw: bool = False, powerline: bool = False) -> np.ndarray:
    """Cộng nhiễu trắng Gauss để đạt SNR mong muốn (so với tín hiệu đã bỏ trung bình).

    Tùy chọn thêm trôi đường nền 0.3 Hz và nhiễu điện lưới 50 Hz (mỗi loại = 50% công suất tín hiệu ở 0 dB).
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    p_sig = np.mean((x - x.mean()) ** 2)
    p_noise = p_sig / 10 ** (snr_db / 10)
    y = x + rng.normal(0, np.sqrt(p_noise), len(x))
    t = np.arange(len(x)) / fs
    if blw:
        y = y + np.sqrt(p_sig) * 0.5 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6.28))
    if powerline:
        y = y + np.sqrt(p_sig) * 0.15 * np.sin(2 * np.pi * 50 * t)
    return y


def snr_db(clean: np.ndarray, test: np.ndarray) -> float:
    clean = np.asarray(clean) - np.mean(clean)
    noise = np.asarray(test) - np.mean(test) - clean
    return float(10 * np.log10(np.sum(clean ** 2) / max(np.sum(noise ** 2), 1e-12)))
