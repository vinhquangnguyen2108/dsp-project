"""Trích 6 nhóm đặc trưng cho từng nhịp tim.

Mọi đặc trưng tính trên tín hiệu đã lọc DWT, tại vị trí đỉnh R chuyên gia gán nhãn (để so sánh đặc trưng
không bị lẫn sai số của bộ dò R; bộ dò được đánh giá riêng ở trang "Dò đỉnh R").

Nhóm  Tên                     Kỹ thuật DSP
A     RR / nhịp               Khoảng thời gian giữa các đỉnh R
B     Hình thái               Biên độ, độ rộng, diện tích trong miền thời gian
C     Wavelet (DWT)           Năng lượng tương đối các dải db4 mức 4, entropy wavelet  (bài báo 17)
D     Hilbert                 Đường bao, tần số tức thời, hình học vòng (Re z, Im z)  (bài báo 17)
E     PCA dạng sóng           Chiếu cửa sổ nhịp lên các thành phần chính (công thức 4, bài báo 17)
F     Phổ FFT & HRV cục bộ    Phổ công suất của nhịp, độ biến thiên RR 10 nhịp gần nhất

Nhóm E được học (fit PCA) trên tập huấn luyện trong pipeline, nên ở đây chỉ lưu dạng sóng thô (w0..w125).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pywt

from . import io_mitbih as M
from . import preprocess as PP
from . import rpeak as RP

PRE_S, POST_S = 0.25, 0.45        # cửa sổ nhịp: R-250 ms ... R+450 ms
WAVE_STEP = 2                     # lưu dạng sóng ở 180 Hz cho nhóm E

GROUPS: dict[str, dict] = {
    "A": {"name": "RR / nhịp", "dsp": "Khoảng RR (miền thời gian)",
          "cols": ["rr_pre", "rr_post", "rr_ratio", "rr_local", "rr_pre_local", "rr_pre_avg"]},
    "B": {"name": "Hình thái", "dsp": "Biên độ / độ rộng / diện tích",
          "cols": ["r_amp", "q_amp", "s_amp", "qrs_width", "qrs_area", "qrs_slope", "p_amp", "st_level", "t_amp"]},
    "C": {"name": "Wavelet (DWT)", "dsp": "db4 mức 4: năng lượng dải, entropy",
          "cols": ["dwt_e_a4", "dwt_e_d4", "dwt_e_d3", "dwt_e_d2", "dwt_e_d1", "dwt_logE", "dwt_entropy",
                   "dwt_std_a4", "dwt_std_d4", "dwt_std_d3"]},
    "D": {"name": "Hilbert", "dsp": "Đường bao, tần số tức thời, vòng (Re z, Im z)",
          "cols": ["hil_env_peak", "hil_env_width", "hil_env_area", "hil_if_mean", "hil_if_std",
                   "hil_loop_offset", "hil_loop_area", "hil_env_t_ratio"]},
    "E": {"name": "PCA dạng sóng", "dsp": "Trị riêng / vector riêng ma trận hiệp phương sai",
          "cols": None},  # điền bên dưới: w0..w(n-1)
    "F": {"name": "Phổ FFT & HRV", "dsp": "FFT cửa sổ Hann + RMSSD/SDNN cục bộ",
          "cols": ["fft_p0_5", "fft_p5_15", "fft_p15_40", "fft_p40", "fft_centroid", "fft_edge90",
                   "hrv_sdnn10", "hrv_rmssd10"]},
}
FEATURE_LABELS = {
    "rr_pre": "RR trước (s)", "rr_post": "RR sau (s)", "rr_ratio": "RR trước / RR sau",
    "rr_local": "RR trung bình 10 nhịp (s)", "rr_pre_local": "RR trước / RR cục bộ",
    "rr_pre_avg": "RR trước / RR trung bình bản ghi",
    "r_amp": "Biên độ R (mV)", "q_amp": "Biên độ Q (mV)", "s_amp": "Biên độ S (mV)",
    "qrs_width": "Độ rộng QRS (s)", "qrs_area": "Diện tích QRS (mV·s)", "qrs_slope": "Độ dốc cực đại QRS (mV/s)",
    "p_amp": "Biên độ P (mV)", "st_level": "Mức ST (mV)", "t_amp": "Biên độ T (mV)",
    "dwt_e_a4": "Năng lượng A4 0-11 Hz (%)", "dwt_e_d4": "Năng lượng D4 11-22 Hz (%)",
    "dwt_e_d3": "Năng lượng D3 22-45 Hz (%)", "dwt_e_d2": "Năng lượng D2 45-90 Hz (%)",
    "dwt_e_d1": "Năng lượng D1 90-180 Hz (%)", "dwt_logE": "log năng lượng nhịp", "dwt_entropy": "Entropy wavelet",
    "dwt_std_a4": "Độ lệch chuẩn A4", "dwt_std_d4": "Độ lệch chuẩn D4", "dwt_std_d3": "Độ lệch chuẩn D3",
    "hil_env_peak": "Đỉnh đường bao (mV)", "hil_env_width": "Độ rộng đường bao > 50% (s)",
    "hil_env_area": "Diện tích đường bao (mV·s)", "hil_if_mean": "Tần số tức thời TB ở QRS (Hz)",
    "hil_if_std": "Độ lệch tần số tức thời (Hz)", "hil_loop_offset": "Độ lệch tâm vòng Hilbert",
    "hil_loop_area": "Diện tích vòng Hilbert", "hil_env_t_ratio": "Đường bao vùng T / đỉnh",
    "fft_p0_5": "Công suất 0-5 Hz (%)", "fft_p5_15": "Công suất 5-15 Hz (%)", "fft_p15_40": "Công suất 15-40 Hz (%)",
    "fft_p40": "Công suất > 40 Hz (%)", "fft_centroid": "Trọng tâm phổ (Hz)", "fft_edge90": "Tần số biên 90% (Hz)",
    "hrv_sdnn10": "SDNN 10 nhịp (s)", "hrv_rmssd10": "RMSSD 10 nhịp (s)",
}


def window_len(fs: float) -> tuple[int, int]:
    return int(PRE_S * fs), int(POST_S * fs)


def n_wave(fs: float = M.FS) -> int:
    a, b = window_len(fs)
    return len(range(0, a + b, WAVE_STEP))


GROUPS["E"]["cols"] = [f"w{i}" for i in range(n_wave())]
ALL_SCALAR = [c for g in "ABCDF" for c in GROUPS[g]["cols"]]


def group_of(col: str) -> str:
    for g, v in GROUPS.items():
        if col in v["cols"]:
            return g
    return "?"


def _ms(fs, ms):
    return int(round(ms * fs / 1000))


def _first_last(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    any_ = mask.any(axis=1)
    first = np.where(any_, mask.argmax(axis=1), 0)
    last = np.where(any_, mask.shape[1] - 1 - mask[:, ::-1].argmax(axis=1), 0)
    return first, last


def extract(filtered: np.ndarray, r_all: np.ndarray, fs: float, keep: np.ndarray | None = None,
            z: np.ndarray | None = None) -> pd.DataFrame:
    """Trích đặc trưng cho các nhịp r_all[keep].

    r_all: mọi vị trí nhịp của bản ghi (dùng để tính RR); keep: chỉ số các nhịp cần trích.
    Trả về DataFrame có cột 'idx' (chỉ số trong r_all), các đặc trưng A-D, F và dạng sóng w*.
    """
    x = np.asarray(filtered, float)
    n = len(x)
    r_all = np.asarray(r_all, int)
    pre, post = window_len(fs)
    if keep is None:
        keep = np.arange(len(r_all))
    keep = np.asarray(keep, int)
    keep = keep[(keep >= 1) & (keep <= len(r_all) - 2)]
    keep = keep[(r_all[keep] - pre >= 0) & (r_all[keep] + post <= n)]
    R = r_all[keep]
    off = np.arange(-pre, post)
    Wn = x[R[:, None] + off[None, :]]                     # ma trận nhịp (m × L)
    c0 = pre                                               # vị trí R trong cửa sổ
    sl = lambda a, b: slice(c0 + _ms(fs, a), c0 + _ms(fs, b))  # noqa: E731
    iso = Wn[:, sl(-100, -70)].mean(axis=1)
    W = Wn - iso[:, None]
    out: dict[str, np.ndarray] = {"idx": keep, "sample": R}

    # ---------------- A. RR
    rr = np.diff(r_all) / fs                               # rr[i] = R[i+1]-R[i]
    rr_pre, rr_post = rr[keep - 1], rr[keep]
    cs = np.r_[0, np.cumsum(rr)]
    lo = np.maximum(keep - 10, 0)
    rr_local = (cs[keep] - cs[lo]) / np.maximum(keep - lo, 1)
    out.update(rr_pre=rr_pre, rr_post=rr_post, rr_ratio=rr_pre / np.maximum(rr_post, 1e-3), rr_local=rr_local,
               rr_pre_local=rr_pre / np.maximum(rr_local, 1e-3), rr_pre_avg=rr_pre / max(np.mean(rr), 1e-3))

    # ---------------- B. Hình thái
    d = np.gradient(W, axis=1) * fs
    q_reg, ad = sl(-100, 100), np.abs(d[:, sl(-100, 100)])
    first, last = _first_last(ad > 0.15 * ad.max(axis=1, keepdims=True))
    t_seg = W[:, sl(150, 400)]
    out.update(
        r_amp=W[:, c0], q_amp=W[:, sl(-60, 0)].min(axis=1), s_amp=W[:, sl(0, 80)].min(axis=1),
        qrs_width=(last - first) / fs, qrs_area=np.abs(W[:, sl(-50, 50)]).sum(axis=1) / fs,
        qrs_slope=ad.max(axis=1), p_amp=W[:, sl(-250, -100)].max(axis=1),
        st_level=W[:, sl(80, 120)].mean(axis=1),
        t_amp=t_seg[np.arange(len(W)), np.abs(t_seg).argmax(axis=1)],
    )
    del q_reg

    # ---------------- C. Wavelet (DWT trên cửa sổ nhịp)
    co = pywt.wavedec(W, "db4", level=4, axis=1)           # [A4, D4, D3, D2, D1]
    en = np.stack([np.sum(c ** 2, axis=1) for c in co], axis=1)
    et = np.maximum(en.sum(axis=1), 1e-12)
    pr = en / et[:, None]
    out.update(
        dwt_e_a4=100 * pr[:, 0], dwt_e_d4=100 * pr[:, 1], dwt_e_d3=100 * pr[:, 2], dwt_e_d2=100 * pr[:, 3],
        dwt_e_d1=100 * pr[:, 4], dwt_logE=np.log10(et),
        dwt_entropy=-np.sum(pr * np.log2(np.maximum(pr, 1e-12)), axis=1),
        dwt_std_a4=co[0].std(axis=1), dwt_std_d4=co[1].std(axis=1), dwt_std_d3=co[2].std(axis=1),
    )

    # ---------------- D. Hilbert (tín hiệu giải tích của toàn bản ghi, cắt theo nhịp)
    if z is None:
        z = RP.analytic(x, fs)["z"]
    Z = z[R[:, None] + off[None, :]]
    env = np.abs(Z)
    ph = np.unwrap(np.angle(Z), axis=1)
    inst_f = np.clip(np.diff(ph, axis=1) * fs / (2 * np.pi), 0, fs / 2)
    e_q = env[:, sl(-50, 50)]
    e_pk = np.maximum(e_q.max(axis=1), 1e-9)
    e_w = env[:, sl(-150, 150)]
    f1, l1 = _first_last(e_w > 0.5 * e_pk[:, None])
    zl = Z[:, sl(-150, 150)]   # vòng của một nhịp; độ lệch tâm đo so với gốc tọa độ (hình 3/4)
    rm = np.maximum(np.abs(zl).mean(axis=1), 1e-12)
    xr, yi = zl.real, zl.imag
    area = 0.5 * np.abs(np.sum(xr * np.roll(yi, -1, axis=1) - yi * np.roll(xr, -1, axis=1), axis=1))
    if_q = inst_f[:, sl(-50, 50)]
    out.update(
        hil_env_peak=e_pk, hil_env_width=(l1 - f1) / fs, hil_env_area=env[:, sl(-100, 100)].sum(axis=1) / fs,
        hil_if_mean=if_q.mean(axis=1), hil_if_std=if_q.std(axis=1),
        hil_loop_offset=np.abs(zl.mean(axis=1)) / rm, hil_loop_area=area / rm ** 2,
        hil_env_t_ratio=env[:, sl(150, 400)].mean(axis=1) / e_pk,
    )

    # ---------------- F. Phổ FFT của nhịp + HRV cục bộ
    L = W.shape[1]
    nfft = 512
    P = np.abs(np.fft.rfft(W * np.hanning(L)[None, :], n=nfft, axis=1)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs)
    pt = np.maximum(P.sum(axis=1), 1e-12)
    band = lambda a, b: 100 * P[:, (f >= a) & (f < b)].sum(axis=1) / pt  # noqa: E731
    cdf = np.cumsum(P, axis=1) / pt[:, None]
    rr_win = np.stack([rr[np.clip(keep - k, 0, len(rr) - 1)] for k in range(1, 11)], axis=1)
    out.update(
        fft_p0_5=band(0, 5), fft_p5_15=band(5, 15), fft_p15_40=band(15, 40), fft_p40=band(40, fs),
        fft_centroid=(P * f[None, :]).sum(axis=1) / pt, fft_edge90=f[np.argmax(cdf >= 0.9, axis=1)],
        hrv_sdnn10=rr_win.std(axis=1), hrv_rmssd10=np.sqrt(np.mean(np.diff(rr_win, axis=1) ** 2, axis=1)),
    )

    df = pd.DataFrame(out)
    waves = W[:, ::WAVE_STEP].astype(np.float32)
    wdf = pd.DataFrame(waves, columns=[f"w{i}" for i in range(waves.shape[1])], index=df.index)
    return pd.concat([df, wdf], axis=1)


def extract_record(rec: M.MitRecord, snr_db: float | None = None, seed: int = 0) -> pd.DataFrame:
    """Lọc DWT bản ghi (tùy chọn cộng nhiễu trước) rồi trích đặc trưng mọi nhịp có nhãn."""
    x = rec.signal - np.median(rec.signal)
    if snr_db is not None:
        x = PP.add_noise(x, snr_db, seed=seed + rec.record, fs=rec.fs)
    filt = PP.dwt_denoise(x, rec.fs)["filtered"]
    df = extract(filt, rec.ann_sample, rec.fs)
    meta = pd.DataFrame({"record": rec.record, "split": M.split_of(rec.record),
                         "symbol": rec.ann_symbol[df["idx"]], "aami": rec.ann_aami[df["idx"]]}, index=df.index)
    feat_cols = ALL_SCALAR + GROUPS["E"]["cols"]
    df[feat_cols] = df[feat_cols].astype(np.float32)
    return pd.concat([meta, df], axis=1)
