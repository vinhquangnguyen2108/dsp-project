"""Bộ tạo tín hiệu ECG mô phỏng (tổng các hàm Gauss cho sóng P, Q, R, S, T).

Mỗi nhịp được dựng từ một danh sách sóng (offset so với đỉnh R [s], biên độ [mV],
độ rộng sigma [s]). Nhịp điệu (chuỗi RR) và hình thái thay đổi theo kịch bản bệnh lý,
đồng thời giữ lại vị trí đỉnh R "chuẩn" để đánh giá thuật toán phát hiện (TP/FP/FN).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# (offset_s, amp_mV, sigma_s); offset của sóng T được co giãn theo sqrt(RR) (công thức Bazett)
P_WAVE = (-0.20, 0.15, 0.025)
NORMAL_QRS = [(-0.035, -0.12, 0.010), (0.0, 1.20, 0.011), (0.035, -0.28, 0.011)]
NORMAL_T = (0.27, 0.32, 0.055)

PVC_QRS = [(0.0, 1.55, 0.030), (0.075, -0.50, 0.030)]
PVC_T = (0.34, -0.45, 0.070)

LBBB_QRS = [(-0.025, 0.80, 0.018), (0.030, 0.95, 0.020), (0.085, -0.12, 0.015)]
LBBB_T = (0.32, -0.25, 0.070)

ESCAPE_QRS = [(0.0, 1.10, 0.022), (0.055, -0.35, 0.022)]  # nhịp thoát thất (block tim)

ST_ELEVATION = (0.10, 0.24, 0.040)  # nâng điểm J / đoạn ST (thiếu máu cơ tim)

SCENARIOS = {
    "normal": "Nhịp xoang bình thường (NSR)",
    "bradycardia": "Nhịp chậm xoang (Bradycardia)",
    "tachycardia": "Nhịp nhanh xoang (Tachycardia)",
    "af": "Rung nhĩ (AF)",
    "pvc": "Ngoại tâm thu thất (PVC)",
    "lbbb": "Block nhánh trái (LBBB)",
    "ischemia": "Thiếu máu cơ tim (ISCH)",
    "sss": "Suy nút xoang (SSS)",
    "chb": "Block tim hoàn toàn (CHB)",
    "chf": "Suy tim sung huyết (CHF)",
    "vf": "Rung thất (VF)",
}

DEFAULT_HR = {
    "normal": 72, "bradycardia": 46, "tachycardia": 122, "af": 95, "pvc": 76,
    "lbbb": 80, "ischemia": 70, "sss": 52, "chb": 36, "chf": 98, "vf": 0,
}


@dataclass
class SyntheticECG:
    fs: int
    clean: np.ndarray
    noisy: np.ndarray
    r_peaks: np.ndarray  # chỉ số mẫu đỉnh R chuẩn (ground truth)
    beat_types: list[str] = field(default_factory=list)  # N, V, L, E (escape)
    scenario: str = "normal"


def _add_waves(x, t, tr, waves, t_scale=1.0, t_index=None):
    fs = 1.0 / (t[1] - t[0])
    lo = max(0, int((tr - 0.5) * fs))
    hi = min(len(x), int((tr + 0.8) * fs))
    if hi <= lo:
        return
    tt = t[lo:hi]
    for i, (off, amp, sig) in enumerate(waves):
        if t_index is not None and i == t_index:
            off = off * t_scale
        x[lo:hi] += amp * np.exp(-0.5 * ((tt - (tr + off)) / sig) ** 2)


def _sinus_rr(n, hr, cv, rng, rsa=0.03):
    base = 60.0 / hr
    k = np.arange(n)
    rr = base * (1 + rsa * np.sin(2 * np.pi * k * base * 0.25) + rng.normal(0, cv, n))
    return np.clip(rr, 0.28, 3.0)


def generate(scenario: str = "normal", duration: float = 20.0, fs: int = 360, hr: float | None = None,
             snr_db: float = 15.0, baseline_wander: bool = True, powerline: bool = True,
             seed: int = 0) -> SyntheticECG:
    rng = np.random.default_rng(seed)
    hr = float(hr or DEFAULT_HR.get(scenario, 72))
    n = int(duration * fs)
    t = np.arange(n) / fs
    x = np.zeros(n)
    r_times: list[float] = []
    types: list[str] = []

    def beat(tr, kind, rr):
        t_scale = np.sqrt(np.clip(rr, 0.3, 2.0))
        if kind == "N":
            waves = [P_WAVE, *NORMAL_QRS, NORMAL_T]
            _add_waves(x, t, tr, waves, t_scale, t_index=len(waves) - 1)
        elif kind == "N_noP":
            waves = [*NORMAL_QRS, NORMAL_T]
            _add_waves(x, t, tr, waves, t_scale, t_index=len(waves) - 1)
        elif kind == "ISCH":
            waves = [P_WAVE, *NORMAL_QRS, ST_ELEVATION, NORMAL_T]
            _add_waves(x, t, tr, waves, t_scale, t_index=len(waves) - 1)
        elif kind == "V":
            _add_waves(x, t, tr, [*PVC_QRS, PVC_T])
        elif kind == "L":
            waves = [P_WAVE, *LBBB_QRS, LBBB_T]
            _add_waves(x, t, tr, waves, t_scale, t_index=len(waves) - 1)
        elif kind == "E":
            _add_waves(x, t, tr, [*ESCAPE_QRS, (0.36, -0.30, 0.075)])
        elif kind == "LOWV":
            waves = [(-0.20, 0.06, 0.025), *[(o, a * 0.42, s) for o, a, s in NORMAL_QRS], (0.25, 0.12, 0.05)]
            _add_waves(x, t, tr, waves, t_scale, t_index=len(waves) - 1)

    if scenario == "vf":
        # Dao động hỗn loạn 4-6 Hz, biên độ thay đổi, không có phức bộ QRS
        f_inst = 5.0 + 0.8 * np.sin(2 * np.pi * 0.3 * t) + 0.4 * rng.standard_normal(n).cumsum() / np.sqrt(n)
        phase = 2 * np.pi * np.cumsum(f_inst) / fs
        amp = 0.45 * (1 + 0.5 * np.sin(2 * np.pi * 0.2 * t + rng.uniform(0, 6)))
        x += amp * np.sin(phase) + 0.12 * np.sin(1.7 * phase + 1.0)
    elif scenario == "chb":
        # Nhĩ ~78 bpm, thất (nhịp thoát) độc lập ~hr bpm -> phân ly nhĩ thất
        ta = 0.3
        while ta < duration:
            _add_waves(x, t, ta, [(0.0, 0.16, 0.025)])
            ta += 60.0 / 78 * (1 + rng.normal(0, 0.01))
        tv = 0.9
        while tv < duration - 0.5:
            r_times.append(tv); types.append("E")
            beat(tv, "E", 60.0 / hr)
            tv += 60.0 / hr * (1 + rng.normal(0, 0.015))
    else:
        tr = 0.6
        k = 0
        rr_prev = 60.0 / hr
        pause_at: set[int] = set()
        if scenario == "sss":  # ~1 lần ngưng xoang mỗi 8 nhịp
            n_beats = max(int(duration * hr / 60) - 3, 4)
            pause_at = set(rng.choice(np.arange(2, n_beats), size=max(1, n_beats // 8), replace=False).tolist())
        while tr < duration - 0.6:
            kind = "N"
            if scenario == "af":
                kind = "N_noP"
            elif scenario == "ischemia":
                kind = "ISCH"
            elif scenario == "lbbb":
                kind = "L"
            elif scenario == "chf":
                kind = "LOWV"
            elif scenario == "pvc" and k > 1 and k % 4 == 3:
                kind = "V"
            r_times.append(tr); types.append("V" if kind == "V" else ("L" if kind == "L" else "N"))
            beat(tr, kind, rr_prev)

            if scenario == "af":
                rr = 60.0 / hr * rng.uniform(0.62, 1.42)
            elif scenario == "chf":
                rr = 60.0 / hr * (1 + rng.normal(0, 0.006))
            else:
                rr = _sinus_rr(1, hr, 0.02, rng)[0] if scenario != "sss" else 60.0 / hr * (1 + rng.normal(0, 0.03))
            if scenario == "pvc":
                nxt_is_v = (k + 1) > 1 and ((k + 1) % 4 == 3)
                if nxt_is_v:
                    rr *= 0.62  # nhịp đến sớm
                if kind == "V":
                    rr = 60.0 / hr * 1.38  # nghỉ bù
            if scenario == "sss" and k in pause_at:
                rr = rng.uniform(2.4, 3.2)  # ngưng xoang
            rr_prev = rr
            tr += rr
            k += 1

    if scenario == "af":
        # Sóng f 5-7 Hz (như hình 5 - bản ghi 102)
        f_inst = 6.0 + 0.8 * np.sin(2 * np.pi * 0.15 * t)
        x += 0.07 * np.sin(2 * np.pi * np.cumsum(f_inst) / fs)

    clean = x.copy()
    noisy = x.copy()
    p_sig = np.var(clean) if np.var(clean) > 0 else 1e-3
    noisy += rng.normal(0, np.sqrt(p_sig / 10 ** (snr_db / 10)), n)
    if baseline_wander:
        noisy += 0.18 * np.sin(2 * np.pi * 0.22 * t + rng.uniform(0, 6)) + 0.10 * np.sin(2 * np.pi * 0.05 * t)
    if powerline:
        noisy += 0.03 * np.sin(2 * np.pi * 50 * t)

    r_idx = np.clip(np.round(np.array(r_times) * fs).astype(int), 0, n - 1) if r_times else np.array([], int)
    return SyntheticECG(fs=fs, clean=clean, noisy=noisy, r_peaks=r_idx, beat_types=types, scenario=scenario)
