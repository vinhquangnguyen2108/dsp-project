"""Bộ đọc tối giản định dạng WFDB của PhysioNet (không cần cài thư viện wfdb).

Hỗ trợ:
- Header .hea (một đoạn, một hoặc nhiều tín hiệu cùng file).
- Tín hiệu định dạng 212 (MIT-BIH, European ST-T) và 16 (PTB-XL).
- File chú thích MIT (.atr): mã nhịp và chuỗi aux (ví dụ "(ST0+300" của European ST-T).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Record:
    name: str
    fs: float
    signal: np.ndarray            # (n_samples, n_sig) đơn vị mV
    leads: list[str]
    comments: list[str] = field(default_factory=list)


def read_header(path: str | Path) -> dict:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    rec = [ln for ln in lines if ln.strip() and not ln.startswith("#")]
    head = rec[0].split()
    n_sig, fs = int(head[1]), float(head[2].split("/")[0])
    n_samp = int(head[3]) if len(head) > 3 else None
    sigs = []
    for ln in rec[1:1 + n_sig]:
        p = ln.split()
        gain_s = p[2].split("(")[0].split("/")[0]
        baseline = int(p[2].split("(")[1].split(")")[0]) if "(" in p[2] else int(p[4]) if len(p) > 4 else 0
        sigs.append({"file": p[0], "fmt": int(p[1].split("x")[0].split(":")[0]),
                     "gain": float(gain_s) or 200.0, "baseline": baseline,
                     "lead": p[8] if len(p) > 8 else f"ch{len(sigs)}"})
    comments = [ln[1:].strip() for ln in lines if ln.startswith("#") and ln[1:].strip()]
    return {"n_sig": n_sig, "fs": fs, "n_samp": n_samp, "signals": sigs, "comments": comments}


def _read_212(raw: bytes, n_sig: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8)
    b = b[: len(b) // 3 * 3].reshape(-1, 3).astype(np.int16)
    s1 = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    s2 = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
    out = np.empty(2 * len(b), dtype=np.int16)
    out[0::2], out[1::2] = s1, s2
    out[out > 2047] -= 4096
    return out[: len(out) // n_sig * n_sig].reshape(-1, n_sig)


def read_record(base: str | Path, start: int = 0, length: int | None = None) -> Record:
    """Đọc bản ghi; base là đường dẫn không có đuôi (ví dụ .../e0103)."""
    base = Path(base)
    h = read_header(base.with_suffix(".hea"))
    fmt = {s["fmt"] for s in h["signals"]}
    files = {s["file"] for s in h["signals"]}
    if len(fmt) != 1 or len(files) != 1:
        raise ValueError("Chỉ hỗ trợ các tín hiệu cùng một file và cùng định dạng")
    fmt = fmt.pop()
    raw = (base.parent / files.pop()).read_bytes()
    n = h["n_sig"]
    if fmt == 212:
        d = _read_212(raw, n)
    elif fmt == 16:
        d = np.frombuffer(raw, dtype="<i2")
        d = d[: len(d) // n * n].reshape(-1, n)
    else:
        raise ValueError(f"Định dạng {fmt} chưa hỗ trợ")
    stop = None if length is None else start + length
    d = d[start:stop].astype(float)
    gain = np.array([s["gain"] for s in h["signals"]])
    base_v = np.array([s["baseline"] for s in h["signals"]])
    return Record(name=base.name, fs=h["fs"], signal=(d - base_v) / gain,
                  leads=[s["lead"] for s in h["signals"]], comments=h["comments"])


# Mã nhịp MIT (một phần): 1=N, 2=L, 3=R, 5=V, 8=A, 28=rhythm change, ...
BEAT_CODES = {1: "N", 2: "L", 3: "R", 4: "a", 5: "V", 6: "F", 7: "J", 8: "A", 9: "S", 10: "E",
              11: "j", 12: "/", 13: "Q", 34: "e", 38: "f"}


def read_annotations(path: str | Path) -> list[dict]:
    """Trả về danh sách {sample, code, sym, chan, aux}."""
    w = np.frombuffer(Path(path).read_bytes(), dtype="<u2")
    out, t, chan, i = [], 0, 0, 0
    while i < len(w):
        code, val = int(w[i] >> 10), int(w[i] & 0x3FF)
        i += 1
        if code == 0 and val == 0:
            break
        if code == 59:  # SKIP: 32-bit interval tiếp theo (PDP-11 order)
            hi, lo = int(w[i]), int(w[i + 1])
            iv = (hi << 16) | lo
            if iv >= 2 ** 31:
                iv -= 2 ** 32
            t += iv
            i += 2
            continue
        if code == 63:  # AUX gắn vào chú thích trước
            nb = val
            raw = w[i:i + (nb + 1) // 2].tobytes()[:nb]
            i += (nb + 1) // 2
            if out:
                out[-1]["aux"] = raw.decode("latin-1").rstrip("\x00")
            continue
        if code == 62:
            chan = val
            continue
        if code in (60, 61):  # NUM, SUB
            continue
        t += val
        out.append({"sample": t, "code": code, "sym": BEAT_CODES.get(code, str(code)), "chan": chan, "aux": ""})
    return out


def st_episodes(ann: list[dict], n_samples: int) -> list[dict]:
    """Ghép các chú thích "(ST<ch><+/->" ... "ST<ch><+/->)" của European ST-T thành đoạn."""
    open_ep, eps = {}, []
    for a in ann:
        x = a["aux"]
        if not x or "ST" not in x:
            continue
        if x.startswith("(ST"):
            key = x[3:5]  # vd "0+" hoặc "1-"
            open_ep[key] = a["sample"]
        elif x.startswith("ST") and x.endswith(")"):
            key = x[2:4]
            if key in open_ep:
                eps.append({"chan": int(key[0]), "dir": key[1], "start": open_ep.pop(key), "end": a["sample"]})
    for key, s in open_ep.items():
        eps.append({"chan": int(key[0]), "dir": key[1], "start": s, "end": n_samples})
    # Cực đại đoạn: "AST1+200" = kênh 1, nâng, lệch cực đại 200 µV
    peaks = [a for a in ann if a["aux"].startswith("AST") and len(a["aux"]) > 5]
    for e in eps:
        pk = [p for p in peaks if e["start"] <= p["sample"] <= e["end"] and p["aux"][3:5] == f"{e['chan']}{e['dir']}"]
        if pk:
            e["peak_sample"] = pk[0]["sample"]
            try:
                e["peak_uv"] = int(pk[0]["aux"][4:])
            except ValueError:
                e["peak_uv"] = None
    return sorted(eps, key=lambda e: (e["start"], e["chan"]))
