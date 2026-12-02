"""Đọc MIT-BIH Arrhythmia Database và ánh xạ nhãn nhịp sang 5 lớp AAMI.

- 48 bản ghi, 2 kênh, fs = 360 Hz, ~30 phút. App dùng kênh MLII (kênh 0, riêng bản ghi 114 là kênh 1).
- Nhãn nhịp (.atr) do chuyên gia gán, đặt tại đỉnh R.
- Chia dữ liệu inter-patient theo de Chazal (2004): DS1 để huấn luyện, DS2 để kiểm tra; bỏ 4 bản ghi
  có máy tạo nhịp (102, 104, 107, 217) như khuyến nghị AAMI EC57.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import wfdb_io as W

ROOT = Path(__file__).resolve().parents[1]
MITDB_DIR = ROOT / "data" / "mitdb"
FS = 360

ALL_RECORDS = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119,
               121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 217, 219,
               220, 221, 222, 223, 228, 230, 231, 232, 233, 234]
PACED = [102, 104, 107, 217]
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220,
       223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232,
       233, 234]

# Ký hiệu nhịp MIT-BIH -> lớp AAMI EC57
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",   # nhịp xoang, block nhánh, thoát bộ nối/nhĩ
    "A": "S", "a": "S", "J": "S", "S": "S",              # ngoại tâm thu trên thất
    "V": "V", "E": "V",                                  # ngoại tâm thu thất, thoát thất
    "F": "F",                                            # nhịp hỗn hợp thất + bình thường
    "/": "Q", "f": "Q", "Q": "Q",                        # nhịp máy tạo nhịp / không phân loại được
}
CLASSES = ["N", "S", "V", "F"]   # lớp dùng để huấn luyện / đánh giá (Q quá ít, bỏ như các nghiên cứu khác)
CLASS_NAMES = {
    "N": "Bình thường & block nhánh (N)",
    "S": "Ngoại tâm thu trên thất (S)",
    "V": "Ngoại tâm thu thất (V)",
    "F": "Nhịp hỗn hợp (F)",
    "Q": "Không phân loại (Q)",
}
SYMBOL_NAMES = {
    "N": "Nhịp bình thường", "L": "Block nhánh trái", "R": "Block nhánh phải", "e": "Thoát nhĩ",
    "j": "Thoát bộ nối", "A": "Ngoại tâm thu nhĩ", "a": "Ngoại tâm thu nhĩ lạc hướng", "J": "Ngoại tâm thu bộ nối",
    "S": "Ngoại tâm thu trên thất", "V": "Ngoại tâm thu thất", "E": "Thoát thất", "F": "Hỗn hợp thất + bình thường",
    "/": "Máy tạo nhịp", "f": "Hỗn hợp máy tạo nhịp", "Q": "Không phân loại",
}


@dataclass
class MitRecord:
    record: int
    fs: float
    signal: np.ndarray      # MLII, mV
    lead: str
    ann_sample: np.ndarray  # vị trí nhịp (mẫu)
    ann_symbol: np.ndarray  # ký hiệu MIT
    ann_aami: np.ndarray    # lớp AAMI


def available(records=ALL_RECORDS) -> list[int]:
    return [r for r in records if (MITDB_DIR / f"{r}.dat").exists() and (MITDB_DIR / f"{r}.atr").exists()]


def load(record: int) -> MitRecord:
    base = MITDB_DIR / str(record)
    rec = W.read_record(base)
    ch = rec.leads.index("MLII") if "MLII" in rec.leads else 0
    ann = W.read_annotations(base.with_suffix(".atr"))
    beats = [a for a in ann if a["sym"] in AAMI]
    samp = np.array([a["sample"] for a in beats], dtype=int)
    sym = np.array([a["sym"] for a in beats])
    return MitRecord(record=record, fs=rec.fs, signal=rec.signal[:, ch], lead=rec.leads[ch],
                     ann_sample=samp, ann_symbol=sym, ann_aami=np.array([AAMI[s] for s in sym]))


def split_of(record: int) -> str:
    return "DS1" if record in DS1 else "DS2" if record in DS2 else "Máy tạo nhịp"
