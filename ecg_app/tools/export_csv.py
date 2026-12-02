"""Xuất một đoạn bản ghi WFDB ra CSV (cột time_s, ecg_mv) để thử chức năng tải CSV.

    python tools/export_csv.py data/incartdb/I01 --lead II --minutes 5
    python tools/export_csv.py data/mitdb/208 --start 600 --minutes 2 --out data/samples/208_10min.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import wfdb_io as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record", help="đường dẫn bản ghi không có đuôi, ví dụ data/mitdb/100")
    ap.add_argument("--lead", default=None, help="tên chuyển đạo (mặc định: MLII / II / kênh đầu)")
    ap.add_argument("--start", type=float, default=0.0, help="giây bắt đầu")
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = W.read_record(a.record)
    names = [x.upper() for x in rec.leads]
    if a.lead:
        ch = names.index(a.lead.upper())
    else:
        ch = next((names.index(n) for n in ("MLII", "II") if n in names), 0)
    i0, i1 = int(a.start * rec.fs), int((a.start + a.minutes * 60) * rec.fs)
    x = rec.signal[i0:i1, ch]
    out = Path(a.out) if a.out else ROOT / "data" / "samples" / f"{rec.name}_{rec.leads[ch]}_{int(rec.fs)}Hz.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time_s": np.round(a.start + np.arange(len(x)) / rec.fs, 5), "ecg_mv": np.round(x, 4)}).to_csv(out, index=False)
    print(f"Đã ghi {out} ({len(x)} mẫu, {rec.fs:g} Hz, chuyển đạo {rec.leads[ch]})")


if __name__ == "__main__":
    main()
