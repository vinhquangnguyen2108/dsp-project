"""Tải bộ dữ liệu ECG định dạng WFDB từ PhysioNet vào data/<db>/.

Ví dụ:
    python tools/download_physionet.py mitdb                 # 48 bản ghi MIT-BIH Arrhythmia (bắt buộc, ~90 MB)
    python tools/download_physionet.py incartdb              # 3 bản ghi mẫu INCART (I01-I03, ~33 MB)
    python tools/download_physionet.py incartdb --all        # toàn bộ 75 bản ghi INCART (~830 MB)
    python tools/download_physionet.py svdb --records 800 801 853
    python tools/download_physionet.py --list                # xem các bộ dữ liệu hỗ trợ

Mỗi bản ghi gồm .hea (header), .dat (tín hiệu) và file nhãn (.atr). Dữ liệu PhysioNet dùng giấy phép
Open Data Commons Attribution; khi dùng trong báo cáo cần trích dẫn bộ dữ liệu và PhysioNet.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

DATABASES = {
    "mitdb": {
        "name": "MIT-BIH Arrhythmia Database", "version": "1.0.0", "ann": ["atr"],
        "default": "all", "size": "~90 MB (48 bản ghi)",
        "note": "Bắt buộc: dùng để huấn luyện và đánh giá.",
    },
    "incartdb": {
        "name": "St Petersburg INCART 12-lead Arrhythmia Database", "version": "1.0.0", "ann": ["atr"],
        "default": ["I01", "I02", "I03"], "size": "~11 MB / bản ghi (75 bản ghi)",
        "note": "12 chuyển đạo, 257 Hz, 30 phút, nhãn từng nhịp. Kiểm tra trên bộ dữ liệu khác.",
    },
    "svdb": {
        "name": "MIT-BIH Supraventricular Arrhythmia Database", "version": "1.0.0", "ann": ["atr"],
        "default": ["800", "801", "802", "853"], "size": "~0.7 MB / bản ghi (78 bản ghi)",
        "note": "2 kênh, 128 Hz, 30 phút, nhiều ngoại tâm thu trên thất.",
    },
    "afdb": {
        "name": "MIT-BIH Atrial Fibrillation Database", "version": "1.0.0", "ann": ["atr", "qrs"],
        "default": ["04015"], "size": "~27 MB / bản ghi (23 bản ghi)",
        "note": "2 kênh, 250 Hz, 10 giờ; chỉ có nhãn nhịp điệu (AFIB/N...), không có nhãn từng nhịp.",
    },
    "nsrdb": {
        "name": "MIT-BIH Normal Sinus Rhythm Database", "version": "1.0.0", "ann": ["atr"],
        "default": ["16265"], "size": "~10 MB / bản ghi, rất dài (~24 giờ)",
        "note": "Người khỏe mạnh, 128 Hz. Dùng để thử trường hợp bình thường.",
    },
}

MITDB_RECORDS = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 111, 112, 113, 114, 115, 116, 117, 118, 119,
                 121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215, 217, 219,
                 220, 221, 222, 223, 228, 230, 231, 232, 233, 234]


def base_url(db: str) -> str:
    return f"https://physionet.org/files/{db}/{DATABASES[db]['version']}/"


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ecg-dsp-course/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def record_list(db: str, all_: bool, records: list[str] | None) -> list[str]:
    if records:
        return records
    if db == "mitdb":
        return [str(r) for r in MITDB_RECORDS]
    if all_:
        return [ln.strip() for ln in get(base_url(db) + "RECORDS").decode().splitlines() if ln.strip()]
    return list(DATABASES[db]["default"])


def fetch(db: str, name: str) -> str:
    dst = DATA / db / name
    if dst.exists() and dst.stat().st_size > 0:
        return f"{db}/{name} (đã có)"
    for attempt in range(4):
        try:
            data = get(base_url(db) + name)
            break
        except Exception as e:  # noqa: BLE001 - mạng chập chờn: thử lại
            if attempt == 3:
                return f"{db}/{name} LỖI sau 4 lần thử: {e}. Chạy lại lệnh để tải tiếp."
            time.sleep(2 * (attempt + 1))
    dst.write_bytes(data)
    return f"{db}/{name}  {len(data) / 1e6:.1f} MB"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db", nargs="?", choices=list(DATABASES))
    ap.add_argument("--records", nargs="+", help="chỉ tải các bản ghi này")
    ap.add_argument("--all", action="store_true", help="tải toàn bộ bản ghi của bộ dữ liệu")
    ap.add_argument("--list", action="store_true", help="liệt kê bộ dữ liệu hỗ trợ")
    a = ap.parse_args()
    if a.list or not a.db:
        for k, v in DATABASES.items():
            print(f"{k:9s} {v['name']}\n          {v['size']}. {v['note']}\n          {base_url(k)}")
        return
    recs = record_list(a.db, a.all, a.records)
    (DATA / a.db).mkdir(parents=True, exist_ok=True)
    files = [f"{r}.{ext}" for r in recs for ext in ["hea", "dat", *DATABASES[a.db]["ann"]]]
    print(f"Tải {len(recs)} bản ghi {DATABASES[a.db]['name']} vào {DATA / a.db}")
    with ThreadPoolExecutor(6) as ex:
        for i, msg in enumerate(ex.map(lambda f: fetch(a.db, f), files), 1):
            print(f"[{i}/{len(files)}] {msg}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
