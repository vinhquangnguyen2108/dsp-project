"""Chạy toàn bộ: trích đặc trưng (data/features), thực nghiệm (results/) và lưu mô hình dự đoán.

    python tools/download_physionet.py mitdb   # một lần, ~90 MB
    python tools/run_all.py                    # trích đặc trưng + thực nghiệm + mô hình (~8 phút)
    python tools/run_all.py --exp              # chỉ chạy lại thực nghiệm + mô hình (đã có đặc trưng)
    python tools/run_all.py --model            # chỉ huấn luyện lại mô hình dự đoán (vài giây)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import experiments as E  # noqa: E402

if __name__ == "__main__":
    if "--model" in sys.argv:
        E.train_deploy_model()
        sys.exit()
    if "--exp" not in sys.argv:
        E.build_dataset()
    E.run_all()
