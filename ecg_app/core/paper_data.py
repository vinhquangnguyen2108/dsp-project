"""Dữ liệu trích từ bài báo số 17.

V. Gupta, M. Mittal, "R-peak based Arrhythmia Detection using Hilbert Transform
and Principal Component Analysis", CIPECH-2018, IEEE, pp. 116-119.

Bài báo KHÔNG kèm tín hiệu ECG thô. Dữ liệu mẫu duy nhất là Bảng 1 (14 bản ghi
MIT-BIH) cùng mô tả hình 5 (bản ghi 102 - sóng f) và hình 6 (bản ghi 114 -
điểm J / thiếu máu cơ tim). App dùng các thông số này để tái tạo tín hiệu mô phỏng.
"""

import pandas as pd

PAPER = {
    "title": "R-peak based Arrhythmia Detection using Hilbert Transform and Principal Component Analysis",
    "authors": "Varun Gupta, Monika Mittal (EE Department, NIT Kurukshetra)",
    "venue": "CIPECH-2018, IEEE, tr. 116-119",
    "dataset": "MIT-BIH Arrhythmia Database (48 bản ghi, fs = 360 Hz)",
    "fs": 360,
    "results": {"SE": 99.88, "PP": 99.88, "F-m": 99.88, "MSE": 0.0766},
    "pca_feature_reduction_pct": 31.77,
    "pca_variance_kept": "95% - 98.77%",
    "fp_fn_pct": 0.11,
}

# Bảng 1: TP, FP, FN sau khi áp dụng PCA (cột "N" trong bài báo là FN).
TABLE_1 = pd.DataFrame(
    [
        (100, 2270, 2268, 1, 1, 7.712),
        (101, 1867, 1860, 2, 2, 3.125),
        (102, 2187, 2181, 1, 2, 11.23),
        (103, 2081, 2081, 1, 1, 7.712),
        (104, 2233, 2229, 4, 3, 7.981),
        (105, 2589, 2588, 7, 6, 10.321),
        (106, 2038, 2036, 2, 3, 5.651),
        (107, 2144, 2144, 3, 2, 8.110),
        (108, 1773, 1772, 2, 1, 7.818),
        (109, 2535, 2528, 2, 4, 6.1234),
        (111, 2126, 2122, 3, 1, 7.8121),
        (112, 2539, 2533, 2, 1, 8.9123),
        (113, 1797, 1794, 1, 3, 5.1211),
        (114, 1885, 1880, 4, 5, 8.9111),
    ],
    columns=["record", "actual_r_peaks", "tp", "fn", "fp", "snr_db"],
)

TABLE_1_TOTAL = {"actual_r_peaks": 30064, "tp": 30016, "fn": 35, "fp": 35, "snr_db": 7.61}

# Bản ghi MIT-BIH dài ~30 phút -> nhịp tim trung bình = số đỉnh R / 30.
RECORD_MINUTES = 30.0

# Đặc điểm bài báo mô tả riêng cho một số bản ghi.
RECORD_NOTES = {
    102: ("af", "Hình 5: phát hiện sóng f (rung nhĩ) dưới dạng đỉnh R nhờ phương sai PCA lớn nhất."),
    114: ("ischemia", "Hình 6: phát hiện điểm J bất thường - thiếu máu cơ tim (Ischemic)."),
}

# 9 nhóm loạn nhịp được bài báo liệt kê (mục III).
ARRHYTHMIA_CLASSES = {
    "NSR": "Nhịp xoang bình thường (Normal Sinus Rhythm)",
    "CHF": "Suy tim sung huyết (Congestive Heart Failure)",
    "AF": "Rung nhĩ (Atrial Fibrillation)",
    "VF": "Rung thất (Ventricular Fibrillation)",
    "PVC": "Ngoại tâm thu thất (Premature Ventricular Contraction)",
    "LBBB": "Block nhánh trái (Left Bundle Branch Block)",
    "CHB": "Block tim hoàn toàn (Complete Heart Block)",
    "ISCH": "Thiếu máu cơ tim / bệnh cơ tim (Ischemic/Dilated Cardiomyopathy)",
    "SSS": "Hội chứng suy nút xoang (Sick Sinus Syndrome)",
}


def table_with_metrics() -> pd.DataFrame:
    """Bảng 1 kèm SE, PP, F-m, MSE tính theo công thức (5)-(8) của bài báo."""
    df = TABLE_1.copy()
    df["hr_bpm"] = df["actual_r_peaks"] / RECORD_MINUTES
    df["se_pct"] = 100 * df["tp"] / (df["tp"] + df["fn"])
    df["pp_pct"] = 100 * df["tp"] / (df["tp"] + df["fp"])
    df["fm_pct"] = 2 * df["pp_pct"] * df["se_pct"] / (df["pp_pct"] + df["se_pct"])
    df["mse"] = (df["actual_r_peaks"] - df["tp"]) ** 2 / df["actual_r_peaks"]
    df["profile"] = df["record"].map(lambda r: RECORD_NOTES.get(r, ("normal", ""))[0])
    return df
