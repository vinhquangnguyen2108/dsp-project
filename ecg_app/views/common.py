"""Hàm nạp dữ liệu có cache, dùng chung giữa các trang."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core import classify as C
from core import experiments as E
from core import io_mitbih as M
from core import preprocess as PP
from core import rpeak as RP


@st.cache_resource(show_spinner="Đang đọc bản ghi MIT-BIH…", max_entries=8)
def record(r: int) -> M.MitRecord:
    return M.load(r)


@st.cache_resource(show_spinner="Đang lọc DWT…", max_entries=8)
def processed(r: int, snr: float | None = None, blw: bool = False, pl: bool = False, seed: int = 0) -> dict:
    rec = record(r)
    x0 = rec.signal - np.median(rec.signal)
    x = x0 if (snr is None and not blw and not pl) else PP.add_noise(
        x0, 200 if snr is None else snr, seed=seed + r, fs=rec.fs, blw=blw, powerline=pl)
    d = PP.dwt_denoise(x, rec.fs)
    pk, env = RP.detect(d["filtered"], d["qrs_band"], rec.fs)
    return {"x0": x0, "x": x, "dwt": d, "peaks": pk, "env": env,
            "analytic": RP.analytic(d["filtered"], rec.fs), "match": RP.match(pk, rec.ann_sample, rec.fs)}


@st.cache_resource(show_spinner="Đang nạp bộ đặc trưng…")
def dataset(snr=None) -> pd.DataFrame:
    return E.load_dataset(snr)


@st.cache_resource(show_spinner=False)
def results() -> dict:
    return E.load_results()


@st.cache_data(show_spinner="Đang huấn luyện…", max_entries=32)
def fit_eval(groups: tuple, clf: str, pca_all: bool, snr) -> dict:
    data = dataset()
    train = data[data["split"] == "DS1"]
    test = data[data["split"] == "DS2"] if snr is None else dataset(snr)
    res, model = C.fit_eval(train, test, list(groups), clf, pca_all)
    if "E" in groups:
        res["k_wave"] = model.named_steps["features"].named_transformers_["pca_wave"].named_steps["pca"].k_
    if pca_all:
        res["k_all"] = model.named_steps["pca_all"].k_
    return res


def record_label(r: int) -> str:
    return f"{r} · {M.split_of(r)}"


def need_data() -> bool:
    if not M.available():
        st.error("Chưa có dữ liệu MIT-BIH. Chạy `python tools/download_mitdb.py` trong thư mục ecg_app.")
        return True
    return False


def need_results() -> bool:
    if not E.dataset_ready() or not E.results_ready():
        st.error("Chưa có đặc trưng / kết quả thực nghiệm. Chạy `python tools/run_all.py` (khoảng 5-10 phút).")
        return True
    return False


def fmt_pct(v) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f} %"
