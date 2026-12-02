"""Pipeline phân loại nhịp và các thước đo đánh giá.

- EigenPCA: PCA cài đặt đúng công thức (4) của bài báo 17 (phân rã trị riêng ma trận hiệp phương sai),
  giữ số thành phần đạt >= 95% phương sai. Học trên tập huấn luyện, áp dụng cho tập kiểm tra.
- 4 bộ phân loại: LDA (tuyến tính, như de Chazal 2004), kNN, SVM (RBF), Random Forest.
- Mất cân bằng lớp: lấy ngẫu nhiên tối đa N_CAP nhịp lớp N khi huấn luyện, các lớp khác giữ nguyên;
  thêm trọng số lớp cân bằng cho SVM / RF, prior đều cho LDA.
- Thước đo theo AAMI: Se (độ nhạy) và +P (giá trị dự đoán dương) từng lớp, F1 vĩ mô, độ chính xác.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import features as F
from .io_mitbih import CLASSES

N_CAP = 6000
SEED = 0


class EigenPCA(BaseEstimator, TransformerMixin):
    """PCA theo công thức (4): Cov = 1/(N-1) · Pᵀ P (P đã trừ trung bình), lấy trị riêng/vector riêng."""

    def __init__(self, var_keep: float = 0.95, n_components: int | None = None):
        self.var_keep = var_keep
        self.n_components = n_components

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        P = X - self.mean_
        cov = P.T @ P / max(len(X) - 1, 1)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        self.eigvals_ = np.clip(vals[order], 0, None)
        self.eigvecs_ = vecs[:, order]
        self.ratio_ = self.eigvals_ / max(self.eigvals_.sum(), 1e-12)
        self.cum_ = np.cumsum(self.ratio_)
        k = self.n_components or int(np.searchsorted(self.cum_, self.var_keep) + 1)
        self.k_ = int(np.clip(k, 1, X.shape[1]))
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) @ self.eigvecs_[:, : self.k_]

    def get_feature_names_out(self, input_features=None):
        return np.array([f"PC{i + 1}" for i in range(self.k_)])


CLASSIFIERS = {
    "LDA": lambda: LinearDiscriminantAnalysis(priors=[1 / len(CLASSES)] * len(CLASSES)),
    "kNN": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "SVM": lambda: SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"),
    "RF": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
                                         n_jobs=-1, random_state=SEED),
}
CLASSIFIER_NAMES = {"LDA": "Phân biệt tuyến tính (LDA)", "kNN": "k láng giềng gần (k=5)",
                    "SVM": "SVM nhân RBF", "RF": "Rừng ngẫu nhiên (200 cây)"}


def columns_of(groups) -> list[str]:
    return [c for g in groups for c in F.GROUPS[g]["cols"]]


def build(groups, clf: str = "RF", pca_all: bool = False) -> Pipeline:
    """Pipeline: chuẩn hóa nhóm vô hướng, PCA cho dạng sóng (nhóm E), rồi bộ phân loại.

    pca_all=True: thêm PCA (95% phương sai) trên toàn bộ vector đặc trưng sau chuẩn hóa, như bài báo
    dùng PCA để giảm số đặc trưng.
    """
    groups = sorted(groups)
    parts = []
    scal = [c for g in groups if g != "E" for c in F.GROUPS[g]["cols"]]
    if scal:
        parts.append(("scalar", StandardScaler(), scal))
    if "E" in groups:
        parts.append(("pca_wave", Pipeline([("pca", EigenPCA(0.95)), ("sc", StandardScaler())]), F.GROUPS["E"]["cols"]))
    steps = [("features", ColumnTransformer(parts))]
    if pca_all:
        steps.append(("pca_all", EigenPCA(0.95)))
    steps.append(("clf", CLASSIFIERS[clf]()))
    return Pipeline(steps)


def balance(df: pd.DataFrame, cap: int = N_CAP, seed: int = SEED) -> pd.DataFrame:
    df = df[df["aami"].isin(CLASSES)]
    n = df[df["aami"] == "N"]
    if len(n) > cap:
        n = n.sample(cap, random_state=seed)
    return pd.concat([n, df[df["aami"] != "N"]]).sort_index()


def evaluate(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    out = {"acc": 100 * np.trace(cm) / max(cm.sum(), 1),
           "macro_f1": 100 * f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)}
    for i, c in enumerate(CLASSES):
        tp, fn, fp = cm[i, i], cm[i].sum() - cm[i, i], cm[:, i].sum() - cm[i, i]
        se = 100 * tp / (tp + fn) if tp + fn else np.nan
        pp = 100 * tp / (tp + fp) if tp + fp else np.nan
        out[f"Se_{c}"], out[f"P_{c}"] = se, pp
        out[f"F1_{c}"] = 2 * se * pp / (se + pp) if se + pp else 0.0
    out["cm"] = cm.tolist()
    return out


def fit_eval(train: pd.DataFrame, test: pd.DataFrame, groups, clf: str = "RF", pca_all: bool = False):
    tr = balance(train)
    model = build(groups, clf, pca_all).fit(tr, tr["aami"])
    te = test[test["aami"].isin(CLASSES)]
    res = evaluate(te["aami"], model.predict(te))
    res["n_features"] = n_output_features(model)
    res["n_input"] = len(columns_of(groups))
    return res, model


def n_output_features(model: Pipeline) -> int:
    ct = model.named_steps["features"]
    n = sum(len(cols) for name, _, cols in ct.transformers_ if name == "scalar")
    if "pca_wave" in ct.named_transformers_:
        n += ct.named_transformers_["pca_wave"].named_steps["pca"].k_
    if "pca_all" in model.named_steps:
        n = model.named_steps["pca_all"].k_
    return n


def group_permutation_importance(model: Pipeline, test: pd.DataFrame, groups, n_repeats: int = 3,
                                 seed: int = SEED) -> pd.DataFrame:
    """Xáo trộn đồng thời mọi cột của một nhóm (giữ nguyên các nhóm khác) -> F1 vĩ mô giảm bao nhiêu."""
    te = test[test["aami"].isin(CLASSES)].reset_index(drop=True)
    base = evaluate(te["aami"], model.predict(te))["macro_f1"]
    rng = np.random.default_rng(seed)
    rows = []
    for g in groups:
        cols = F.GROUPS[g]["cols"]
        drops = []
        for _ in range(n_repeats):
            sh = te.copy()
            sh[cols] = te[cols].to_numpy()[rng.permutation(len(te))]
            drops.append(base - evaluate(te["aami"], model.predict(sh))["macro_f1"])
        rows.append({"group": g, "drop_mean": float(np.mean(drops)), "drop_std": float(np.std(drops)),
                     "base_f1": base})
    return pd.DataFrame(rows)


def fisher_scores(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Điểm Fisher từng đặc trưng: Σ n_c (μ_c - μ)² / Σ n_c σ_c² (lớn = phân tách lớp tốt)."""
    d = df[df["aami"].isin(CLASSES)]
    rows = []
    for c in cols:
        v = d[c].astype(float)
        mu = v.mean()
        g = v.groupby(d["aami"])
        num = (g.count() * (g.mean() - mu) ** 2).sum()
        den = (g.count() * g.var(ddof=0)).sum()
        rows.append({"feature": c, "group": F.group_of(c), "fisher": float(num / den) if den > 0 else 0.0})
    return pd.DataFrame(rows).sort_values("fisher", ascending=False)
