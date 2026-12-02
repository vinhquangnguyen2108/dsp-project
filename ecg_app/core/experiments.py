"""Dựng bộ dữ liệu đặc trưng và chạy các thực nghiệm so sánh. Kết quả lưu ra results/ để app đọc nhanh.

Thực nghiệm (huấn luyện DS1, kiểm tra DS2, inter-patient):
 1. single      : từng nhóm đặc trưng riêng lẻ × 4 bộ phân loại
 2. all         : toàn bộ 6 nhóm × 4 bộ phân loại
 3. ablation    : bỏ từng nhóm khỏi tập đầy đủ
 4. forward     : chọn nhóm tham lam (forward selection) bằng GroupKFold theo bệnh nhân trên DS1
 5. importance  : độ quan trọng hoán vị theo nhóm (RF, toàn bộ nhóm)
 6. fisher      : điểm Fisher từng đặc trưng trên DS1
 7. noise       : huấn luyện trên tín hiệu sạch, kiểm tra DS2 có nhiễu ở các mức SNR
 8. split       : intra-patient (trộn ngẫu nhiên) so với inter-patient
 9. pca_all     : PCA trên toàn bộ vector đặc trưng (như bài báo) — giảm bao nhiêu % đặc trưng, F1 đổi ra sao
và đánh giá bộ dò đỉnh R (bài báo 17) trên 48 bản ghi, sạch và có nhiễu.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split

from . import classify as C
from . import features as F
from . import io_mitbih as M
from . import preprocess as PP
from . import rpeak as RP

FEAT_DIR = M.ROOT / "data" / "features"
RES_DIR = M.ROOT / "results"
SNR_LEVELS = [24, 18, 12, 6]
GROUP_KEYS = list(F.GROUPS)


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------------------- bộ dữ liệu
def feat_path(snr=None) -> Path:
    return FEAT_DIR / ("beats_clean.parquet" if snr is None else f"beats_ds2_snr{snr}.parquet")


def build_dataset():
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    recs = M.DS1 + M.DS2
    _log(f"Trích đặc trưng {len(recs)} bản ghi (sạch)")
    pd.concat([F.extract_record(M.load(r)) for r in recs], ignore_index=True).to_parquet(feat_path())
    for snr in SNR_LEVELS:
        _log(f"Trích đặc trưng DS2 ở SNR = {snr} dB")
        pd.concat([F.extract_record(M.load(r), snr_db=snr) for r in M.DS2],
                  ignore_index=True).to_parquet(feat_path(snr))


def load_dataset(snr=None) -> pd.DataFrame:
    return pd.read_parquet(feat_path(snr))


def dataset_ready() -> bool:
    return feat_path().exists()


# ----------------------------------------------------------------------------- dò đỉnh R
def rpeak_eval(records=M.ALL_RECORDS, snrs=(None, *SNR_LEVELS)) -> pd.DataFrame:
    rows = []
    for r in records:
        rec = M.load(r)
        x0 = rec.signal - np.median(rec.signal)
        for snr in snrs:
            x = x0 if snr is None else PP.add_noise(x0, snr, seed=r, fs=rec.fs)
            d = PP.dwt_denoise(x, rec.fs)
            pk, _ = RP.detect(d["filtered"], d["qrs_band"], rec.fs)
            m = RP.match(pk, rec.ann_sample, rec.fs)
            rows.append({"record": r, "snr": "sạch" if snr is None else snr, **m})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- tiện ích
def _label(groups) -> str:
    return "+".join(sorted(groups))


def _row(exp, groups, clf, res, **extra):
    r = {"experiment": exp, "groups": _label(groups), "n_groups": len(groups), "classifier": clf,
         **{k: v for k, v in res.items() if k != "cm"}, **extra}
    return r


def run_all(classifiers=("LDA", "kNN", "SVM", "RF")):
    RES_DIR.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    data = data[data["aami"].isin(M.CLASSES)].reset_index(drop=True)
    train, test = data[data["split"] == "DS1"], data[data["split"] == "DS2"]
    rows, cms = [], {}

    def run(exp, groups, clf, tr=train, te=test, **kw):
        res, model = C.fit_eval(tr, te, groups, clf, **{k: v for k, v in kw.items() if k == "pca_all"})
        key = f"{exp}|{_label(groups)}|{clf}" + ("" if "tag" not in kw else f"|{kw['tag']}")
        cms[key] = res["cm"]
        rows.append(_row(exp, groups, clf, res, **{k: v for k, v in kw.items() if k != "pca_all"}))
        _log(f"{key:40s} F1={res['macro_f1']:.1f}  acc={res['acc']:.1f}")
        return res, model

    # 0. thống kê dữ liệu
    stats = data.groupby(["split", "aami"]).size().unstack(fill_value=0)
    stats.to_csv(RES_DIR / "dataset_stats.csv")

    # 1-3. riêng lẻ, đầy đủ, bỏ từng nhóm
    for clf in classifiers:
        for g in GROUP_KEYS:
            run("single", [g], clf)
        run("all", GROUP_KEYS, clf)
        for g in GROUP_KEYS:
            run("ablation", [x for x in GROUP_KEYS if x != g], clf, removed=g)

    # 4. chọn nhóm tham lam bằng kiểm định chéo theo bệnh nhân trên DS1 (không nhìn DS2 khi chọn)
    gkf = GroupKFold(n_splits=5)
    chosen, remaining, fwd = [], list(GROUP_KEYS), []
    while remaining:
        scores = {}
        for g in remaining:
            cand, f1s = chosen + [g], []
            for tr_i, va_i in gkf.split(train, train["aami"], groups=train["record"]):
                res, _ = C.fit_eval(train.iloc[tr_i], train.iloc[va_i], cand, "RF")
                f1s.append(res["macro_f1"])
            scores[g] = float(np.mean(f1s))
        best = max(scores, key=scores.get)
        chosen.append(best)
        remaining.remove(best)
        res, _ = run("forward", chosen, "RF", step=len(chosen), added=best, cv_f1=scores[best])
        fwd.append({"step": len(chosen), "added": best, "cv_f1": scores[best], "test_f1": res["macro_f1"],
                    **{f"cv_{k}": v for k, v in scores.items()}})
    pd.DataFrame(fwd).to_csv(RES_DIR / "forward.csv", index=False)

    # 5. độ quan trọng hoán vị theo nhóm
    _, rf_all = C.fit_eval(train, test, GROUP_KEYS, "RF")
    C.group_permutation_importance(rf_all, test, GROUP_KEYS, n_repeats=5).to_csv(RES_DIR / "importance.csv",
                                                                                  index=False)
    # Gini importance từng đặc trưng (cột của nhóm E là các PC)
    names = rf_all.named_steps["features"].get_feature_names_out()
    gi = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names],
                       "gini": rf_all.named_steps["clf"].feature_importances_})
    gi["group"] = [F.group_of(f) if not f.startswith("PC") else "E" for f in gi["feature"]]
    gi.sort_values("gini", ascending=False).to_csv(RES_DIR / "gini.csv", index=False)

    # 6. điểm Fisher
    C.fisher_scores(train, F.ALL_SCALAR).to_csv(RES_DIR / "fisher.csv", index=False)

    # 7. nhiễu: huấn luyện sạch, kiểm tra có nhiễu
    for snr in SNR_LEVELS:
        noisy = load_dataset(snr)
        for clf in ("LDA", "RF"):
            for gs in [[g] for g in GROUP_KEYS] + [GROUP_KEYS]:
                run("noise", gs, clf, te=noisy, snr=snr, tag=f"snr{snr}")
    for clf in ("LDA", "RF"):   # mốc sạch cho đường cong nhiễu
        for gs in [[g] for g in GROUP_KEYS] + [GROUP_KEYS]:
            run("noise", gs, clf, snr=99, tag="clean")

    # 8. intra-patient vs inter-patient
    tr_i, te_i = train_test_split(data, test_size=0.5, stratify=data["aami"], random_state=C.SEED)
    for clf in classifiers:
        run("split", GROUP_KEYS, clf, tr=tr_i, te=te_i, scheme="intra", tag="intra")
        run("split", GROUP_KEYS, clf, scheme="inter", tag="inter")

    # 9. PCA trên toàn bộ vector đặc trưng (giống bài báo)
    for clf in classifiers:
        run("pca_all", GROUP_KEYS, clf, pca_all=True)

    pd.DataFrame(rows).to_csv(RES_DIR / "results.csv", index=False)
    (RES_DIR / "confusion.json").write_text(json.dumps(cms))

    # PCA dạng sóng: phổ trị riêng (scree) cho trang giải thích
    pca = C.EigenPCA(0.95).fit(C.balance(train)[F.GROUPS["E"]["cols"]])
    pd.DataFrame({"pc": np.arange(1, len(pca.ratio_) + 1), "ratio": pca.ratio_, "cum": pca.cum_}).to_csv(
        RES_DIR / "pca_scree.csv", index=False)
    np.save(RES_DIR / "pca_eigvecs.npy", pca.eigvecs_[:, :6])
    np.save(RES_DIR / "pca_mean.npy", pca.mean_)

    _log("Đánh giá bộ dò đỉnh R")
    rpeak_eval().to_csv(RES_DIR / "rpeak_eval.csv", index=False)
    train_deploy_model()
    _log("Xong")


# ----------------------------------------------------------------------------- mô hình triển khai
MODEL_PATH = RES_DIR / "model.joblib"
MODEL_META = RES_DIR / "model.json"


def deploy_groups() -> list[str]:
    """Nhóm đặc trưng cho mô hình triển khai: bước có F1 kiểm định chéo (DS1) cao nhất của forward selection."""
    p = RES_DIR / "forward.csv"
    if not p.exists():
        return ["A", "E", "F"]
    fwd = pd.read_csv(p)
    best = int(fwd["cv_f1"].idxmax())
    return sorted(fwd["added"][: best + 1])


def train_deploy_model(clf: str = "RF"):
    """Huấn luyện trên DS1 (DS2 giữ làm dữ liệu 'chưa từng thấy' cho demo), lưu mô hình + độ tin cậy từng lớp."""
    import joblib

    groups = deploy_groups()
    data = load_dataset()
    data = data[data["aami"].isin(M.CLASSES)]
    train, test = data[data["split"] == "DS1"], data[data["split"] == "DS2"]
    res, model = C.fit_eval(train, test, groups, clf)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    # Ngưỡng "chắc chắn" cho lớp bất thường: chọn bằng dự đoán out-of-fold (GroupKFold theo bệnh nhân) trên DS1.
    tr = train.reset_index(drop=True)
    oof = np.zeros((len(tr), len(M.CLASSES)))
    for a, b in GroupKFold(5).split(tr, tr["aami"], groups=tr["record"]):
        sub = C.balance(tr.iloc[a])
        m = C.build(groups, clf).fit(sub, sub["aami"])
        oof[b] = m.predict_proba(tr.iloc[b])
    cls = np.array(m.classes_)

    def decide(p, t):
        pred = cls[p.argmax(1)].copy()
        pred[(pred != "N") & (p.max(1) < t)] = "N"
        return pred

    taus = [0.4, 0.5, 0.6, 0.7]
    cv = {t: C.evaluate(tr["aami"], decide(oof, t))["macro_f1"] for t in taus}
    tau = max(cv, key=cv.get)
    te = test[test["aami"].isin(M.CLASSES)]
    res_tau = C.evaluate(te["aami"], decide(model.predict_proba(te), tau))
    meta = {"groups": groups, "classifier": clf, "trained_on": "DS1 (22 bệnh nhân MIT-BIH)",
            "evaluated_on": "DS2 (22 bệnh nhân khác)", "classes": M.CLASSES, "tau": tau,
            "tau_cv_f1": {str(k): v for k, v in cv.items()},
            "metrics": {k: (float(v) if not isinstance(v, list) else v) for k, v in res.items()},
            "metrics_confident": {k: (float(v) if not isinstance(v, list) else v) for k, v in res_tau.items()}}
    MODEL_META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"Mô hình triển khai {clf} nhóm {'+'.join(groups)}: F1 DS2 = {res['macro_f1']:.1f}")


def model_ready() -> bool:
    return MODEL_PATH.exists() and MODEL_META.exists()


# ----------------------------------------------------------------------------- đọc kết quả cho app
def results_ready() -> bool:
    return (RES_DIR / "results.csv").exists()


def load_results() -> dict:
    out = {"results": pd.read_csv(RES_DIR / "results.csv"),
           "confusion": json.loads((RES_DIR / "confusion.json").read_text())}
    for name in ("forward", "importance", "gini", "fisher", "pca_scree", "rpeak_eval"):
        p = RES_DIR / f"{name}.csv"
        out[name] = pd.read_csv(p) if p.exists() else None
    p = RES_DIR / "dataset_stats.csv"
    out["dataset_stats"] = pd.read_csv(p, index_col=0) if p.exists() else None
    return out


def all_combos():
    return [c for k in range(1, len(GROUP_KEYS) + 1) for c in itertools.combinations(GROUP_KEYS, k)]
