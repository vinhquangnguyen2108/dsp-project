"""Tái lập các con số của trang 7 (ST & động mạch vành) trên dữ liệu thật (sample_data/st_db).

Chạy từ thư mục ecg_app:   python tools/eval_st.py
1. Phát hiện đỉnh R trong các cửa sổ 30 s quanh đoạn ST của European ST-T (so với nhãn nhịp).
2. ΔST (đoạn ST - tham chiếu) so với giá trị cực đại chuyên gia chú thích.
3. Phát hiện đoạn ST tự động trên toàn bản ghi 2 giờ so với chuyên gia.
4. Gợi ý vùng động mạch vành trên 112 bản ghi PTB-XL so với nhãn nhóm.
"""
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import coronary as C, st_data as S, st_processing as P, wfdb_io as W  # noqa: E402

WIN = 30.0


def edb_windows():
    for rec in S.edb_catalog().record:
        h = W.read_header(S.EDB / f"{rec}.hea")
        full, eps = S.load_edb(rec)
        ann = W.read_annotations(S.EDB / f"{rec}.atr")
        fs, n = full.fs, int(WIN * full.fs)
        busy = np.zeros(h["n_samp"], bool)
        for e in eps:
            busy[e["start"]:e["end"]] = True
        ref0 = next(s for s in range(int(60 * fs), h["n_samp"] - n, n) if not busy[s:s + n].any())
        beats = np.array([a["sample"] for a in ann if a["sym"] in "NVLRAFSJaje"])
        yield rec, full, eps, beats, ref0, n


def main():
    print("== 1+2. European ST-T: dò R và ΔST trong cửa sổ quanh cực đại đoạn ST")
    tot, rows = np.zeros(3), []
    for rec, full, eps, beats, ref0, n in edb_windows():
        fs = full.fs
        st_of = lambda s0, ch: float(np.nanmedian(  # noqa: E731
            P.analyze_multilead(full.signal[s0:s0 + n], fs, full.leads)["per_lead"][full.leads[ch]]["features"]["st_dev_mv"]))
        for e in [e for e in eps if e.get("peak_uv") is not None]:
            s0 = int(np.clip(e["peak_sample"] - n // 2, 0, len(full.signal) - n))
            for ch in range(2):  # dò R một chuyển đạo (như app 1 kênh)
                truth = beats[(beats >= s0 + 25) & (beats < s0 + n - 25)] - s0
                m = P.match_peaks(P.detect_single(full.signal[s0:s0 + n, ch], fs), truth, fs, tol=0.15)
                tot += [m["tp"], m["fn"], m["fp"]]
            rows.append({"record": rec, "lead": full.leads[e["chan"]], "annot": e["peak_uv"] / 1000,
                         "meas": st_of(s0, e["chan"]) - st_of(ref0, e["chan"])})
    tp, fn, fp = tot
    print(f"   Dò R 1 chuyển đạo: Se = {100 * tp / (tp + fn):.2f} %, PP = {100 * tp / (tp + fp):.2f} %")
    d = pd.DataFrame(rows)
    err = d.meas - d.annot
    ok = ((np.sign(d.meas) == np.sign(d.annot)) & (d.meas.abs() >= 0.08)).mean() * 100
    print(f"   ΔST ({len(d)} đoạn): r = {np.corrcoef(d.meas, d.annot)[0, 1]:.3f}, bias = {err.mean():+.3f} mV, "
          f"MAE = {err.abs().mean():.3f} mV, đúng chiều & ≥ 0.08 mV: {ok:.0f} %")

    print("== 3. European ST-T: phát hiện đoạn ST trên toàn bản ghi")
    agg = []
    for rec in S.edb_catalog().record:
        full, eps = S.load_edb(rec)
        ml = P.analyze_multilead(full.signal, full.fs, full.leads)
        det = S.detect_st_episodes(S.st_trend(ml))
        agg.append(S.episode_agreement(S.expert_episodes_df(eps, full.leads, full.fs), det))
    a = pd.DataFrame(agg)
    pp = np.nansum(a.pp * a.detected / 100) / a.detected.sum() * 100
    print(f"   {a.expert.sum()} đoạn chuyên gia, app phát hiện {a.detected.sum()}: "
          f"Se = {100 * a.hit.sum() / a.expert.sum():.0f} %, PP = {pp:.0f} %")

    print("== 4. PTB-XL: gợi ý vùng động mạch vành")
    expect = {"NORM": set(), "ANT_MI": {"ANT"}, "INF_MI": {"INF"}, "LAT_MI": {"LAT"},
              "ISC_ANT": {"ANT", "LAT"}, "ISC_INF": {"INF"}}
    res = []
    for _, s in S.ptbxl_catalog().iterrows():
        rec = S.load_ptbxl(s.filename_hr)
        out = C.analyze_12lead(rec.signal, rec.fs, rec.leads, sex="F" if s.sex == 1 else "M", age=s.age)
        terr = {f.code.split("_")[-1] for f in out["findings"]} & {"ANT", "INF", "LAT"}
        hit = bool(expect[s.group] & terr) if expect[s.group] else not out["findings"]
        res.append({"group": s.group, "hit": hit, "kinds": [f.code for f in out["findings"]]})
    r = pd.DataFrame(res)
    for g, x in r.groupby("group", sort=False):
        c = Counter(k for ks in x.kinds for k in ks)
        print(f"   {g:8s} n={len(x):2d}  khớp {100 * x.hit.mean():3.0f} %   {dict(c.most_common(4))}")


if __name__ == "__main__":
    main()
