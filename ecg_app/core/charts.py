"""Biểu đồ Altair cho app ECG."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

C_RAW = "#adb5bd"
C_FILT = "#1c7ed6"
C_CLEAN = "#2f9e44"
C_R = "#e03131"
C_V = "#f08c00"
C_P = "#7048e8"
LABEL_COLORS = alt.Scale(domain=["N", "V"], range=[C_R, C_V])


def _window(n, fs, start, length):
    a = int(max(start, 0) * fs)
    b = int(min(n, a + length * fs))
    return a, b


def ecg_chart(res, feats, start, length, show_raw=True, clean=None, height=320):
    fs, filt, raw = res["fs"], res["filtered"], res["raw"]
    a, b = _window(len(filt), fs, start, length)
    t = np.arange(a, b) / fs
    series = [pd.DataFrame({"t": t, "y": filt[a:b], "kind": "Sau lọc DWT"})]
    if show_raw:
        series.insert(0, pd.DataFrame({"t": t, "y": raw[a:b] - np.median(raw[a:b]), "kind": "Tín hiệu thô"}))
    if clean is not None:
        series.append(pd.DataFrame({"t": t, "y": clean[a:b] - np.median(clean), "kind": "Tín hiệu gốc (sạch)"}))
    df = pd.concat(series)
    domain = [k for k in ["Tín hiệu thô", "Sau lọc DWT", "Tín hiệu gốc (sạch)"] if k in df["kind"].unique()]
    colors = {"Tín hiệu thô": C_RAW, "Sau lọc DWT": C_FILT, "Tín hiệu gốc (sạch)": C_CLEAN}
    lines = alt.Chart(df).mark_line(strokeWidth=1.1).encode(
        x=alt.X("t:Q", title="Thời gian (s)", scale=alt.Scale(domain=[a / fs, b / fs])),
        y=alt.Y("y:Q", title="Biên độ (mV)"),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=domain, range=[colors[k] for k in domain]),
                        legend=alt.Legend(orient="top")),
    )
    layers = [lines]
    if len(feats):
        f = feats[(feats["sample"] >= a) & (feats["sample"] < b)].copy()
        if len(f):
            f["y"] = filt[f["sample"].to_numpy()]
            f["Loại nhịp"] = f.get("label", "N")
            layers.append(alt.Chart(f).mark_point(filled=True, size=55).encode(
                x="time_s:Q", y="y:Q",
                color=alt.Color("Loại nhịp:N", scale=LABEL_COLORS, legend=alt.Legend(orient="top")),
                tooltip=[alt.Tooltip("beat:Q", title="Nhịp"), alt.Tooltip("time_s:Q", title="t (s)", format=".2f"),
                         alt.Tooltip("rr_prev_s:Q", title="RR (s)", format=".3f"),
                         alt.Tooltip("qrs_width_s:Q", title="QRS (s)", format=".3f"),
                         alt.Tooltip("st_dev_mv:Q", title="ST (mV)", format="+.2f"),
                         alt.Tooltip("Loại nhịp:N")]))
    p = res["p_waves"]
    p = p[(p >= a) & (p < b)]
    if len(p):
        pdf = pd.DataFrame({"t": p / fs, "y": filt[p]})
        layers.append(alt.Chart(pdf).mark_point(shape="triangle-down", size=50, filled=True, opacity=1)
                      .encode(x="t:Q", y="y:Q", color=alt.value(C_P), fill=alt.value(C_P),
                              tooltip=[alt.Tooltip("t:Q", title="Sóng P (s)", format=".2f")]))
    return (alt.layer(*layers).resolve_scale(color="independent")
            .properties(height=height).interactive(bind_y=False))


def band_energy_chart(bands: pd.DataFrame):
    df = bands.copy()
    df["band"] = df.apply(lambda r: f"{r['level']} ({r['f_low']:.1f}-{r['f_high']:.1f} Hz)", axis=1)
    long = df.melt(id_vars=["band"], value_vars=["energy", "kept"], var_name="kind", value_name="E")
    long["kind"] = long["kind"].map({"energy": "Trước ngưỡng", "kept": "Sau ngưỡng"})
    order = df["band"].tolist()
    return alt.Chart(long).mark_bar().encode(
        y=alt.Y("band:N", sort=order, title="Mức phân rã"),
        x=alt.X("E:Q", title="Năng lượng hệ số", scale=alt.Scale(type="symlog")),
        yOffset="kind:N",
        color=alt.Color("kind:N", title=None, scale=alt.Scale(range=[C_RAW, C_FILT]), legend=alt.Legend(orient="top")),
        tooltip=["band", "kind", alt.Tooltip("E:Q", format=".2f")],
    ).properties(height=320)


def dwt_scalogram(coeffs, level, fs, n, bins=240):
    """|hệ số chi tiết| theo thời gian và mức - tương tự hình 2 của bài báo."""
    rows = []
    edges = np.linspace(0, n / fs, bins + 1)
    for i, d in enumerate(coeffs[1:]):
        j = level - i
        td = (np.arange(len(d)) + 0.5) * (n / fs) / len(d)
        idx = np.clip(np.digitize(td, edges) - 1, 0, bins - 1)
        agg = np.zeros(bins)
        np.maximum.at(agg, idx, np.abs(d))
        rows.append(pd.DataFrame({"t0": edges[:-1], "t1": edges[1:], "level": f"D{j}", "j": j, "v": agg}))
    df = pd.concat(rows)
    df["v"] = df["v"] / df.groupby("level")["v"].transform(lambda s: s.max() if s.max() > 0 else 1)
    return alt.Chart(df).mark_rect().encode(
        x=alt.X("t0:Q", title="Thời gian (s)"), x2="t1:Q",
        y=alt.Y("level:N", sort=alt.SortField("j", order="ascending"), title="Mức"),
        color=alt.Color("v:Q", title="|hệ số| chuẩn hóa", scale=alt.Scale(scheme="blues")),
        tooltip=["level", alt.Tooltip("t0:Q", title="t (s)", format=".2f"), alt.Tooltip("v:Q", format=".2f")],
    ).properties(height=260)


def hilbert_loop_chart(z, fs, start, length, height=380):
    a, b = _window(len(z), fs, start, length)
    seg = z[a:b]
    step = max(1, len(seg) // 2500)
    df = pd.DataFrame({"re": seg.real[::step], "im": seg.imag[::step], "i": np.arange(len(seg))[::step]})
    lim = float(np.max(np.abs(np.r_[df["re"], df["im"]]))) * 1.05 or 1
    path = alt.Chart(df).mark_line(strokeWidth=0.7, opacity=0.8, color=C_FILT).encode(
        x=alt.X("re:Q", title="Re{z} = x(t)  (mV)", scale=alt.Scale(domain=[-lim, lim])),
        y=alt.Y("im:Q", title="Im{z} = H{x}(t)  (mV)", scale=alt.Scale(domain=[-lim, lim])),
        order="i:Q")
    origin = alt.Chart(pd.DataFrame({"re": [0], "im": [0]})).mark_point(color=C_R, size=80, shape="cross", filled=True).encode(x="re:Q", y="im:Q")
    return (path + origin).properties(height=height)


def envelope_chart(res, start, length, height=260):
    fs = res["fs"]
    a, b = _window(len(res["filtered"]), fs, start, length)
    t = np.arange(a, b) / fs
    env = res["detector_env"][a:b]
    env = env / (np.max(res["detector_env"]) or 1)
    df = pd.concat([
        pd.DataFrame({"t": t, "y": res["filtered"][a:b], "kind": "ECG sau lọc"}),
        pd.DataFrame({"t": t, "y": res["hilbert"]["envelope"][a:b], "kind": "Đường bao Hilbert |z|"}),
        pd.DataFrame({"t": t, "y": env * np.max(np.abs(res["filtered"][a:b])), "kind": "Đường bao dò QRS (chuẩn hóa)"}),
    ])
    return alt.Chart(df).mark_line(strokeWidth=1.1).encode(
        x=alt.X("t:Q", title="Thời gian (s)"), y=alt.Y("y:Q", title="Biên độ"),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(range=[C_FILT, C_V, C_R]), legend=alt.Legend(orient="top")),
    ).properties(height=height).interactive(bind_y=False)


def inst_freq_chart(res, start, length, height=200):
    fs = res["fs"]
    a, b = _window(len(res["filtered"]), fs, start, length)
    f = res["hilbert"]["inst_freq"][a:b]
    f = pd.Series(f).rolling(int(0.04 * fs), center=True, min_periods=1).median().to_numpy()
    df = pd.DataFrame({"t": np.arange(a, b) / fs, "f": np.clip(f, -5, 60)})
    return alt.Chart(df).mark_line(strokeWidth=1, color=C_P).encode(
        x=alt.X("t:Q", title="Thời gian (s)"), y=alt.Y("f:Q", title="Tần số tức thời (Hz)"),
    ).properties(height=height)


def scree_chart(pca_res, k_show=15):
    k = min(k_show, len(pca_res["ratio"]))
    df = pd.DataFrame({"PC": np.arange(1, k + 1), "ratio": 100 * pca_res["ratio"][:k], "cum": 100 * pca_res["cum"][:k]})
    bars = alt.Chart(df).mark_bar(color=C_FILT).encode(
        x=alt.X("PC:O", title="Thành phần chính"), y=alt.Y("ratio:Q", title="Phương sai giải thích (%)"),
        tooltip=[alt.Tooltip("ratio:Q", format=".2f"), alt.Tooltip("cum:Q", format=".2f")])
    line = alt.Chart(df).mark_line(color=C_R, point=True).encode(x="PC:O", y="cum:Q")
    rule = alt.Chart(pd.DataFrame({"y": [95]})).mark_rule(strokeDash=[4, 4], color="#868e96").encode(y="y:Q")
    return (bars + line + rule).properties(height=280)


def pc_scatter(pca_res, feats):
    idx = pca_res["beat_index"]
    sc = pca_res["scores"]
    df = pd.DataFrame({"PC1": sc[:, 0], "PC2": sc[:, 1] if sc.shape[1] > 1 else 0.0,
                       "beat": feats.loc[idx, "beat"].to_numpy(),
                       "Loại nhịp": feats.loc[idx, "label"].to_numpy() if "label" in feats else "N",
                       "Ngoại lai PCA": np.where(feats.loc[idx, "pca_outlier"].to_numpy(), "Có", "Không")})
    return alt.Chart(df).mark_point(filled=True, size=60).encode(
        x="PC1:Q", y="PC2:Q", color=alt.Color("Loại nhịp:N", scale=LABEL_COLORS),
        shape=alt.Shape("Ngoại lai PCA:N", scale=alt.Scale(domain=["Không", "Có"], range=["circle", "diamond"])),
        tooltip=["beat", "Loại nhịp", "Ngoại lai PCA", alt.Tooltip("PC1:Q", format=".2f"), alt.Tooltip("PC2:Q", format=".2f")],
    ).properties(height=320).interactive()


def beats_overlay(X, pca_res, feats, fs, pre=0.25):
    idx = pca_res["beat_index"]
    t = np.arange(X.shape[1]) / fs - pre
    labels = feats.loc[idx, "label"].to_numpy() if "label" in feats else np.array(["N"] * len(idx))
    rows = [pd.DataFrame({"t": t, "y": X[i], "beat": int(idx[i]), "Loại nhịp": labels[i]}) for i in range(len(X))]
    df = pd.concat(rows)
    mean = pd.DataFrame({"t": t, "y": pca_res["mean"]})
    beats = alt.Chart(df).mark_line(strokeWidth=0.6, opacity=0.35).encode(
        x=alt.X("t:Q", title="Thời gian so với đỉnh R (s)"), y=alt.Y("y:Q", title="mV"),
        detail="beat:N", color=alt.Color("Loại nhịp:N", scale=LABEL_COLORS))
    avg = alt.Chart(mean).mark_line(color="black", strokeWidth=2).encode(x="t:Q", y="y:Q")
    return (beats + avg).properties(height=320)


def eigvec_chart(pca_res, fs, pre=0.25, n=3):
    vecs = pca_res["eigvecs"]
    t = np.arange(vecs.shape[0]) / fs - pre
    df = pd.concat([pd.DataFrame({"t": t, "v": vecs[:, i], "PC": f"PC{i + 1}"}) for i in range(min(n, vecs.shape[1]))])
    return alt.Chart(df).mark_line().encode(
        x=alt.X("t:Q", title="Thời gian so với đỉnh R (s)"), y=alt.Y("v:Q", title="Hệ số vector riêng"),
        color=alt.Color("PC:N", title=None, legend=alt.Legend(orient="top")),
    ).properties(height=260)


def tachogram(feats):
    df = feats.dropna(subset=["rr_prev_s"]).copy()
    df["HR"] = 60 / df["rr_prev_s"]
    return alt.Chart(df).mark_line(point=True, color=C_FILT).encode(
        x=alt.X("time_s:Q", title="Thời gian (s)"), y=alt.Y("rr_prev_s:Q", title="Khoảng RR (s)"),
        tooltip=["beat", alt.Tooltip("rr_prev_s:Q", format=".3f"), alt.Tooltip("HR:Q", title="bpm", format=".0f")],
    ).properties(height=260)


def poincare(feats):
    df = feats.dropna(subset=["rr_prev_s", "rr_next_s"])
    lim = [0, float(max(df["rr_prev_s"].max(), df["rr_next_s"].max()) * 1.1)] if len(df) else [0, 2]
    pts = alt.Chart(df).mark_point(filled=True, size=55).encode(
        x=alt.X("rr_prev_s:Q", title="RRₙ (s)", scale=alt.Scale(domain=lim)),
        y=alt.Y("rr_next_s:Q", title="RRₙ₊₁ (s)", scale=alt.Scale(domain=lim)),
        color=alt.Color("label:N", title="Loại nhịp", scale=LABEL_COLORS), tooltip=["beat"])
    diag = alt.Chart(pd.DataFrame({"a": lim, "b": lim})).mark_line(strokeDash=[4, 4], color="#868e96").encode(x="a:Q", y="b:Q")
    return (diag + pts).properties(height=300)


def psd_chart(f, pxx):
    m = (f > 0.3) & (f <= 40)
    df = pd.DataFrame({"f": f[m], "p": pxx[m]})
    return alt.Chart(df).mark_area(color=C_FILT, opacity=0.5, line=True).encode(
        x=alt.X("f:Q", title="Tần số (Hz)"), y=alt.Y("p:Q", title="PSD (mV²/Hz)"),
    ).properties(height=220)


def paper_fnfp_chart(df):
    long = df.melt(id_vars=["record"], value_vars=["fn", "fp"], var_name="kind", value_name="n")
    long["kind"] = long["kind"].str.upper()
    return alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("record:O", title="Bản ghi MIT-BIH"), y=alt.Y("n:Q", title="Số nhịp"),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(range=[C_FILT, C_R]), legend=alt.Legend(orient="top")),
    ).properties(height=260)


# ----------------------------------------------------------------------------- phân tích từng bước
C_OK = "#2f9e44"
C_GRAY = "#868e96"
RR_KIND = alt.Scale(domain=["Bình thường", "Đến sớm", "Ngưng / kéo dài"], range=[C_GRAY, C_V, C_R])


def _rr_kind(rr, thr):
    if rr > thr["pause"]:
        return "Ngưng / kéo dài"
    if rr < thr["premature"]:
        return "Đến sớm"
    return "Bình thường"


def rpeak_chart(res, feats, thr, start, length, height=360):
    """ECG sau lọc + đường bao dò QRS + đỉnh R đánh số + khoảng RR (ms) giữa các đỉnh."""
    fs, filt = res["fs"], res["filtered"]
    a, b = _window(len(filt), fs, start, length)
    t = np.arange(a, b) / fs
    seg = filt[a:b]
    amp = float(np.max(np.abs(seg))) if len(seg) else 1.0
    env = res["detector_env"][a:b]
    env = env / (np.max(res["detector_env"]) or 1) * amp * 0.9
    xs = alt.X("t:Q", title="Thời gian (s)", scale=alt.Scale(domain=[a / fs, b / fs]))
    sig = pd.concat([pd.DataFrame({"t": t, "y": seg, "kind": "ECG sau lọc DWT"}),
                     pd.DataFrame({"t": t, "y": env, "kind": "Đường bao Hilbert dò QRS"})])
    layers = [alt.Chart(sig).mark_line(strokeWidth=1.1).encode(
        x=xs, y=alt.Y("y:Q", title="Biên độ (mV)"),
        color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["ECG sau lọc DWT", "Đường bao Hilbert dò QRS"], range=[C_FILT, "#ffc078"])))]
    f = feats[(feats["sample"] >= a) & (feats["sample"] < b)].copy() if len(feats) else feats
    if len(f):
        f["y"] = filt[f["sample"].to_numpy()]
        f["Loại nhịp"] = f["label"]
        f["txt"] = "R" + f["beat"].astype(str)
        top = float(f["y"].max()) + 0.35 * amp
        # khoảng RR giữa 2 đỉnh liên tiếp trong cửa sổ
        rows = []
        tt, yy = f["time_s"].to_numpy(), f["rr_prev_s"].to_numpy()
        for i in range(1, len(f)):
            rows.append({"t0": tt[i - 1], "t1": tt[i], "tm": (tt[i - 1] + tt[i]) / 2, "y": top,
                         "rr": yy[i], "lab": f"{1000 * yy[i]:.0f} ms", "Khoảng RR": _rr_kind(yy[i], thr)})
        if rows:
            rr_df = pd.DataFrame(rows)
            shade = rr_df[rr_df["Khoảng RR"] != "Bình thường"]
            if len(shade):
                layers.insert(0, alt.Chart(shade).mark_rect(opacity=0.10).encode(
                    x="t0:Q", x2="t1:Q", color=alt.Color("Khoảng RR:N", scale=RR_KIND, legend=None)))
            layers.append(alt.Chart(rr_df).mark_rule(strokeWidth=2).encode(
                x="t0:Q", x2="t1:Q", y="y:Q",
                color=alt.Color("Khoảng RR:N", scale=RR_KIND, legend=alt.Legend(orient="top")),
                tooltip=[alt.Tooltip("rr:Q", title="RR (s)", format=".3f"), "Khoảng RR"]))
            layers.append(alt.Chart(rr_df).mark_text(dy=-8, fontSize=10).encode(
                x="tm:Q", y="y:Q", text="lab:N", color=alt.Color("Khoảng RR:N", scale=RR_KIND, legend=None)))
        tip = [alt.Tooltip("beat:Q", title="Nhịp"), alt.Tooltip("time_s:Q", title="t (s)", format=".2f"),
               alt.Tooltip("r_amp_mv:Q", title="Biên độ R (mV)", format=".2f"),
               alt.Tooltip("rr_prev_s:Q", title="RR trước (s)", format=".3f"),
               alt.Tooltip("qrs_width_s:Q", title="QRS (s)", format=".3f"),
               alt.Tooltip("st_dev_mv:Q", title="ST (mV)", format="+.2f"), alt.Tooltip("has_p:N", title="Có P"),
               alt.Tooltip("Loại nhịp:N")]
        layers.append(alt.Chart(f).mark_point(filled=True, size=70, opacity=1).encode(
            x="time_s:Q", y="y:Q", tooltip=tip,
            color=alt.Color("Loại nhịp:N", scale=LABEL_COLORS, legend=alt.Legend(orient="top"))))
        layers.append(alt.Chart(f).mark_text(dy=-11, fontSize=10, fontWeight="bold").encode(
            x="time_s:Q", y="y:Q", text="txt:N", color=alt.Color("Loại nhịp:N", scale=LABEL_COLORS, legend=None)))
    p = res["p_waves"]
    p = p[(p >= a) & (p < b)]
    if len(p):
        layers.append(alt.Chart(pd.DataFrame({"t": p / fs, "y": filt[p]})).mark_point(
            shape="triangle-down", size=45, filled=True, opacity=1).encode(
            x="t:Q", y="y:Q", color=alt.value(C_P), fill=alt.value(C_P),
            tooltip=[alt.Tooltip("t:Q", title="Sóng P (s)", format=".2f")]))
    return (alt.layer(*layers).resolve_scale(color="independent")
            .properties(height=height).interactive(bind_y=False))


def _hline(y, label, color):
    d = pd.DataFrame({"y": [y], "lab": [label]})
    rule = alt.Chart(d).mark_rule(color=color, strokeDash=[5, 4]).encode(y="y:Q")
    txt = alt.Chart(d).mark_text(color=color, align="left", dx=4, dy=-6, fontSize=10).encode(
        y="y:Q", x=alt.value(0), text="lab:N")
    return [rule, txt]


def _rules(rules):
    """Các đường ngưỡng của luật, chú thích bằng legend (không đè lên điểm dữ liệu)."""
    d = pd.DataFrame([{"y": y, "Ngưỡng của luật": lab} for y, lab, _ in rules])
    return alt.Chart(d).mark_rule(strokeDash=[5, 4], strokeWidth=1.5).encode(
        y="y:Q", color=alt.Color("Ngưỡng của luật:N", legend=alt.Legend(orient="bottom", direction="horizontal", title=None),
                                 scale=alt.Scale(domain=[r[1] for r in rules], range=[r[2] for r in rules])))


def _empty():
    return alt.Chart(pd.DataFrame({"x": [0]})).mark_text(text="Không đủ dữ liệu")


def rr_rule_chart(feats, thr, height=300):
    """Khoảng RR từng nhịp với ngưỡng đến sớm / ngưng xoang dùng trong luật."""
    df = feats.dropna(subset=["rr_prev_s"]).copy()
    if df.empty:
        return _empty()
    df["Khoảng RR"] = [_rr_kind(v, thr) for v in df["rr_prev_s"]]
    base = alt.Chart(df).encode(x=alt.X("time_s:Q", title="Thời gian (s)"))
    line = base.mark_line(color="#ced4da").encode(
        y=alt.Y("rr_prev_s:Q", title="Khoảng RR (s)", scale=alt.Scale(zero=False)))
    pts = base.mark_point(filled=True, size=50, opacity=1).encode(
        y="rr_prev_s:Q", color=alt.Color("Khoảng RR:N", scale=RR_KIND, legend=alt.Legend(orient="top", title=None)),
        tooltip=["beat", alt.Tooltip("rr_prev_s:Q", title="RR (s)", format=".3f"), "Khoảng RR", "label"])
    rules = [(thr["median"], f"Trung vị {thr['median']:.2f} s", C_GRAY),
             (thr["premature"], f"Đến sớm < {thr['premature']:.2f} s", C_V)]
    if df["rr_prev_s"].max() > 0.75 * thr["pause"]:
        rules.append((thr["pause"], f"Ngưng > {thr['pause']:.2f} s", C_R))
    return alt.layer(line, _rules(rules), pts).resolve_scale(color="independent").properties(height=height)


def hr_band_chart(feats, height=300):
    """Nhịp tim tức thời từng nhịp so với vùng bình thường 60-100 bpm."""
    df = feats.dropna(subset=["rr_prev_s"]).copy()
    if df.empty:
        return _empty()
    df["HR"] = 60 / df["rr_prev_s"]
    band = alt.Chart(pd.DataFrame({"y0": [60], "y1": [100]})).mark_rect(color=C_OK, opacity=0.10).encode(
        y="y0:Q", y2="y1:Q")
    line = alt.Chart(df).mark_line(point=True, color=C_FILT).encode(
        x=alt.X("time_s:Q", title="Thời gian (s)"),
        y=alt.Y("HR:Q", title="Nhịp tim tức thời (bpm)", scale=alt.Scale(zero=False)),
        tooltip=["beat", alt.Tooltip("HR:Q", title="bpm", format=".0f")])
    return alt.layer(band, line, *_hline(60, "60 bpm", C_OK), *_hline(100, "100 bpm", C_OK)).properties(height=height)


def beat_metric_chart(feats, col, title, scale=1.0, fmt=".0f", rules=(), band=None, height=240):
    """Một đặc trưng hình thái theo từng nhịp (QRS, ST...) với ngưỡng của luật."""
    df = feats.dropna(subset=[col]).copy()
    if df.empty:
        return _empty()
    df["v"] = df[col] * scale
    layers = []
    if band is not None:
        layers.append(alt.Chart(pd.DataFrame({"y0": [band[0]], "y1": [band[1]]})).mark_rect(
            color=C_OK, opacity=0.10).encode(y="y0:Q", y2="y1:Q"))
    layers.append(alt.Chart(df).mark_line(color="#ced4da").encode(
        x=alt.X("time_s:Q", title="Thời gian (s)"), y=alt.Y("v:Q", title=title, scale=alt.Scale(zero=False))))
    layers.append(alt.Chart(df).mark_point(filled=True, size=45, opacity=1).encode(
        x="time_s:Q", y="v:Q", color=alt.Color("label:N", title=None, scale=LABEL_COLORS,
                                                legend=alt.Legend(orient="top", direction="horizontal",
                                                                  labelExpr="datum.label == 'V' ? 'Nhịp V (PVC)' : 'Nhịp N'")),
        tooltip=["beat", alt.Tooltip("v:Q", title=title, format=fmt), "label"]))
    if rules:
        layers.append(_rules(rules))
    return alt.layer(*layers).resolve_scale(color="independent").properties(height=height)


def median_beat_chart(res, feats, height=380, pre=0.25):
    """Nhịp trung vị (các nhịp N) với các vùng đo: sóng P, đường đẳng điện, QRS, ST, T."""
    X, bp = res["beat_matrix"], res["beat_pca"]
    if bp is None or len(X) == 0:
        return None
    idx = bp["beat_index"]
    lab = feats.loc[idx, "label"].to_numpy()
    rows = X[lab == "N"] if (lab == "N").sum() >= 3 else X
    fs = res["fs"]
    t = np.arange(X.shape[1]) / fs - pre
    med = np.median(rows, axis=0)
    normal = feats[feats["label"] == "N"] if (feats["label"] == "N").any() else feats
    qrs = float(np.nanmedian(normal["qrs_width_s"])) if normal["qrs_width_s"].notna().any() else 0.1
    pr = float(np.nanmedian(normal["pr_s"])) if normal["pr_s"].notna().any() else np.nan
    med_of = lambda c, d: float(np.nanmedian(normal[c])) if c in normal and normal[c].notna().any() else d  # noqa: E731
    j_s, st_s = med_of("j_offset_s", 0.04), med_of("st_point_s", 0.10)
    regs = [("Đẳng điện (đoạn PR phẳng nhất)", -0.12, -0.04, "#495057"),
            (f"QRS ≈ {1000 * qrs:.0f} ms (đến điểm J)", j_s - qrs, j_s, C_V),
            (f"ST tại J+{1000 * (st_s - j_s):.0f} ms", st_s - 0.006, st_s + 0.006, C_R),
            ("Sóng T", 0.15, 0.42, C_OK)]
    if not np.isnan(pr):
        regs.insert(0, (f"Sóng P (PR ≈ {1000 * pr:.0f} ms)", -pr - 0.04, -pr + 0.04, C_P))
    else:
        regs.insert(0, ("Vùng tìm P (không thấy P)", -0.25, -0.11, C_P))
    reg = pd.DataFrame([{"Vùng đo": nm, "x0": max(x0, -pre), "x1": x1} for nm, x0, x1, _ in regs])
    rect = alt.Chart(reg).mark_rect(opacity=0.16).encode(
        x="x0:Q", x2="x1:Q",
        color=alt.Color("Vùng đo:N", scale=alt.Scale(domain=[r[0] for r in regs], range=[r[3] for r in regs]),
                        legend=alt.Legend(orient="bottom", columns=3, title=None)))
    line = alt.Chart(pd.DataFrame({"t": t, "y": med})).mark_line(color="black", strokeWidth=2).encode(
        x=alt.X("t:Q", title="Thời gian so với đỉnh R (s)"), y=alt.Y("y:Q", title="mV"),
        tooltip=[alt.Tooltip("t:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f")])
    r0 = alt.Chart(pd.DataFrame({"t": [0.0], "y": [float(med[int(pre * fs)])], "lab": ["R"]}))
    rmark = r0.mark_point(color=C_R, filled=True, size=80).encode(x="t:Q", y="y:Q") + \
        r0.mark_text(dy=-12, color=C_R, fontWeight="bold").encode(x="t:Q", y="y:Q", text="lab:N")
    return alt.layer(rect, line, rmark).properties(height=height)


def criteria_score_chart(checks):
    """Tỉ lệ tiêu chí thỏa cho từng nhóm bệnh; tô đỏ nhóm bị kích hoạt cảnh báo."""
    rows = []
    for c in checks:
        sign = [x for x in c.criteria if not x.excl] or c.criteria
        rows.append({"Nhóm": c.name, "score": 100 * c.score, "Thỏa": f"{sum(x.met for x in sign)}/{len(sign)} dấu hiệu",
                     "Kết quả": ("Bình thường" if c.code == "NSR" else "Có cảnh báo") if c.triggered else "Không kích hoạt"})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(y=alt.Y("Nhóm:N", sort=df["Nhóm"].tolist(), title=None,
                                        axis=alt.Axis(labelLimit=320, labelOverlap=False)))
    bars = base.mark_bar().encode(
        x=alt.X("score:Q", title="Tỉ lệ dấu hiệu thỏa (%)", scale=alt.Scale(domain=[0, 125]),
                axis=alt.Axis(values=[0, 25, 50, 75, 100])),
        color=alt.Color("Kết quả:N", scale=alt.Scale(domain=["Có cảnh báo", "Bình thường", "Không kích hoạt"],
                                                       range=[C_R, C_OK, "#ced4da"]),
                        legend=alt.Legend(orient="top", title=None, direction="horizontal")),
        tooltip=["Nhóm", "Thỏa", "Kết quả"])
    txt = base.mark_text(align="left", dx=4, fontSize=11).encode(x="score:Q", text="Thỏa:N")
    return (bars + txt).properties(height=30 * len(df) + 80)


# ----------------------------------------------------------------------------- ST & động mạch vành
C_STD = "#1971c2"
STATUS_SCALE = alt.Scale(domain=["ST chênh lên", "ST chênh xuống / T âm", "Sóng Q bệnh lý", "Không đạt ngưỡng"],
                         range=[C_R, C_STD, C_V, "#495057"])


def lead_status(row) -> str:
    if row["STE"]:
        return "ST chênh lên"
    if row["STD"] or row["TWI"]:
        return "ST chênh xuống / T âm"
    if row["Q"]:
        return "Sóng Q bệnh lý"
    return "Không đạt ngưỡng"


def twelve_lead_chart(ml, tab, columns=4, cell_w=170, cell_h=120):
    """Nhịp trung vị từng chuyển đạo (đã trừ đẳng điện), vạch J và điểm đo ST; màu theo kết luận chuyển đạo."""
    from .coronary import norm_lead
    fs, pre = ml["fs"], ml["median_pre_s"]
    status = {r["lead"]: lead_status(r) for _, r in tab.iterrows()}
    rows = []
    for raw in ml["leads"]:
        L = norm_lead(raw)
        d = ml["per_lead"][raw]
        mb = d["median_beat"]
        if not np.all(np.isfinite(mb)):
            continue
        f = d["features"]
        med = lambda c, dflt: float(np.nanmedian(f[c])) if f[c].notna().any() else dflt  # noqa: E731
        iso = med("iso_mv", 0.0)
        t = np.arange(len(mb)) / fs - pre
        keep = (t >= -0.25) & (t <= 0.5)
        step = max(1, int(fs // 250))
        rows.append(pd.DataFrame({"lead": L, "t": t[keep][::step], "y": (mb - iso)[keep][::step], "kind": "beat",
                                  "Kết luận": status.get(L, "Không đạt ngưỡng")}))
        rows.append(pd.DataFrame({"lead": L, "t": [med("j_offset_s", 0.04), med("st_point_s", 0.10)], "y": 0.0,
                                  "kind": ["Điểm J", "Điểm đo ST"], "Kết luận": status.get(L, "")}))
    df = pd.concat(rows, ignore_index=True)
    order = [x for x in tab["lead"]]
    base = alt.Chart(df)
    line = base.transform_filter("datum.kind == 'beat'").mark_line(strokeWidth=1.6).encode(
        x=alt.X("t:Q", title="s so với R", scale=alt.Scale(domain=[-0.25, 0.5])),
        y=alt.Y("y:Q", title="mV"),
        color=alt.Color("Kết luận:N", scale=STATUS_SCALE, legend=alt.Legend(orient="top", title=None)),
        tooltip=["lead", alt.Tooltip("t:Q", format=".3f"), alt.Tooltip("y:Q", format="+.2f")])
    zero = base.transform_filter("datum.kind == 'beat'").mark_rule(color="#adb5bd", strokeDash=[2, 2]).encode(
        y=alt.datum(0))
    marks = base.transform_filter("datum.kind != 'beat'").mark_rule(strokeWidth=1).encode(
        x="t:Q", strokeDash=alt.StrokeDash("kind:N", legend=alt.Legend(orient="top", title=None),
                                            scale=alt.Scale(domain=["Điểm J", "Điểm đo ST"], range=[[1, 0], [4, 3]])),
        tooltip=["kind", alt.Tooltip("t:Q", format=".3f")])
    return alt.layer(zero, line, marks).properties(width=cell_w, height=cell_h).facet(
        facet=alt.Facet("lead:N", sort=order, title=None, header=alt.Header(labelFontWeight="bold", labelFontSize=13)),
        columns=columns).resolve_scale(y="shared")


def st_lead_bar_chart(tab, height=300):
    """ST tại J (để xét chênh lên) và tại J+60 (để xét chênh xuống) từng chuyển đạo với ngưỡng."""
    df = tab.copy()
    df["Kết luận"] = df.apply(lead_status, axis=1)
    order = df["lead"].tolist()
    long = pd.concat([
        df.assign(**{"Phép đo": "ST tại J", "v": df["st_j_mv"]}),
        df.assign(**{"Phép đo": "ST tại J+60", "v": df["st60_mv"]}),
    ])
    bars = alt.Chart(long).mark_bar().encode(
        x=alt.X("lead:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Phép đo:N", sort=["ST tại J", "ST tại J+60"]),
        y=alt.Y("v:Q", title="Lệch ST (mV)"),
        color=alt.Color("Kết luận:N", scale=STATUS_SCALE,
                        legend=alt.Legend(orient="top", title=None, columns=2, labelLimit=220)),
        opacity=alt.Opacity("Phép đo:N", scale=alt.Scale(domain=["ST tại J", "ST tại J+60"], range=[1.0, 0.45]),
                            legend=None),
        tooltip=["lead", "Phép đo", alt.Tooltip("v:Q", format="+.3f", title="mV"), "Kết luận"])
    thr = alt.Chart(df).mark_tick(color=C_R, thickness=2, size=22).encode(
        x=alt.X("lead:N", sort=order), y="ste_thr_mv:Q",
        tooltip=["lead", alt.Tooltip("ste_thr_mv:Q", title="Ngưỡng ST chênh lên (mV)", format=".2f")])
    rules = _rules([(0.0, "Đẳng điện", "#868e96"), (-0.05, "Ngưỡng ST chênh xuống −0.05 mV", C_STD)])
    return alt.layer(bars, thr, rules).resolve_scale(color="independent").properties(height=height)


def st_trend_chart(trend, expert, detected, height=170, width=820):
    """ΔST (làm trơn 30 s) theo thời gian cho từng chuyển đạo, kèm đoạn ST của chuyên gia và của app."""
    tr = trend.dropna(subset=["d_st_smooth"]).copy()
    tr = tr.iloc[:: max(1, len(tr) // 6000)]
    tr["phút"] = tr["time_s"] / 60
    ep = pd.concat([expert.assign(nguồn="Chuyên gia (EDB)", y0=0.55, y1=0.75),
                    detected.assign(nguồn="App tự phát hiện", y0=-0.75, y1=-0.55)], ignore_index=True)
    ep["a"], ep["b"] = ep["start_s"] / 60, ep["end_s"] / 60
    ep["mô tả"] = ep["dir"].map({"+": "chênh lên", "-": "chênh xuống"})
    charts = []
    for lead in trend["lead"].unique():
        t = tr[tr["lead"] == lead]
        e = ep[ep["lead"] == lead]
        band = alt.Chart(pd.DataFrame({"y0": [-0.1], "y1": [0.1]})).mark_rect(color=C_CLEAN, opacity=0.08).encode(
            y="y0:Q", y2="y1:Q")
        line = alt.Chart(t).mark_line(color="#343a40", strokeWidth=1).encode(
            x=alt.X("phút:Q", title="Thời gian (phút)"),
            y=alt.Y("d_st_smooth:Q", title=f"ΔST {lead} (mV)", scale=alt.Scale(domain=[-0.8, 0.8], clamp=True)),
            tooltip=[alt.Tooltip("phút:Q", format=".1f"), alt.Tooltip("d_st_smooth:Q", format="+.2f", title="ΔST")])
        rect = alt.Chart(e).mark_rect(opacity=0.85).encode(
            x="a:Q", x2="b:Q", y="y0:Q", y2="y1:Q",
            color=alt.Color("nguồn:N", title=None, scale=alt.Scale(domain=["Chuyên gia (EDB)", "App tự phát hiện"],
                                                                   range=[C_V, C_STD]),
                            legend=alt.Legend(orient="top")),
            tooltip=["nguồn", "mô tả", alt.Tooltip("a:Q", format=".1f", title="từ phút"),
                     alt.Tooltip("b:Q", format=".1f", title="đến phút"), alt.Tooltip("peak_mv:Q", format="+.2f", title="cực đại (mV)")])
        charts.append(alt.layer(band, line, rect).properties(height=height, width=width))
    return alt.vconcat(*charts).resolve_scale(color="shared")


def beat_compare_chart(beats: dict, fs, pre, height=260):
    """So sánh nhịp trung vị giữa các thời điểm (vd. tham chiếu vs cực đại đoạn ST)."""
    rows = []
    for name, mb in beats.items():
        if mb is None or not np.all(np.isfinite(mb)):
            continue
        t = np.arange(len(mb)) / fs - pre
        keep = (t >= -0.25) & (t <= 0.5)
        rows.append(pd.DataFrame({"t": t[keep], "y": mb[keep], "Thời điểm": name}))
    if not rows:
        return None
    df = pd.concat(rows)
    names = list(dict.fromkeys(df["Thời điểm"]))
    return alt.Chart(df).mark_line(strokeWidth=1.6).encode(
        x=alt.X("t:Q", title="Thời gian so với R (s)"), y=alt.Y("y:Q", title="mV (đã trừ đẳng điện)"),
        color=alt.Color("Thời điểm:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=names, range=["#868e96", C_R, C_STD][:len(names)])),
        tooltip=["Thời điểm", alt.Tooltip("t:Q", format=".3f"), alt.Tooltip("y:Q", format="+.2f")]).properties(height=height)
