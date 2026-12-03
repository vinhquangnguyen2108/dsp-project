"""Biểu đồ Altair dùng chung cho app.

Quy ước màu (cố định theo thực thể, không đổi theo thứ hạng):
- 6 nhóm đặc trưng A-F: 6 ô màu đầu của bảng phân loại; "Tất cả" = xám đậm.
- 4 lớp nhịp N/S/V/F: xanh / cam / ngọc / đỏ.
- Độ lớn (F1, độ nhạy...): một tông xanh từ nhạt đến đậm.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from . import features as F

GROUP_COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100", "E": "#e87ba4", "F": "#008300",
                "Tất cả": "#52514e"}
CLASS_COLORS = {"N": "#2a78d6", "S": "#eb6834", "V": "#1baf7a", "F": "#e34948"}
SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


def group_label(g: str) -> str:
    return "Tất cả" if g == "Tất cả" else f"{g} · {F.GROUPS[g]['name']}"


def _gscale(keys):
    keys = list(keys)
    return alt.Scale(domain=[group_label(k) for k in keys], range=[GROUP_COLORS[k] for k in keys])


def _cscale(classes):
    return alt.Scale(domain=list(classes), range=[CLASS_COLORS[c] for c in classes])


# ----------------------------------------------------------------------------- tín hiệu
def signal_chart(t, series: dict, height=260, colors=None, peaks: dict | None = None, y_title="mV"):
    """series: {tên: mảng}; peaks: {tên: (t_peaks, y_peaks)} vẽ thành điểm."""
    names = list(series)
    colors = colors or ["#c3c2b7", "#2a78d6", "#eb6834", "#1baf7a"][: len(names)]
    df = pd.concat([pd.DataFrame({"t": t, "y": np.asarray(v, float), "Kênh": k}) for k, v in series.items()])
    sc = alt.Scale(domain=names, range=colors)
    base = alt.Chart(df).mark_line(strokeWidth=1.5).encode(
        x=alt.X("t:Q", title="Thời gian (s)"), y=alt.Y("y:Q", title=y_title),
        color=alt.Color("Kênh:N", scale=sc, legend=alt.Legend(orient="top", title=None, labelLimit=400)),
        tooltip=[alt.Tooltip("t:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f"), "Kênh"])
    layers = [base]
    if peaks:
        pk = pd.concat([pd.DataFrame({"t": tp, "y": yp, "Đánh dấu": k}) for k, (tp, yp) in peaks.items()])
        shapes = ["circle", "triangle-down", "cross", "square"][: len(peaks)]
        layers.append(alt.Chart(pk).mark_point(size=70, filled=False, strokeWidth=2, color=INK).encode(
            x="t:Q", y="y:Q", shape=alt.Shape("Đánh dấu:N", scale=alt.Scale(domain=list(peaks), range=shapes),
                                               legend=alt.Legend(orient="top", title=None)),
            tooltip=["Đánh dấu", alt.Tooltip("t:Q", format=".3f")]))
    return alt.layer(*layers).properties(height=height)


def band_energy_chart(bands: pd.DataFrame):
    df = bands.copy()
    df["Dải"] = df.apply(lambda r: f"{r['Mức']}  {r['f thấp (Hz)']:.1f}-{r['f cao (Hz)']:.1f} Hz", axis=1)
    long = pd.concat([
        pd.DataFrame({"Dải": df["Dải"], "Năng lượng": df["Năng lượng"], "Loại": "Trước ngưỡng"}),
        pd.DataFrame({"Dải": df["Dải"], "Năng lượng": df["Giữ lại"], "Loại": "Sau ngưỡng"})])
    return alt.Chart(long).mark_bar(cornerRadiusEnd=4, height=9).encode(
        y=alt.Y("Dải:N", sort=list(df["Dải"]), title=None),
        x=alt.X("Năng lượng:Q", scale=alt.Scale(type="symlog"), title="Năng lượng hệ số (thang symlog)"),
        yOffset="Loại:N",
        color=alt.Color("Loại:N", scale=alt.Scale(domain=["Trước ngưỡng", "Sau ngưỡng"], range=["#86b6ef", "#104281"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Dải", "Loại", alt.Tooltip("Năng lượng:Q", format=".3g")]).properties(height=300)


def hilbert_loop_chart(loops: dict, height=340):
    """loops: {tên: mảng phức z của một nhịp}. Gốc tọa độ đánh dấu bằng dấu +."""
    names = list(loops)
    cols = [CLASS_COLORS.get(n.split()[0], "#2a78d6") for n in names]
    df = pd.concat([pd.DataFrame({"Re": z.real, "Im": z.imag, "i": np.arange(len(z)), "Nhịp": k})
                    for k, z in loops.items()])
    line = alt.Chart(df).mark_line(strokeWidth=2).encode(
        x=alt.X("Re:Q", title="Re z (mV)"), y=alt.Y("Im:Q", title="Im z = H{x} (mV)"), order="i:Q",
        color=alt.Color("Nhịp:N", scale=alt.Scale(domain=names, range=cols), legend=alt.Legend(orient="top", title=None)))
    origin = alt.Chart(pd.DataFrame({"Re": [0], "Im": [0]})).mark_point(shape="cross", size=200, color=INK,
                                                                          strokeWidth=2).encode(x="Re:Q", y="Im:Q")
    return (line + origin).properties(height=height, width=height)


def scree_chart(scree: pd.DataFrame, k_show=25, var_keep=0.95):
    d = scree.head(k_show).copy()
    d["Tích lũy (%)"] = 100 * d["cum"]
    d["Riêng (%)"] = 100 * d["ratio"]
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4, color="#86b6ef").encode(
        x=alt.X("pc:O", title="Thành phần chính"), y=alt.Y("Riêng (%):Q", title="% phương sai"),
        tooltip=["pc", alt.Tooltip("Riêng (%):Q", format=".2f"), alt.Tooltip("Tích lũy (%):Q", format=".2f")])
    line = alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=60), color="#104281", strokeWidth=2).encode(
        x="pc:O", y="Tích lũy (%):Q")
    rule = alt.Chart(pd.DataFrame({"y": [100 * var_keep]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(y="y:Q")
    return (bars + line + rule).properties(height=280)


def waveform_chart(t, curves: dict, height=260, colors=None, y_title="mV"):
    names = list(curves)
    colors = colors or [CLASS_COLORS.get(n.split()[0], "#2a78d6") for n in names]
    df = pd.concat([pd.DataFrame({"t": t, "y": v, "Đường": k}) for k, v in curves.items()])
    return alt.Chart(df).mark_line(strokeWidth=2).encode(
        x=alt.X("t:Q", title="Thời gian so với R (s)"), y=alt.Y("y:Q", title=y_title),
        color=alt.Color("Đường:N", scale=alt.Scale(domain=names, range=colors),
                        legend=alt.Legend(orient="top", title=None, labelLimit=400)),
        tooltip=["Đường", alt.Tooltip("t:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f")]).properties(height=height)


# ----------------------------------------------------------------------------- đặc trưng
def feature_box(df: pd.DataFrame, col: str, classes, height=260):
    d = df[df["aami"].isin(classes)][["aami", col]].copy()
    lo, hi = d[col].quantile([0.005, 0.995])
    d[col] = d[col].clip(lo, hi)
    return alt.Chart(d).mark_boxplot(size=36, extent=1.5, outliers=False, median={"color": "white"}).encode(
        x=alt.X("aami:N", sort=list(classes), title="Lớp", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{col}:Q", title=F.FEATURE_LABELS.get(col, col)),
        color=alt.Color("aami:N", scale=_cscale(classes), legend=None)).properties(height=height)


def fisher_chart(fisher: pd.DataFrame, top=20):
    d = fisher.head(top).copy()
    d["Nhóm"] = d["group"].map(group_label)
    d["Đặc trưng"] = d["feature"].map(lambda c: F.FEATURE_LABELS.get(c, c))
    return alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=16).encode(
        y=alt.Y("Đặc trưng:N", sort=None, title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        x=alt.X("fisher:Q", title="Điểm Fisher"),
        color=alt.Color("Nhóm:N", scale=_gscale("ABCDF"), legend=alt.Legend(orient="top", title=None, columns=5)),
        tooltip=["Đặc trưng", "Nhóm", alt.Tooltip("fisher:Q", format=".3f")]).properties(height=26 * len(d))


# ----------------------------------------------------------------------------- kết quả
def f1_heatmap(df: pd.DataFrame, row="Nhóm", col="classifier", value="macro_f1", title="F1 vĩ mô (%)",
               row_sort=None, col_sort=None, height=None):
    base = alt.Chart(df).encode(
        x=alt.X(f"{col}:N", sort=col_sort, title=None, axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y(f"{row}:N", sort=row_sort, title=None))
    rect = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color(f"{value}:Q", scale=alt.Scale(range=SEQ), title=title),
        tooltip=[row, col, alt.Tooltip(f"{value}:Q", format=".1f", title=title)])
    text = base.mark_text(fontSize=13).encode(
        text=alt.Text(f"{value}:Q", format=".1f"),
        color=alt.condition(f"datum['{value}'] > {df[value].quantile(0.55) if len(df) else 0}",
                            alt.value("white"), alt.value(INK)))
    n = df[row].nunique()
    return (rect + text).properties(height=height or 34 * n)


def group_bar(df: pd.DataFrame, value: str, x_title: str, err: str | None = None, sort="-x"):
    """df có cột 'group' (A..F hoặc 'Tất cả')."""
    d = df.copy()
    d["Nhóm"] = d["group"].map(group_label)
    keys = [g for g in GROUP_COLORS if g in set(d["group"])]
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=18).encode(
        y=alt.Y("Nhóm:N", sort=sort if sort else None, title=None), x=alt.X(f"{value}:Q", title=x_title),
        color=alt.Color("Nhóm:N", scale=_gscale(keys), legend=None),
        tooltip=["Nhóm", alt.Tooltip(f"{value}:Q", format=".2f")])
    txt = bars.mark_text(align="left", dx=4, color=INK).encode(text=alt.Text(f"{value}:Q", format=".1f"))
    layers = [bars, txt]
    if err:
        d["lo"], d["hi"] = d[value] - d[err], d[value] + d[err]
        layers.append(alt.Chart(d).mark_rule(color=INK).encode(y=alt.Y("Nhóm:N", sort=sort), x="lo:Q", x2="hi:Q"))
    return alt.layer(*layers).properties(height=34 * len(d))


def noise_chart(df: pd.DataFrame, height=320):
    """df: snr (99 = sạch), group, macro_f1."""
    d = df.copy()
    d["SNR"] = d["snr"].map(lambda s: "Sạch" if s == 99 else f"{int(s)} dB")
    order = ["Sạch"] + [f"{s} dB" for s in sorted({int(s) for s in d['snr'] if s != 99}, reverse=True)]
    d["Nhóm"] = d["group"].map(group_label)
    keys = [g for g in GROUP_COLORS if g in set(d["group"])]
    base = alt.Chart(d).encode(
        x=alt.X("SNR:N", sort=order, title="Mức nhiễu trên tập kiểm tra", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("macro_f1:Q", title="F1 vĩ mô (%)"),
        color=alt.Color("Nhóm:N", scale=_gscale(keys), legend=alt.Legend(orient="right", title=None)),
        tooltip=["Nhóm", "SNR", alt.Tooltip("macro_f1:Q", format=".1f")])
    return (base.mark_line(strokeWidth=2) + base.mark_point(size=70, filled=True)).properties(height=height)


def confusion_chart(cm, classes, height=380):
    cm = np.asarray(cm)
    rows = []
    for i, t in enumerate(classes):
        tot = max(cm[i].sum(), 1)
        for j, p in enumerate(classes):
            rows.append({"Thực tế": t, "Dự đoán": p, "Số nhịp": int(cm[i, j]), "% hàng": 100 * cm[i, j] / tot})
    d = pd.DataFrame(rows)
    base = alt.Chart(d).encode(x=alt.X("Dự đoán:N", sort=list(classes), axis=alt.Axis(orient="top", labelAngle=0)),
                               y=alt.Y("Thực tế:N", sort=list(classes)))
    rect = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("% hàng:Q", scale=alt.Scale(range=SEQ, domain=[0, 100]), title="% theo hàng"),
        tooltip=["Thực tế", "Dự đoán", "Số nhịp", alt.Tooltip("% hàng:Q", format=".1f")])
    text = base.mark_text(fontSize=13).encode(
        text=alt.Text("Số nhịp:Q", format=","), color=alt.condition("datum['% hàng'] > 55", alt.value("white"), alt.value(INK)))
    return (rect + text).properties(height=height, width=height)


def forward_chart(fwd: pd.DataFrame):
    d = fwd.copy()
    d["Bước"] = d["step"].astype(str) + ". +" + d["added"]
    long = pd.concat([pd.DataFrame({"Bước": d["Bước"], "step": d["step"], "F1": d["cv_f1"], "Đo trên": "Kiểm định chéo DS1"}),
                      pd.DataFrame({"Bước": d["Bước"], "step": d["step"], "F1": d["test_f1"], "Đo trên": "Kiểm tra DS2"})])
    base = alt.Chart(long).encode(
        x=alt.X("Bước:N", sort=list(d["Bước"]), title="Thêm nhóm (theo thứ tự chọn)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("F1:Q", title="F1 vĩ mô (%)", scale=alt.Scale(zero=False)),
        color=alt.Color("Đo trên:N", scale=alt.Scale(domain=["Kiểm định chéo DS1", "Kiểm tra DS2"],
                                                    range=["#86b6ef", "#104281"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["Bước", "Đo trên", alt.Tooltip("F1:Q", format=".1f")])
    return (base.mark_line(strokeWidth=2) + base.mark_point(size=70, filled=True)).properties(height=300)


def pred_signal_chart(t, y, beats: pd.DataFrame, tau: float, height=300):
    """Tín hiệu + đỉnh R tô màu theo lớp dự đoán; nhịp không chắc chắn (xác suất < tau) vẽ rỗng."""
    sig = alt.Chart(pd.DataFrame({"t": t, "y": y})).mark_line(strokeWidth=1.5, color="#52514e").encode(
        x=alt.X("t:Q", title="Thời gian (s)", scale=alt.Scale(zero=False)), y=alt.Y("y:Q", title="mV"))
    b = beats.copy()
    b["Lớp"] = b["pred"]
    b["Chắc chắn"] = np.where(b["prob"] >= tau, "chắc chắn", "không chắc")
    b["Xác suất"] = b["prob"]
    pts = alt.Chart(b).mark_point(size=110, strokeWidth=2.5).encode(
        x="time_s:Q", y="y:Q",
        color=alt.Color("Lớp:N", scale=_cscale(["N", "S", "V", "F"]), legend=alt.Legend(orient="top", title="Lớp dự đoán")),
        fill=alt.condition("datum['Chắc chắn'] == 'chắc chắn'", alt.Color("Lớp:N", scale=_cscale(["N", "S", "V", "F"]), legend=None),
                           alt.value("white")),
        shape=alt.Shape("Lớp:N", scale=alt.Scale(domain=["N", "S", "V", "F"], range=["circle", "triangle-up", "square", "diamond"]),
                        legend=None),
        tooltip=[alt.Tooltip("time_s:Q", title="t (s)", format=".2f"), "Lớp", alt.Tooltip("Xác suất:Q", format=".0%"),
                 "Chắc chắn", alt.Tooltip("rr_pre_s:Q", title="RR trước (s)", format=".3f")])
    txt = alt.Chart(b[b["pred"] != "N"]).mark_text(dy=-16, fontSize=12, fontWeight="bold", color=INK).encode(
        x="time_s:Q", y="y:Q", text="Lớp:N")
    return (sig + pts + txt).properties(height=height)


def rr_timeline_chart(beats: pd.DataFrame, af: pd.DataFrame, height=260):
    """Tachogram: RR theo thời gian, tô màu theo lớp; dải nền = cửa sổ luật rung nhĩ dương tính."""
    b = beats[["time_s", "rr_pre_s", "pred", "prob"]].copy()
    layers = []
    if len(af) and af["af"].any():
        layers.append(alt.Chart(af[af["af"]]).mark_rect(color="#fde2c2", opacity=0.7).encode(
            x="t_start:Q", x2="t_end:Q", tooltip=[alt.Tooltip("nrmssd:Q", format=".3f"), alt.Tooltip("entropy:Q", format=".2f")]))
    layers.append(alt.Chart(b).mark_circle(size=18, opacity=0.8).encode(
        x=alt.X("time_s:Q", title="Thời gian (s)"), y=alt.Y("rr_pre_s:Q", title="RR (s)", scale=alt.Scale(zero=False)),
        color=alt.Color("pred:N", scale=_cscale(["N", "S", "V", "F"]), legend=alt.Legend(orient="top", title="Lớp dự đoán")),
        tooltip=[alt.Tooltip("time_s:Q", format=".1f"), "pred", alt.Tooltip("rr_pre_s:Q", format=".3f"),
                 alt.Tooltip("prob:Q", format=".0%")]))
    return alt.layer(*layers).properties(height=height)


def rpeak_bar(df: pd.DataFrame, height=300):
    """FN / FP từng bản ghi (giống hình 7 bài báo). df: record, FN, FP."""
    long = df.melt(id_vars="record", value_vars=["FN", "FP"], var_name="Loại", value_name="Số đỉnh")
    long["record"] = long["record"].astype(str)
    return alt.Chart(long).mark_bar(cornerRadiusEnd=4, width=7).encode(
        x=alt.X("record:N", title="Bản ghi", sort=None), xOffset="Loại:N",
        y=alt.Y("Số đỉnh:Q", title="Số đỉnh"),
        color=alt.Color("Loại:N", scale=alt.Scale(domain=["FN", "FP"], range=["#2a78d6", "#eb6834"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["record", "Loại", "Số đỉnh"]).properties(height=height)

# ----------------------------------------------------------------------------- ST & động mạch vành (trang 7)
ST_UP, ST_DOWN, ST_Q, ST_NONE = "#e34948", "#2a78d6", "#eda100", "#52514e"
C_R, C_V, C_STD, C_CLEAN = ST_UP, ST_Q, ST_DOWN, "#1baf7a"
STATUS_SCALE = alt.Scale(domain=["ST chênh lên", "ST chênh xuống / T âm", "Sóng Q bệnh lý", "Không đạt ngưỡng"],
                         range=[ST_UP, ST_DOWN, ST_Q, ST_NONE])


def _st_rules(rules):
    """Các đường ngưỡng của luật, chú thích bằng legend (không đè lên điểm dữ liệu)."""
    d = pd.DataFrame([{"y": y, "Ngưỡng của luật": lab} for y, lab, _ in rules])
    return alt.Chart(d).mark_rule(strokeDash=[5, 4], strokeWidth=1.5).encode(
        y="y:Q", color=alt.Color("Ngưỡng của luật:N", legend=alt.Legend(orient="bottom", direction="horizontal", title=None),
                                 scale=alt.Scale(domain=[r[1] for r in rules], range=[r[2] for r in rules])))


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
    rules = _st_rules([(0.0, "Đẳng điện", "#868e96"), (-0.05, "Ngưỡng ST chênh xuống −0.05 mV", C_STD)])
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
