import numpy as np
import pandas as pd
import streamlit as st

from core import charts as CH
from core import experiments as E
from core import features as F
from core import io_mitbih as M
from core import paper_data as PD
from views import common as U


def render():
    st.title("3 · Trích đặc trưng")
    if U.need_data() or U.need_results():
        return
    data = U.dataset()
    res = U.results()
    fs = M.FS
    t_w = (np.arange(len(F.GROUPS["E"]["cols"])) * F.WAVE_STEP - int(F.PRE_S * fs)) / fs

    st.markdown("""
Mỗi nhịp được cắt cửa sổ **R − 250 ms … R + 450 ms** trên tín hiệu đã lọc DWT, trừ mức đẳng điện
(trung bình đoạn R − 100 … R − 70 ms), rồi tính 6 nhóm đặc trưng. Nhóm E (PCA) chiếu dạng sóng
lên các vector riêng học từ tập huấn luyện.
""")
    with st.expander("Định nghĩa chi tiết từng đặc trưng", expanded=False):
        rows = [{"Nhóm": f"{g} · {F.GROUPS[g]['name']}", "Cột": c, "Ý nghĩa": F.FEATURE_LABELS.get(c, c)}
                for g in "ABCDF" for c in F.GROUPS[g]["cols"]]
        rows.append({"Nhóm": "E · PCA dạng sóng", "Cột": "PC1 … PCk",
                     "Ý nghĩa": f"{len(F.GROUPS['E']['cols'])} mẫu dạng sóng (180 Hz) → k thành phần chính giữ 95% phương sai"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ------------------------------------------------------------------ một nhịp
    st.subheader("Xem đặc trưng của một nhịp")
    c1, c2, c3 = st.columns(3)
    recs = sorted(data["record"].unique())
    r = c1.selectbox("Bản ghi", recs, index=recs.index(208) if 208 in recs else 0, format_func=U.record_label)
    d_r = data[data["record"] == r]
    classes = [c for c in M.CLASSES if (d_r["aami"] == c).any()]
    cls = c2.selectbox("Lớp", classes, format_func=lambda c: M.CLASS_NAMES[c])
    d_c = d_r[d_r["aami"] == cls].reset_index(drop=True)
    i = c3.number_input(f"Nhịp thứ (1–{len(d_c)})", 1, len(d_c), min(len(d_c), max(1, len(d_c) // 2))) - 1
    beat = d_c.iloc[i]
    n_mean = d_r[d_r["aami"] == "N"][F.GROUPS["E"]["cols"]].mean().to_numpy()
    curves = {f"{cls} · nhịp được chọn": beat[F.GROUPS["E"]["cols"]].to_numpy(float)}
    if cls != "N" and np.isfinite(n_mean).all():
        curves["N · trung bình bản ghi"] = n_mean
    c1, c2 = st.columns([1, 1])
    c1.altair_chart(CH.waveform_chart(t_w, curves, height=340), width="stretch")
    c1.caption(f"Nhãn chuyên gia: **{beat['symbol']}** ({M.SYMBOL_NAMES.get(beat['symbol'], beat['symbol'])}). "
               f"Vị trí {beat['sample'] / fs:.2f} s trong bản ghi {r}.")
    ref = d_r[d_r["aami"] == "N"][F.ALL_SCALAR].median()
    vals = pd.DataFrame({"Nhóm": [F.group_of(c) for c in F.ALL_SCALAR], "Đặc trưng": [F.FEATURE_LABELS[c] for c in F.ALL_SCALAR],
                         "Nhịp này": beat[F.ALL_SCALAR].astype(float).to_numpy(), "Trung vị N": ref.to_numpy()})
    c2.dataframe(vals, hide_index=True, width="stretch", height=380,
                 column_config={"Nhóm": st.column_config.TextColumn(width=50),
                                "Đặc trưng": st.column_config.TextColumn(width="medium"),
                                "Nhịp này": st.column_config.NumberColumn(format="%.3f", width=80),
                                "Trung vị N": st.column_config.NumberColumn(format="%.3f", width=80)})

    # ------------------------------------------------------------------ phân bố
    st.subheader("Phân bố một đặc trưng theo lớp (DS1)")
    train = data[(data["split"] == "DS1") & data["aami"].isin(M.CLASSES)]
    c1, c2 = st.columns([1, 2])
    g = c1.radio("Nhóm", list("ABCDF"), format_func=lambda k: f"{k} · {F.GROUPS[k]['name']}")
    col = c1.selectbox("Đặc trưng", F.GROUPS[g]["cols"], format_func=lambda c: F.FEATURE_LABELS[c])
    fz = res["fisher"].set_index("feature")
    c1.metric("Điểm Fisher", f"{fz.loc[col, 'fisher']:.3f}",
              help="Σ n_c(μ_c − μ)² / Σ n_c σ_c². Càng lớn, các lớp càng tách nhau theo đặc trưng này.")
    c1.caption(f"Hạng {list(fz.index).index(col) + 1}/{len(fz)} theo Fisher.")
    c2.altair_chart(CH.feature_box(train, col, M.CLASSES), width="stretch")

    st.subheader("Xếp hạng đặc trưng theo điểm Fisher (20 cao nhất)")
    st.altair_chart(CH.fisher_chart(res["fisher"], 20), width="stretch")
    fg = res["fisher"].groupby("group")["fisher"].agg(["max", "mean"]).sort_values("max", ascending=False)
    st.caption("Điểm Fisher cao nhất mỗi nhóm: " + ", ".join(f"{g} = {v:.2f}" for g, v in fg["max"].items())
               + ". Fisher chỉ xét từng đặc trưng riêng lẻ và tuyến tính; trang So sánh đo ảnh hưởng thật khi phân loại.")

    # ------------------------------------------------------------------ PCA
    st.subheader("Nhóm E · PCA dạng sóng (công thức 4)")
    st.markdown(r"""Ma trận nhịp $P$ ($N$ nhịp × $L$ mẫu, đã trừ trung bình) → $\mathrm{Cov}=\frac{1}{N-1}P^{\mathsf T}P$.
Phân rã trị riêng $\mathrm{Cov}\,v_i=\lambda_i v_i$, giữ $k$ thành phần nhỏ nhất sao cho
$\sum_{i\le k}\lambda_i/\sum\lambda_i\ge 95\%$. Đặc trưng của một nhịp là $(x-\bar x)^{\mathsf T}v_1,\dots,(x-\bar x)^{\mathsf T}v_k$.""")
    scree = res["pca_scree"]
    k = int(np.searchsorted(scree["cum"], 0.95) + 1)
    L = len(F.GROUPS["E"]["cols"])
    c1, c2 = st.columns([3, 2])
    c1.altair_chart(CH.scree_chart(scree), width="stretch")
    c2.metric("Số thành phần giữ 95% phương sai", f"k = {k}")
    c2.markdown(f"Từ **{L}** mẫu dạng sóng còn **{k}** đặc trưng: giảm **{100 * (1 - k / L):.1f}%**.")
    c2.caption(f"Bài báo 17 báo cáo PCA giảm {PD.PAPER['pca_feature_reduction_pct']}% số đặc trưng, "
               f"giữ {PD.PAPER['pca_variance_kept']} phương sai. "
               "Ở đây PCA áp lên dạng sóng thô nên giảm mạnh hơn nhiều.")
    vec = np.load(E.RES_DIR / "pca_eigvecs.npy")
    st.altair_chart(CH.waveform_chart(t_w, {f"v{i + 1}": vec[:, i] for i in range(3)},
                                      colors=["#2a78d6", "#eb6834", "#1baf7a"], y_title="Hệ số vector riêng"),
                    width="stretch")
    st.caption("Ba vector riêng đầu (học trên DS1). Vùng có hệ số lớn là nơi các nhịp khác nhau nhiều nhất: "
               "quan sát xem mỗi vector tập trung ở QRS hay ở sóng T.")
