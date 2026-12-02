import pandas as pd
import streamlit as st

from core import charts as CH
from core import classify as C
from core import experiments as E
from core import features as F
from core import io_mitbih as M
from views import common as U

CLF_ORDER = ["LDA", "kNN", "SVM", "RF"]
ALL = "+".join(E.GROUP_KEYS)


def _glabel(s: str) -> str:
    return "Tất cả" if s == ALL else CH.group_label(s) if len(s) == 1 else s


def render():
    st.title("4 · So sánh ảnh hưởng của các nhóm đặc trưng")
    if U.need_results():
        return
    res = U.results()
    df = res["results"]
    clfs = [c for c in CLF_ORDER if c in set(df["classifier"])]

    st.markdown("""
Huấn luyện trên **DS1** (22 bệnh nhân), kiểm tra trên **DS2** (22 bệnh nhân khác). Lớp N khi huấn luyện được
lấy ngẫu nhiên tối đa 6000 nhịp để giảm mất cân bằng. Thước đo chính là **F1 vĩ mô** (trung bình F1 của
4 lớp N, S, V, F): độ chính xác (accuracy) dễ gây hiểu lầm vì ~90% nhịp là N.
""")
    if res["dataset_stats"] is not None:
        st.dataframe(res["dataset_stats"].rename_axis("Tập"), width="content")

    # ------------------------------------------------------------------ 1. riêng lẻ
    st.header("① Từng nhóm riêng lẻ")
    single = df[df["experiment"].isin(["single", "all"])].copy()
    single["Nhóm"] = single["groups"].map(_glabel)
    order = [CH.group_label(g) for g in E.GROUP_KEYS] + ["Tất cả"]
    st.altair_chart(CH.f1_heatmap(single, row="Nhóm", col="classifier", row_sort=order, col_sort=clfs), width="stretch")
    s1 = single[single["experiment"] == "single"]
    best = s1.loc[s1.groupby("classifier")["macro_f1"].idxmax()].set_index("classifier")
    st.caption("Nhóm riêng lẻ tốt nhất: " + "; ".join(
        f"{c}: {best.loc[c, 'groups']} ({best.loc[c, 'macro_f1']:.1f})" for c in clfs if c in best.index))

    st.markdown("**Theo từng lớp**")
    c1, c2 = st.columns(2)
    clf = c1.selectbox("Bộ phân loại", clfs, index=clfs.index("RF") if "RF" in clfs else 0, key="cls_clf",
                       format_func=lambda c: C.CLASSIFIER_NAMES[c])
    metric = c2.radio("Chỉ số", ["Se", "P", "F1"], horizontal=True,
                      format_func={"Se": "Độ nhạy Se", "P": "Giá trị dự đoán dương +P", "F1": "F1"}.get)
    sub = single[single["classifier"] == clf]
    long = sub.melt(id_vars=["Nhóm"], value_vars=[f"{metric}_{c}" for c in M.CLASSES], var_name="Lớp", value_name="v")
    long["Lớp"] = long["Lớp"].str.split("_").str[1]
    st.altair_chart(CH.f1_heatmap(long.fillna(0), row="Nhóm", col="Lớp", value="v", title=f"{metric} (%)",
                                  row_sort=order, col_sort=M.CLASSES), width="stretch")
    st.caption("Lớp S (ngoại tâm thu trên thất) có QRS gần như bình thường nên chủ yếu nhận ra nhờ **nhịp đến sớm** "
               "(nhóm A). Lớp V có QRS rộng, méo nên các nhóm hình thái / tần số đều nhận ra tốt.")

    # ------------------------------------------------------------------ 2. loại bỏ
    st.header("② Loại bỏ từng nhóm (ablation)")
    clf2 = st.selectbox("Bộ phân loại", clfs, index=clfs.index("RF") if "RF" in clfs else 0, key="abl_clf",
                        format_func=lambda c: C.CLASSIFIER_NAMES[c])
    full = df[(df["experiment"] == "all") & (df["classifier"] == clf2)]["macro_f1"].iloc[0]
    abl = df[(df["experiment"] == "ablation") & (df["classifier"] == clf2)].copy()
    abl["group"] = abl["removed"]
    abl["drop"] = full - abl["macro_f1"]
    st.altair_chart(CH.group_bar(abl, "drop", "F1 vĩ mô giảm khi bỏ nhóm (điểm %)"), width="stretch")
    st.caption(f"F1 khi dùng đủ 6 nhóm: {full:.1f}. Cột dương = bỏ nhóm đó làm kết quả **giảm** (nhóm có đóng góp riêng); "
               "cột âm = bỏ đi lại **tốt hơn** (nhóm thừa hoặc gây nhiễu cho bộ phân loại).")

    # ------------------------------------------------------------------ 3. chọn tham lam
    st.header("③ Chọn nhóm tham lam (forward selection)")
    st.markdown("Bắt đầu từ rỗng, mỗi bước thêm nhóm làm **F1 kiểm định chéo theo bệnh nhân trên DS1** (GroupKFold 5 phần, RF) "
                "tăng nhiều nhất. DS2 không được dùng khi chọn, chỉ để báo cáo.")
    fwd = res["forward"]
    if fwd is not None:
        st.altair_chart(CH.forward_chart(fwd), width="stretch")
        st.caption("Thứ tự chọn: " + " → ".join(f"{a} ({F.GROUPS[a]['name']})" for a in fwd["added"]))

    # ------------------------------------------------------------------ 4. hoán vị
    st.header("④ Độ quan trọng hoán vị theo nhóm")
    st.markdown("Mô hình RF dùng đủ 6 nhóm. Xáo trộn **đồng thời mọi cột** của một nhóm trên DS2 (5 lần) và đo F1 giảm bao nhiêu.")
    imp = res["importance"]
    c1, c2 = st.columns(2)
    c1.altair_chart(CH.group_bar(imp, "drop_mean", "F1 giảm khi xáo trộn (điểm %)", err="drop_std"), width="stretch")
    gi = res["gini"].groupby("group", as_index=False)["gini"].sum()
    gi["gini"] *= 100
    c2.altair_chart(CH.group_bar(gi, "gini", "Tổng Gini importance (%)"), width="stretch")
    c2.caption("Gini importance: mức giảm tạp chất trung bình của RF trên tập huấn luyện, cộng theo nhóm. "
               "Nhóm nhiều cột thường được cộng dồn cao hơn.")

    # ------------------------------------------------------------------ 5. nhiễu
    st.header("⑤ Độ bền với nhiễu")
    st.markdown("Huấn luyện trên tín hiệu sạch; cộng nhiễu trắng Gauss vào bản ghi DS2 **trước** DWT, rồi trích đặc trưng và kiểm tra.")
    clf3 = st.radio("Bộ phân loại", ["RF", "LDA"], horizontal=True, key="noise_clf")
    nz = df[(df["experiment"] == "noise") & (df["classifier"] == clf3)].copy()
    nz["group"] = nz["groups"].map(lambda s: "Tất cả" if s == ALL else s)
    st.altair_chart(CH.noise_chart(nz), width="stretch")
    piv = nz.pivot_table(index="group", columns="snr", values="macro_f1")
    if 99 in piv.columns and 6 in piv.columns:
        loss = (piv[99] - piv[6]).sort_values()
        st.caption("F1 giảm từ sạch → 6 dB: " + ", ".join(f"{g}: {v:.1f}" for g, v in loss.items())
                   + ". Nhóm giảm ít nhất là bền nhất.")
    st.warning("Nhóm A không đổi theo nhiễu vì RR tính từ vị trí R của nhãn chuyên gia. Trong thực tế RR lấy từ bộ dò, "
               "nên chịu ảnh hưởng gián tiếp: trang 2 cho thấy SE của bộ dò Hilbert giảm từ ~99.6% (sạch) còn ~95% ở 6 dB, "
               "mỗi đỉnh bị sót làm sai hai khoảng RR.", icon=":material/info:")

    # ------------------------------------------------------------------ 6. cách chia
    st.header("⑥ Inter-patient so với intra-patient")
    sp = df[df["experiment"] == "split"].pivot_table(index="classifier", columns="scheme", values="macro_f1")
    sp = sp.reindex(clfs).rename(columns={"inter": "Inter-patient (DS1→DS2)", "intra": "Intra-patient (trộn 50/50)"})
    st.dataframe(sp, width="content", column_config={c: st.column_config.NumberColumn(format="%.1f") for c in sp.columns})
    st.caption("Khi trộn ngẫu nhiên, nhịp của cùng bệnh nhân nằm ở cả hai tập nên mô hình 'nhớ' hình dạng nhịp của người đó "
               "→ F1 cao giả tạo. Nhiều bài báo báo cáo > 99% theo cách này; inter-patient mới phản ánh bệnh nhân mới.")

    # ------------------------------------------------------------------ 7. PCA toàn bộ
    st.header("⑦ PCA trên toàn bộ vector đặc trưng (như bài báo 17)")
    pa = df[df["experiment"] == "pca_all"].set_index("classifier")
    al = df[df["experiment"] == "all"].set_index("classifier")
    tab = pd.DataFrame({"Số đặc trưng trước PCA": al["n_features"], "Số PC giữ 95%": pa["n_features"],
                        "Giảm (%)": 100 * (1 - pa["n_features"] / al["n_features"]),
                        "F1 không PCA": al["macro_f1"], "F1 có PCA": pa["macro_f1"]}).reindex(clfs)
    st.dataframe(tab, width="content", column_config={c: st.column_config.NumberColumn(format="%.1f")
                                                      for c in ["Giảm (%)", "F1 không PCA", "F1 có PCA"]})
    st.caption("Bài báo 17: PCA giảm 31.77% số đặc trưng. Ở đây 'trước PCA' đã gồm các PC của nhóm E.")

    # ------------------------------------------------------------------ kết luận
    st.header("Tóm tắt tự động")
    rf_single = s1[s1["classifier"] == "RF"].sort_values("macro_f1", ascending=False)
    lines = []
    if len(rf_single):
        lines.append(f"- Với RF, xếp hạng nhóm riêng lẻ: " + " > ".join(
            f"{r.groups} ({r.macro_f1:.1f})" for r in rf_single.itertuples()) + ".")
    if imp is not None and len(imp):
        top = imp.sort_values("drop_mean", ascending=False).iloc[0]
        lines.append(f"- Nhóm quan trọng nhất khi kết hợp (hoán vị): **{top['group']} · {F.GROUPS[top['group']]['name']}** "
                     f"(F1 giảm {top['drop_mean']:.1f} điểm khi xáo trộn).")
    if fwd is not None and len(fwd):
        bi = fwd["cv_f1"].idxmax()
        lines.append(f"- Chọn tham lam: F1 kiểm định chéo cao nhất ở bước {int(fwd.loc[bi, 'step'])} với "
                     f"{'+'.join(fwd['added'][: bi + 1])}; thêm nhóm sau đó không cải thiện đáng kể.")
    for c in clfs:
        a = al.loc[c, "macro_f1"]
        b = s1[s1["classifier"] == c]["macro_f1"].max()
        lines.append(f"- {c}: đủ 6 nhóm {a:.1f} so với nhóm đơn tốt nhất {b:.1f} ({a - b:+.1f}).")
    st.markdown("\n".join(lines))
