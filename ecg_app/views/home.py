import streamlit as st

from core import features as F
from core import io_mitbih as M
from core import paper_data as PD
from views import common as U


def render():
    st.title("So sánh ảnh hưởng của các đặc trưng ECG trong phân loại nhịp tim")
    st.caption("Ứng dụng thực hành Xử lý tín hiệu số · tham khảo bài báo 17: " + PD.PAPER["title"] + " — "
               + PD.PAPER["authors"] + ", " + PD.PAPER["venue"])

    st.markdown("""
**Câu hỏi nghiên cứu.** Với cùng một tín hiệu điện tâm đồ, mỗi kỹ thuật DSP (đo khoảng RR, đo hình thái,
DWT, biến đổi Hilbert, PCA, FFT) cho ra một nhóm đặc trưng khác nhau. **Nhóm nào giúp phân loại nhịp tim
tốt nhất, nhóm nào thừa, và nhóm nào chịu nhiễu tốt nhất?**

**Quy trình**
""")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f0efec", color="#c3c2b7", fontname="Segoe UI"];
  a [label="MIT-BIH\\n48 bản ghi, 360 Hz"];
  b [label="Tiền xử lý DWT (db4)\\nbỏ BLW + ngưỡng"];
  c [label="Dò đỉnh R\\nđường bao Hilbert"];
  d [label="Trích 6 nhóm\\nđặc trưng A-F"];
  e [label="Phân loại N/S/V/F\\nLDA · kNN · SVM · RF"];
  f [label="So sánh: riêng lẻ, loại bỏ,\\nchọn tham lam, hoán vị, nhiễu"];
  a -> b -> c -> d -> e -> f;
}""")

    st.markdown("**Sáu nhóm đặc trưng được so sánh**")
    st.dataframe(
        [{"Nhóm": g, "Tên": v["name"], "Kỹ thuật DSP": v["dsp"],
          "Số đặc trưng": str(len(v["cols"])) if g != "E" else f"{len(v['cols'])} mẫu → k PC (95% phương sai)",
          "Từ bài báo 17": "✓" if g in "CDE" else ""} for g, v in F.GROUPS.items()],
        hide_index=True, width="stretch")

    st.markdown(f"""
**Dữ liệu và cách chia.** MIT-BIH Arrhythmia, kênh MLII. Nhãn nhịp chuyên gia được gom thành 4 lớp AAMI:
{", ".join(f"**{c}** = {M.CLASS_NAMES[c]}" for c in M.CLASSES)}. Chia **inter-patient** theo de Chazal (2004):
huấn luyện trên 22 bệnh nhân DS1, kiểm tra trên 22 bệnh nhân **khác** DS2; bỏ 4 bản ghi máy tạo nhịp.
Cách chia này khó hơn trộn ngẫu nhiên nhưng phản ánh đúng việc dùng mô hình cho bệnh nhân mới
(trang *So sánh đặc trưng* cho thấy chênh lệch giữa hai cách chia).

**Đặc trưng trích tại đỉnh R chuyên gia** để so sánh đặc trưng không lẫn sai số của bộ dò.
Bộ dò Hilbert của bài báo được đánh giá riêng ở trang *Dò đỉnh R*.

**Các trang**
1. **Tín hiệu & DWT**: tín hiệu thô / sau lọc, năng lượng từng dải wavelet, thử thêm nhiễu.
2. **Dò đỉnh R (bài báo 17)**: đường bao Hilbert, vòng Hilbert, SE / PP / F-m / MSE so với bảng 1.
3. **Đặc trưng**: giá trị từng nhóm cho một nhịp, phân bố theo lớp, điểm Fisher, PCA.
4. **So sánh đặc trưng**: kết quả các thực nghiệm (tính sẵn bằng `tools/run_all.py`).
5. **Thử phân loại**: tự chọn nhóm đặc trưng và bộ phân loại, xem ma trận nhầm lẫn.
6. **Dự đoán từ file**: tải một file ECG (WFDB hoặc CSV) → phân loại từng nhịp → gợi ý (chỉ mang tính tham khảo).
7. **ST & động mạch vành**: đo đoạn ST trên Holter European ST-T và ECG 12 chuyển đạo PTB-XL → gợi ý thiếu máu
   cơ tim và vùng động mạch vành có thể liên quan (chỉ mang tính tham khảo).
""")
    if U.need_data():
        return
    U.need_results()
    st.info("Kết quả phục vụ học tập và so sánh phương pháp, không dùng để chẩn đoán y khoa.")
