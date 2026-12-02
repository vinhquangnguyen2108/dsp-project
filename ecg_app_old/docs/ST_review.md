# Rà soát đoạn ST: DWT + Hilbert có giữ và đo đúng ST không? Hướng tới truy vùng động mạch vành

*Ngày 27/11/2026. Dữ liệu: European ST-T (12 bản ghi Holter có chú thích chuyên gia) và PTB-XL (112 ECG 12 chuyển đạo),
xem `sample_data/st_db/README.md`. Tái lập mọi con số thật: `python tools/eval_st.py`.*

> Mọi kết quả trong app là **dự đoán và cảnh báo**, không phải chẩn đoán.

## 1. Trả lời ngắn

| Câu hỏi | Kết luận |
|---|---|
| DWT khử nhiễu có làm méo ST? | **Ít**. Hụt 3–6 % biên độ ST (riêng ST dốc lên hụt tới 10 %), sai số trung bình ~0.02 mV. Nguyên nhân là ngưỡng garrote áp lên cả các dải tần thấp chứa ST. **Đã sửa**: kênh đo ST riêng chỉ khử nhiễu dải ≥ 15 Hz, sai số còn 0.004 mV. |
| Hilbert có "detect ST"? | Hilbert **chỉ dò đỉnh R**, không dò ST. Nhưng khi ST chênh lên mạnh, sóng T cao vọt và bộ dò R **bắt nhầm sóng T thành R** (e0129: chỉ dò đúng 19–70 % nhịp), kéo theo đo ST hỏng hoàn toàn. **Đã sửa**: tinh chỉnh vị trí R theo dải QRS và thêm bước loại sóng T. |
| Đo ST có chuẩn không? | **Không**. Cửa sổ cũ R+60…90 ms thực chất là J+20…50 ms (sát QRS), và đẳng điện lấy ở vị trí cố định. **Đã sửa** theo quy ước lâm sàng: J từ đường bao Hilbert, ST tại J+60 ms, đẳng điện là đoạn PR phẳng nhất. |
| Có truy được động mạch vành? | **Từ 1 chuyển đạo thì không thể**. Cần ECG 12 chuyển đạo. Đã thêm module gợi ý vùng → động mạch theo ngưỡng của Định nghĩa toàn cầu lần 4 về nhồi máu cơ tim. Mức khớp với nhãn PTB-XL là 40–65 % theo nhóm, 0/20 ECG bình thường bị báo nhầm. Đây là mức **thử nghiệm**. |

## 2. DWT có giữ được ST? (dữ liệu mô phỏng, biết trước ST chuẩn)

Dựng ECG có đoạn ST lệch −0.3…+0.3 mV theo 3 dạng (ngang, dốc xuống, dốc lên). Nhịp tim 45 / 60 / 100 bpm,
SNR 15 và 8 dB, có trôi đường nền và nhiễu 50 Hz. Chuẩn so sánh là ST tại J+60 đo trên tín hiệu sạch.

| Tiền xử lý (đo tại J+60) | Sai số TB tuyệt đối | Sai số lớn nhất | Biên độ giữ lại (ngang / dốc xuống / dốc lên) |
|---|---|---|---|
| DWT của bài báo (bỏ A9 + garrote mọi mức) | 0.016 mV | 0.091 mV | 97 % / 98 % / 94 % |
| **DWT giữ dải thấp** (garrote chỉ dải ≥ 15 Hz) | **0.004 mV** | **0.013 mV** | 99 % / 99 % / 100 % |
| Lọc chuẩn AHA (high-pass 0.67 Hz pha không) | 0.013 mV | 0.064 mV | 96 % / 98 % / 94 % |

- Bỏ hệ số xấp xỉ A9 (< 0.35 Hz ở 360 Hz, < 0.49 Hz ở 250 Hz) **không** làm hỏng ST. Mức cắt này thấp hơn
  ngưỡng 0.67 Hz mà AHA chấp nhận cho bộ lọc pha không.
- Kết luận: DWT không phải thủ phạm chính, nhưng nên đo ST trên kênh giữ nguyên dải thấp. Kênh này là `filtered_st`.
  Kênh `filtered` của bài báo vẫn được giữ cho dò R và PCA.

## 3. Hilbert dò R khi có ST bất thường (dữ liệu thật)

Bộ dò được chạy trên 92 cửa sổ 30 s quanh cực đại các đoạn ST (46 đoạn × 2 chuyển đạo) và so với nhãn nhịp của EDB:

| Bộ dò | Độ nhạy Se | Độ dự đoán dương PP | Cửa sổ tệ nhất (e0129, MLIII) |
|---|---|---|---|
| Cũ | 97.68 % | 91.51 % | Se 19 %, PP 12 % |
| **Mới** | **99.32 %** | **95.93 %** | Se 100 % |

- Nguyên nhân lỗi: chuyển đạo MLIII của e0129 có QRS nhỏ (dạng QS), còn sóng T cao tới 0.75 mV khi ST chênh lên.
  Bước tinh chỉnh cũ lấy cực đại |biên độ| trong ±80 ms nên bị sóng T "hút" mất.
- Sửa ở `processing.pick_r_peaks`, gồm hai thay đổi:
  - Tinh chỉnh vị trí 2 bước: tìm cực đại |dải QRS| trước, rồi cực đại |tín hiệu| trong cửa sổ lùi 80 ms / tiến 40 ms.
  - Loại sóng T kiểu Pan-Tompkins: ứng viên cách R trước < max(360 ms, 0.5·RR) và độ dốc < 60 % trung vị thì bị loại.
- Không làm giảm kết quả trên dữ liệu mô phỏng: 11 kịch bản và 14 bản ghi Bảng 1 cho đúng cảnh báo như trước,
  Se/PP vẫn 100 % (LBBB ở 6 dB: 99.79 %).
- Với dữ liệu nhiều chuyển đạo, `analyze_multilead` dò R trên **tổng đường bao** của mọi chuyển đạo. Nhờ vậy một
  chuyển đạo xấu không làm hỏng mốc thời gian chung.

## 4. Đo ST so với chuyên gia (European ST-T, 46 đoạn ST có giá trị cực đại)

ΔST = ST trong 30 s quanh cực đại đoạn trừ ST trong 30 s tham chiếu. Giá trị này được so với số µV mà chuyên gia ghi trong file chú thích.

| Phương pháp | Tương quan r | Sai lệch TB | Sai số TB tuyệt đối | Phát hiện đúng chiều (≥ 0.08 mV) |
|---|---|---|---|---|
| App cũ (R+60…90 ms, bộ dò cũ) | 0.639 | −0.069 mV | 0.115 mV | 80 % |
| **App mới (J+60, kênh ST, dò R mới)** | **0.957** | **−0.004 mV** | **0.055 mV** | **87 %** |

Trên **toàn bản ghi 2 giờ**, app tự tìm đoạn ST theo tiêu chí kiểu EDB (|ΔST| ≥ 0.1 mV kéo dài ≥ 30 s so với 30 s đầu):
- Bắt được **39/46 đoạn của chuyên gia (85 %)**.
- 64 % đoạn app báo trùng với đoạn của chuyên gia. Phần còn lại phần lớn do đổi tư thế hoặc trục điện tim.
  Chuyên gia loại các trường hợp này, còn app chưa phân biệt được.

## 5. Truy vùng cơ tim → động mạch vành

**Giới hạn cơ bản:** một chuyển đạo chỉ "nhìn" một vùng cơ tim. Định vị động mạch thủ phạm đòi hỏi so sánh nhiều
chuyển đạo liền kề và thay đổi soi gương. App cũ (MIT-BIH, 1 kênh) **không thể** truy động mạch. Holter EDB 2 kênh
cũng chỉ cho biết vùng mà kênh đó phản ánh.

Module mới `core/coronary.py` (12 chuyển đạo) áp dụng các ngưỡng sau:
- **ST chênh lên tại J** ở ≥ 2 chuyển đạo liền kề: ≥ 0.1 mV; riêng V2–V3 là 0.2 / 0.25 / 0.15 mV theo giới và tuổi.
  Nguồn: Thygesen và cs., Circulation 2018.
- **ST chênh xuống** ngang / dốc xuống ≥ 0.05 mV, **T âm** > 0.1 mV ở chuyển đạo có R ưu thế.
- **Sóng Q bệnh lý**: V2–V3 ≥ 20 ms hoặc QS; các chuyển đạo khác ≥ 30 ms và ≥ 0.1 mV.
- Vùng → động mạch:
  - V1–V4 → LAD.
  - II, III, aVF → RCA hoặc LCX. Nếu ST III > ST II hoặc có soi gương ở I/aVL thì nghiêng về RCA.
  - I, aVL, V5–V6 → LCX hoặc nhánh chéo của LAD.
  - ST chênh xuống V1–V3 đơn độc → thành sau.
  - ST chênh lên aVR + ST chênh xuống lan toả → thân chung / nhiều nhánh.

Kết quả trên 112 bản ghi PTB-XL ("khớp" nghĩa là gợi ý đúng vùng của nhãn; với NORM là không báo gì):

| Nhóm nhãn PTB-XL | n | Khớp | Dấu hiệu hay gặp nhất |
|---|---|---|---|
| Bình thường | 20 | **100 %** | (không báo) |
| Nhồi máu thành trước | 20 | 50 % | Q vùng trước (10), ST chênh lên vùng trước (3) |
| Nhồi máu thành dưới | 20 | 65 % | Q vùng dưới (12), ST chênh lên vùng dưới (3) |
| Nhồi máu thành bên / sau | 12 | 50 % | ST-T vùng bên (4), Q vùng bên (3) |
| Thiếu máu ST-T trước / bên | 20 | 65 % | ST chênh xuống / T âm vùng bên (12) |
| Thiếu máu ST-T dưới | 20 | 40 % | Phân bố đều giữa vùng dưới (7) và vùng bên (7) |

Cách đọc kết quả:
- Đặc hiệu tốt (không báo nhầm ECG bình thường) nhưng độ nhạy chỉ trung bình.
- Phần lớn nhồi máu trong PTB-XL là **nhồi máu cũ**, nhận ra qua sóng Q, không qua ST.
- Ngưỡng được chỉnh một lần trên chính 112 bản ghi này: đo Q lấy mốc tại điểm khởi đầu QRS. Vì vậy cần kiểm định lại
  trên tập độc lập.

## 6. Thay đổi trong code

| File | Thay đổi |
|---|---|
| `core/processing.py` | Thêm kênh `filtered_st` (DWT giữ dải thấp). Thêm `qrs_envelope` và `pick_r_peaks` (tinh chỉnh 2 bước, loại sóng T). Thêm `isoelectric_level` và `st_measure` (J, J+60/J+40, độ dốc ST). `beat_features` có thêm các cột `st_j_mv`, `st_slope_mv_s`, `j_offset_s`, `st_point_s`, `iso_mv`; cột `st_dev_mv` nay là ST tại J+60. Thêm `analyze_multilead` và `median_beat`. |
| `core/wfdb_io.py` (mới) | Đọc header, tín hiệu định dạng 212/16, chú thích MIT và đoạn ST của EDB. |
| `core/coronary.py` (mới) | Bảng số đo từng chuyển đạo (ST J / J+60, độ dốc, T, Q/R/S) và luật gợi ý vùng → động mạch. |
| `core/st_data.py` (mới) | Danh mục và nạp EDB / PTB-XL, xu hướng ΔST, phát hiện đoạn ST, so khớp với chuyên gia. |
| `core/charts.py` | Nhịp trung vị 12 chuyển đạo, cột ST theo chuyển đạo, xu hướng ΔST, so sánh nhịp. Nhịp trung vị 1 kênh nay đánh dấu J và điểm đo thật. |
| `core/diagnosis.py` | Chỉ đổi nhãn tiêu chí ISCH sang "J+60 ms". Ngưỡng giữ nguyên. |
| `app.py` | Thêm phần **ST & động mạch vành** (PTB-XL 12 chuyển đạo và Holter EDB). Ẩn bảng cảnh báo 1 kênh khi ở phần này. |
| `tools/eval_st.py` (mới) | Tái lập toàn bộ số liệu ở mục 3–5. |

## 7. Giới hạn và rủi ro

- Ngưỡng ST chênh lên áp dụng cho **thay đổi mới**. App không có ECG cũ để so, nên tái cực sớm hoặc phì đại thất
  có thể bị báo ST chênh lên.
- Luật vùng → động mạch là quy ước thống kê. Giải phẫu mạch vành khác nhau giữa người (ưu thế phải/trái).
  Chỉ chụp mạch mới xác định được động mạch.
- Không xử lý: block nhánh, máy tạo nhịp, WPW, phì đại thất trái. Các trường hợp này làm ST thay đổi thứ phát;
  bản ghi PTB-XL loại sẵn những trường hợp này.
- Tập kiểm tra nhỏ (12 Holter, 112 ECG) và đã dùng một phần để chỉnh tham số (cửa sổ tinh chỉnh R, ngưỡng loại T,
  cách đo Q). Muốn kết luận chắc cần thêm dữ liệu độc lập, ví dụ phần còn lại của PTB-XL, STAFF III (nong bóng
  có ghi động mạch bị tắc) hoặc Long-Term ST Database.
- Đoạn ST do đổi tư thế chưa được loại. Đây là lý do PP theo đoạn chỉ đạt 64 %.
