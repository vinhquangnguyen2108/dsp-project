# Phân tích ECG theo bài báo 17

**Bài báo:** V. Gupta, M. Mittal, *R-peak based Arrhythmia Detection using Hilbert Transform and
Principal Component Analysis*, CIPECH-2018 (IEEE), tr. 116-119.

## Chạy app

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Mở http://localhost:8501

## Cấu trúc

| File | Vai trò |
|------|---------|
| `app.py` | Giao diện Streamlit (FE) |
| `core/paper_data.py` | Dữ liệu trích từ bài báo: Bảng 1 (14 bản ghi MIT-BIH), kết quả, 9 nhóm loạn nhịp |
| `core/synth.py` | Tạo tín hiệu ECG mô phỏng (tổng hàm Gauss P-QRS-T) cho bản ghi của Bảng 1 và 11 kịch bản bệnh lý |
| `core/processing.py` | DWT (db4) khử nhiễu/BLW → Hilbert (đường bao, phát hiện đỉnh R có loại sóng T, quỹ đạo pha) → PCA (công thức 4); đo ST tại J+60 trên kênh `filtered_st`; phân tích nhiều chuyển đạo với đỉnh R chung |
| `core/diagnosis.py` | HRV và luật dự đoán nguy cơ / cảnh báo: NSR, nhịp nhanh/chậm, AF, PVC, LBBB, ISCH, SSS, CHB, CHF, VF. Mỗi luật trả về bảng tiêu chí (giá trị đo, ngưỡng, thỏa/không) |
| `core/charts.py` | Biểu đồ Altair |
| `core/wfdb_io.py` | Đọc định dạng WFDB của PhysioNet (.hea, .dat 212/16, .atr) không cần thư viện ngoài |
| `core/coronary.py` | Gợi ý vùng cơ tim → động mạch vành từ ECG 12 chuyển đạo (ST chênh lên/xuống, T âm, sóng Q) |
| `core/st_data.py` | Nạp dữ liệu European ST-T / PTB-XL, xu hướng ΔST và phát hiện đoạn ST |
| `tools/eval_st.py` | Đánh giá trên dữ liệu thật, tái lập số liệu trong `docs/ST_review.md` |
| `sample_data/st_db/` | ECG thật có ST bất thường từ PhysioNet (12 Holter European ST-T, 112 ECG PTB-XL), xem README trong thư mục |
| `sample_data/*.csv` | Tín hiệu mẫu (cột `time_s`, `ecg_mv`, fs = 360 Hz) để thử chức năng tải file |

## Phân tích từng bước

Phần mặc định của app giải thích cảnh báo theo 7 bước, mỗi bước có biểu đồ và chỉ số:

1. Tiền xử lý DWT (tín hiệu thô và sau lọc)
2. Phát hiện đỉnh R bằng đường bao Hilbert: đỉnh R đánh số R1, R2… và khoảng RR (ms) giữa các đỉnh
3. Khoảng RR và nhịp tim tức thời, kèm các ngưỡng đến sớm / ngưng xoang / 60-100 bpm
4. Hình thái: nhịp trung vị với vùng đo P, QRS, ST, T; QRS và ST theo từng nhịp
5. PCA: nhịp lạc hình thái
6. Đối chiếu tiêu chí của từng nhóm bệnh (bảng tiêu chí, luật kết hợp, cơ chế sinh lý)
7. Kết luận dự đoán

## ST & động mạch vành

Phần **ST & động mạch vành** dùng ECG thật trong `sample_data/st_db/`:

- **PTB-XL · 12 chuyển đạo**: nhịp trung vị 12 chuyển đạo có đánh dấu điểm J và điểm đo ST, lệch ST từng chuyển đạo
  so với ngưỡng, và gợi ý vùng cơ tim → động mạch vành (LAD / RCA / LCX).
- **European ST-T · Holter 2 giờ**: xu hướng ΔST theo thời gian, so đoạn ST app tự phát hiện với đoạn chuyên gia đánh dấu,
  và so sánh hình dạng nhịp lúc tham chiếu với lúc trong đoạn ST.

Kết quả rà soát (DWT có làm méo ST không, Hilbert có dò đúng không, độ khớp với chuyên gia) nằm trong
[`docs/ST_review.md`](docs/ST_review.md).

## Về dữ liệu

Bài báo **không kèm tín hiệu ECG thô**: chỉ có Bảng 1 (số đỉnh R, TP, FN, FP, SNR của 14 bản ghi)
và mô tả hình 5 (bản ghi 102 có sóng f, tức rung nhĩ) và hình 6 (bản ghi 114 có điểm J bất thường, tức thiếu máu cơ tim).
App tái tạo tín hiệu mô phỏng từ các thông số đó:

- Nhịp tim = số đỉnh R thực / 30 phút (độ dài chuẩn của bản ghi MIT-BIH)
- Nhiễu trắng theo SNR trong bảng, cộng trôi đường nền và nhiễu điện lưới 50 Hz
- Hình thái: bản ghi 102 là AF, bản ghi 114 là ST chênh lên, các bản ghi còn lại là nhịp xoang

Muốn phân tích tín hiệu MIT-BIH thật: xuất bản ghi từ PhysioNet ra CSV rồi dùng mục **Tải file CSV**.

> Kết quả là **dự đoán và cảnh báo** phục vụ học tập, không phải chẩn đoán y khoa.
