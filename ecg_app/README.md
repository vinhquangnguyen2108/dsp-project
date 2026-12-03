# So sánh ảnh hưởng của các đặc trưng ECG trong phân loại nhịp tim

Ứng dụng thực hành Xử lý tín hiệu số. Tham khảo bài báo 17: V. Gupta, M. Mittal, *R-peak based Arrhythmia
Detection using Hilbert Transform and Principal Component Analysis*, CIPECH-2018 (IEEE), tr. 116-119.

Bài báo dùng DWT → Hilbert → PCA để **dò đỉnh R**. App tái hiện quy trình đó, rồi dùng chính các kỹ thuật
DSP này (cùng RR, hình thái, FFT) làm **6 nhóm đặc trưng**, so sánh ảnh hưởng của từng nhóm khi phân loại
nhịp tim N / S / V / F trên MIT-BIH thật, và cho phép **tải file ECG lên để nhận dự đoán, gợi ý**.
Trang 7 đo **đoạn ST** trên ECG thật (Holter European ST-T, ECG 12 chuyển đạo PTB-XL) để gợi ý thiếu máu
cơ tim và **vùng động mạch vành** có thể liên quan.

> **Mọi kết quả chỉ là dự đoán và gợi ý phục vụ học tập, không phải chẩn đoán y khoa.**

---

## 1. Cài đặt

Cần Python 3.10 trở lên (đã chạy với 3.12). Mở PowerShell trong thư mục `ecg_app`:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Trên Windows chưa có Python: `winget install Python.Python.3.12`, hoặc tải tại https://www.python.org/downloads/.

## 2. Tải dữ liệu

Mọi bộ dữ liệu đều miễn phí trên **PhysioNet** (https://physionet.org), không cần tài khoản, định dạng WFDB.
Script `tools/download_physionet.py` tải vào `data/<tên bộ>/`. File đã có sẽ được bỏ qua, nên khi mạng lỗi
chỉ cần chạy lại lệnh.

```powershell
.venv\Scripts\python tools\download_physionet.py --list     # xem các bộ dữ liệu hỗ trợ
```

### 2.1. Bắt buộc: MIT-BIH Arrhythmia Database

```powershell
.venv\Scripts\python tools\download_physionet.py mitdb
```

| | |
|---|---|
| Trang | https://physionet.org/content/mitdb/1.0.0/ |
| Nội dung | 48 bản ghi 30 phút, 47 bệnh nhân, 2 kênh (MLII + V1/V2/V4/V5), 360 Hz |
| Nhãn | Từng nhịp (~110 000 nhịp) do 2 bác sĩ tim mạch gán; nhãn nhịp điệu (AFIB, VT, B…) |
| Dung lượng | ~90 MB |
| Dùng cho | Huấn luyện (DS1), kiểm tra (DS2), mọi thực nghiệm, mô hình dự đoán |

### 2.2. Tùy chọn: dữ liệu để thử chức năng "Dự đoán từ file"

Các bộ này **không dùng để huấn luyện**. Chúng giúp kiểm tra mô hình trên bệnh nhân, máy đo và tần số lấy mẫu khác.

| Lệnh | Bộ dữ liệu | Đặc điểm | Có nhãn từng nhịp? |
|---|---|---|---|
| `download_physionet.py incartdb` | [St Petersburg INCART 12-lead Arrhythmia](https://physionet.org/content/incartdb/1.0.0/) | 75 bản ghi 30 phút, 12 chuyển đạo, 257 Hz. Mặc định tải I01–I03 (~33 MB); `--all` tải hết (~830 MB) | Có, chuẩn AAMI → so sánh trực tiếp |
| `download_physionet.py svdb` | [MIT-BIH Supraventricular Arrhythmia](https://physionet.org/content/svdb/1.0.0/) | 78 bản ghi 30 phút, 128 Hz, nhiều ngoại tâm thu trên thất. Mặc định 800, 801, 802, 853 | Có |
| `download_physionet.py afdb` | [MIT-BIH Atrial Fibrillation](https://physionet.org/content/afdb/1.0.0/) | 23 bản ghi 10 giờ, 250 Hz. Mặc định 04015 (~27 MB). Chọn đoạn ≤ 30 phút để phân tích | Chỉ nhãn nhịp điệu (AFIB/N) → kiểm tra luật rung nhĩ |
| `download_physionet.py nsrdb` | [MIT-BIH Normal Sinus Rhythm](https://physionet.org/content/nsrdb/1.0.0/) | 18 người khỏe mạnh, ~24 giờ, 128 Hz. Mặc định 16265 | Có (đa số N) → kiểm tra báo nhầm |

Chọn bản ghi cụ thể: `download_physionet.py svdb --records 800 853 870`.
Danh sách bản ghi của mỗi bộ có trong file `RECORDS` trên trang PhysioNet tương ứng.

### 2.3. Dùng file ECG của riêng bạn

Trang **6 · Dự đoán từ file** nhận 2 định dạng:

**WFDB:** chọn cùng lúc `xxx.hea` + `xxx.dat`, và `xxx.atr` nếu có (để so với nhãn chuyên gia).
Hỗ trợ định dạng tín hiệu 212 và 16 (đủ cho mọi bộ dữ liệu trên). Có thể tải từng file trực tiếp trên trang
PhysioNet của bản ghi, mục *Files*.

**CSV / TXT:** mỗi hàng một mẫu, một cột tín hiệu (có thể kèm cột thời gian), dấu phân cách `,` `;` hoặc tab.
Trên trang, nhập tần số lấy mẫu và đơn vị (mV, µV, V). Ví dụ:

```
time_s,ecg_mv
0.0000,-0.145
0.0028,-0.145
```

Tạo CSV từ một bản ghi WFDB để thử:

```powershell
.venv\Scripts\python tools\export_csv.py data\incartdb\I01 --minutes 5      # -> data\samples\I01_II_257Hz.csv
.venv\Scripts\python tools\export_csv.py data\mitdb\233 --start 600 --minutes 2
```

Nguồn CSV khác có thể thử:
- [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/): 21 799 ECG 12 chuyển đạo 10 giây, 500 Hz, có nhãn chẩn đoán
  (không có nhãn từng nhịp). Thư mục `sample_data/st_db/ptbxl` của bản cũ có sẵn 112 bản ghi dạng WFDB.
- [Chapman-Shaoxing](https://physionet.org/content/ecg-arrhythmia/1.0.0/): 45 152 ECG 12 chuyển đạo 10 giây, 500 Hz, có nhãn nhịp điệu.
- Thiết bị tự làm (AD8232 + Arduino/ESP32): ghi chuyển đạo gần chuyển đạo II, lưu CSV, nhập đúng tần số lấy mẫu.

**Yêu cầu để kết quả có ý nghĩa:**
- Tốt nhất là **chuyển đạo II / MLII**, vì mô hình học trên MLII. Chuyển đạo khác vẫn chạy nhưng app sẽ cảnh báo.
- Tần số lấy mẫu ≥ 125 Hz. App tự lấy mẫu lại về 360 Hz.
- Dài ≥ 10 giây; nên ≥ 1 phút để luật nhịp điệu (rung nhĩ) có đủ cửa sổ 32 nhịp. Mỗi lần phân tích tối đa 30 phút.
- Đơn vị đúng (mV). Biên độ QRS thường 0.5–3 mV; app cảnh báo nếu biên độ bất thường.

### 2.4. Dữ liệu ST (trang 7) — đã có sẵn trong repo

`sample_data/st_db/` (~83 MB, giữ nguyên định dạng WFDB gốc) gồm 12 Holter **European ST-T** (chọn theo
động mạch hẹp một nhánh: RCA, LAD, LCX và mạch vành bình thường) và 112 ECG 12 chuyển đạo **PTB-XL**
(bình thường, nhồi máu trước / dưới / bên-sau, thiếu máu ST-T). Danh sách, giấy phép và cách chọn: xem
`sample_data/st_db/README.md`. Danh mục đủ 90 bản ghi EDB ở `sample_data/st_db/edb_catalog_90.csv`.

## 3. Trích đặc trưng, chạy thực nghiệm, huấn luyện mô hình

```powershell
.venv\Scripts\python tools\run_all.py           # ~8 phút: data/features + results/ + results/model.joblib
.venv\Scripts\python tools\run_all.py --exp     # chỉ chạy lại thực nghiệm + mô hình
.venv\Scripts\python tools\run_all.py --model   # chỉ huấn luyện lại mô hình dự đoán (~30 giây)
```

## 4. Chạy app

```powershell
.venv\Scripts\streamlit run app.py
```

Mở http://localhost:8501. Lưu ý: khi thư mục nằm trong OneDrive, Streamlit có thể không tự nạp lại code
khi bạn sửa file. Khi đó hãy tắt (Ctrl+C) rồi chạy lại.

| Trang | Nội dung |
|---|---|
| Giới thiệu | Câu hỏi nghiên cứu, quy trình, 6 nhóm đặc trưng |
| 1 · Tín hiệu & DWT | Tín hiệu thô / sau lọc, năng lượng từng dải, thêm nhiễu và đo SNR |
| 2 · Dò đỉnh R | Đường bao Hilbert, vòng Hilbert (hình 3–4), SE/PP/F-m/MSE so với bảng 1 |
| 3 · Đặc trưng | Giá trị đặc trưng từng nhịp, phân bố theo lớp, điểm Fisher, PCA |
| 4 · So sánh đặc trưng | Kết quả 9 thực nghiệm |
| 5 · Thử phân loại | Tự chọn nhóm đặc trưng + bộ phân loại |
| 6 · Dự đoán từ file | Tải ECG → phân loại từng nhịp → gợi ý; so với nhãn chuyên gia nếu có |
| 7 · ST & động mạch vành | PTB-XL: nhịp trung vị 12 chuyển đạo, ST từng chuyển đạo, gợi ý vùng → động mạch. European ST-T: xu hướng ΔST 2 giờ, đoạn ST app tìm so với bác sĩ |

## 5. Chức năng "Dự đoán từ file"

```
file → chọn chuyển đạo, đổi đơn vị, lấy mẫu lại 360 Hz → DWT → dò R (Hilbert)
     → đặc trưng → Random Forest: lớp N/S/V/F từng nhịp
     → gợi ý (mô hình: ngoại tâm thu, chuỗi, nhịp đôi; luật RR: nhịp nhanh/chậm, khoảng ngừng, rung nhĩ)
```

- **Mô hình:** Random Forest với nhóm đặc trưng được chọn tự động (bước có F1 kiểm định chéo theo bệnh nhân cao
  nhất trên DS1, hiện là A + E + F). Huấn luyện trên DS1, nên các bản ghi DS2 trong danh sách mẫu là dữ liệu mô hình chưa thấy.
- **Nhịp "chắc chắn":** nhịp bất thường có xác suất ≥ ngưỡng τ (chọn bằng kiểm định chéo trên DS1, hiện 0.5).
  Mức cảnh báo dựa trên số nhịp chắc chắn, để một nhóm nhịp xác suất thấp không đẩy lên mức cao.
- **Luật rung nhĩ:** cửa sổ 32 nhịp (bỏ RR dính tới nhịp V/F), dương tính khi nRMSSD > 0.10 và entropy Shannon
  chuẩn hóa > 0.70. Bản ghi được gợi ý rung nhĩ khi ≥ 40% cửa sổ dương tính.
- **Mức gợi ý:** *Thông tin*, *Cần lưu ý*, *Nên tham khảo bác sĩ*. Mỗi gợi ý ghi rõ nguồn (mô hình hay luật)
  và độ tin cậy của mô hình với lớp đó trên bệnh nhân mới.

**Kiểm chứng** (đỉnh R do app tự dò, không dùng nhãn):

| Dữ liệu | Dò R (SE / PP) | F1 vĩ mô từng nhịp |
|---|---|---|
| MIT-BIH DS2 (22 bản ghi, chưa dùng huấn luyện) | 99.1–100 / 94.7–100 % | 63.5 % (trên nhãn R chuyên gia) |
| INCART I01–I03 (257 Hz, chuyển đạo II) | 96.8–99.8 / 90.2–98.9 % | 35–44 % |
| SVDB 800, 801, 802, 853 (128 Hz) | 98.6–99.9 / 94.7–100 % | 30–57 % |

Luật rung nhĩ trên 48 bản ghi MIT-BIH: mọi bản ghi có rung nhĩ ≥ 30% thời gian đều được gợi ý; không bản ghi
nào không có rung nhĩ bị gợi ý rung nhĩ (cao nhất 34%: bản ghi 200, nhịp đôi thất → mức "RR không đều từng đoạn").

**Giới hạn:**
- Chỉ 4 loại nhịp N/S/V/F. Trang này **không** xét đoạn ST (thiếu máu, nhồi máu: xem trang 7), block nhánh,
  phì đại, suy tim, rối loạn điện giải…
- Độ nhạy lớp S thấp (~47% trên DS2). Mô hình hay dự đoán thừa V trên bản ghi nhiễu hoặc QRS lạ
  (MIT-BIH 105, 111; INCART I03).
- Hiệu năng giảm rõ khi đổi bộ dữ liệu. Đây chính là một kết luận của đề tài: đặc trưng hình thái phụ thuộc máy đo và bệnh nhân.

## 6. Chức năng "ST & động mạch vành" (trang 7)

```
ECG nhiều chuyển đạo → DWT (kênh ST: chỉ lấy ngưỡng dải ≥ 15 Hz, giữ dải thấp)
     → đỉnh R chung trên tổng đường bao Hilbert của mọi chuyển đạo (tinh chỉnh 2 bước, loại sóng T)
     → mỗi nhịp: đẳng điện = đoạn PR phẳng nhất, J = cuối QRS, ST tại J+60 ms (J+40 ms khi > 100 lần/phút)
     → Holter: ΔST so với 30 s đầu, đoạn ST khi |ΔST| ≥ 0.1 mV kéo dài ≥ 30 s
     → 12 chuyển đạo: ST chênh lên / chênh xuống / T âm / sóng Q ở ≥ 2 chuyển đạo liền kề → vùng → động mạch
```

- Ngưỡng ST chênh lên theo Định nghĩa toàn cầu lần 4 về nhồi máu cơ tim (Thygesen và cs., 2018): 0.1 mV,
  riêng V2–V3 là 0.2 / 0.25 / 0.15 mV theo giới và tuổi.
- Vùng → động mạch: V1–V4 → LAD; II, III, aVF → RCA hoặc LCX (ST III > ST II hoặc soi gương ở I/aVL nghiêng về
  RCA); I, aVL, V5–V6 → LCX hoặc nhánh chéo LAD; ST chênh xuống V1–V3 đơn độc → thành sau; aVR chênh lên +
  chênh xuống lan tỏa → thân chung / nhiều nhánh.

**Kiểm chứng** (`python tools/eval_st.py`, khoảng 5 phút):

| Phép thử | Kết quả |
|---|---|
| Dò R một chuyển đạo, 92 cửa sổ 30 s quanh cực đại các đoạn ST (EDB) | Se 99.32 %, PP 95.93 % |
| ΔST đo được so với số µV bác sĩ ghi, 46 đoạn ST | r = 0.957, lệch TB −0.004 mV, sai số TB tuyệt đối 0.055 mV |
| Tự tìm đoạn ST trên toàn bản ghi 2 giờ (12 Holter) | Bắt được 39/46 đoạn của bác sĩ (85 %); 64 % đoạn app báo là đúng |
| Gợi ý vùng trên 112 ECG PTB-XL | Bình thường 100 % (không báo gì); nhồi máu dưới 65 %; thiếu máu trước-bên 65 %; nhồi máu trước 50 %; bên/sau 50 %; thiếu máu dưới 40 % |

**Giới hạn:**
- Một hoặc hai chuyển đạo (Holter, MIT-BIH) **không** định vị được động mạch; cần đủ 12 chuyển đạo.
- Ngưỡng ST chênh lên dành cho thay đổi mới; app không có ECG cũ để so, nên tái cực sớm hoặc phì đại thất có thể
  bị báo. Không xử lý block nhánh, máy tạo nhịp, WPW (các bản ghi PTB-XL đã loại sẵn).
- Tham số (cửa sổ tinh chỉnh R, ngưỡng loại sóng T, cách đo Q) đã được chỉnh trên chính các bản ghi này; cần
  kiểm tra lại trên dữ liệu độc lập (phần còn lại của PTB-XL, STAFF III, Long-Term ST Database).
- Đoạn ST do đổi tư thế hoặc trục điện tim chưa được loại, nên một phần ba đoạn app báo trên Holter là báo thừa.
- Luật vùng → động mạch là quy ước thống kê; giải phẫu mạch vành khác nhau giữa người. Chỉ chụp mạch mới xác định được.

## 7. Cấu trúc mã

| File | Vai trò |
|------|---------|
| `app.py` | Điều hướng 8 trang Streamlit |
| `views/` | Mỗi trang một file |
| `core/io_mitbih.py` | Đọc MIT-BIH (MLII), nhãn → lớp AAMI, chia DS1/DS2 (de Chazal 2004) |
| `core/wfdb_io.py` | Đọc WFDB (.hea, .dat 212/16, .atr) không cần thư viện ngoài |
| `core/preprocess.py` | DWT db4 9 mức: bỏ A9 (trôi đường nền), ngưỡng garrote; thêm nhiễu theo SNR |
| `core/rpeak.py` | Dò đỉnh R bằng đường bao Hilbert, SE/PP/F-m/MSE (công thức 5-8), chỉ số vòng Hilbert |
| `core/features.py` | 6 nhóm đặc trưng A-F, vector hóa trên ma trận nhịp |
| `core/classify.py` | `EigenPCA` (công thức 4), pipeline sklearn, 4 bộ phân loại, thước đo AAMI, độ quan trọng hoán vị |
| `core/experiments.py` | Bộ đặc trưng, 9 thực nghiệm, mô hình triển khai |
| `core/predict.py` | Đọc file tải lên, chuẩn hóa, dự đoán, luật nhịp điệu, gợi ý, so với nhãn chuyên gia |
| `core/st_processing.py` | Kênh đo ST, dò R nhiều chuyển đạo, đo J / ST / đẳng điện, nhịp trung vị |
| `core/coronary.py` | Bảng số đo từng chuyển đạo, luật gợi ý vùng → động mạch vành |
| `core/st_data.py` | Nạp European ST-T và PTB-XL, xu hướng ΔST, tìm đoạn ST, so với bác sĩ |
| `core/charts.py` | Biểu đồ Altair |
| `core/paper_data.py` | Bảng 1 và kết quả của bài báo |
| `tools/download_physionet.py` | Tải dữ liệu PhysioNet |
| `tools/run_all.py` | Trích đặc trưng + thực nghiệm + mô hình |
| `tools/export_csv.py` | Xuất bản ghi WFDB ra CSV |
| `tools/eval_st.py` | Tái lập các số kiểm chứng của trang 7 |

### Sáu nhóm đặc trưng

| Nhóm | Tên | Kỹ thuật DSP | Số đặc trưng |
|------|-----|--------------|--------------|
| A | RR / nhịp | Khoảng RR trước/sau, tỉ số, RR cục bộ | 6 |
| B | Hình thái | Biên độ P/Q/R/S/T, độ rộng QRS, diện tích, độ dốc, mức ST | 9 |
| C | Wavelet (DWT) | Năng lượng tương đối A4, D1-D4 (db4), entropy wavelet | 10 |
| D | Hilbert | Đường bao, tần số tức thời, độ lệch tâm và diện tích vòng (Re z, Im z) | 8 |
| E | PCA dạng sóng | 126 mẫu dạng sóng → k PC giữ 95% phương sai (học trên DS1) | k |
| F | Phổ FFT & HRV | Công suất dải 0-5/5-15/15-40/>40 Hz, trọng tâm phổ, SDNN/RMSSD 10 nhịp | 8 |

### Thực nghiệm (huấn luyện DS1, kiểm tra DS2, inter-patient)

1. Từng nhóm riêng lẻ × 4 bộ phân loại (LDA, kNN, SVM, RF)
2. Đủ 6 nhóm
3. Bỏ từng nhóm (ablation)
4. Chọn nhóm tham lam bằng GroupKFold theo bệnh nhân trên DS1
5. Độ quan trọng hoán vị theo nhóm + Gini importance
6. Điểm Fisher từng đặc trưng
7. Độ bền với nhiễu trắng (SNR 24 / 18 / 12 / 6 dB trên DS2)
8. Inter-patient so với intra-patient
9. PCA trên toàn bộ vector đặc trưng (như bài báo)

### Lưu ý phương pháp

- Trong thực nghiệm, đặc trưng trích tại đỉnh R **chuyên gia** để so sánh đặc trưng không lẫn sai số bộ dò.
  Ở chức năng dự đoán, đỉnh R do app tự dò.
- Lớp N khi huấn luyện lấy tối đa 6000 nhịp; SVM/RF dùng trọng số lớp cân bằng, LDA dùng prior đều.
- Lớp Q và 4 bản ghi máy tạo nhịp bị loại, theo khuyến nghị AAMI EC57.

## 8. Trích dẫn dữ liệu

- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database*. IEEE Eng Med Biol 20(3):45-50 (2001).
- Goldberger AL, et al. *PhysioBank, PhysioToolkit, and PhysioNet*. Circulation 101(23):e215-e220 (2000).
- de Chazal P, O'Dwyer M, Reilly RB. *Automatic classification of heartbeats using ECG morphology and heartbeat
  interval features*. IEEE Trans Biomed Eng 51(7):1196-1206 (2004).
- Dash S, Chon KH, Lu S, Raeder EA. *Automatic real time detection of atrial fibrillation*. Ann Biomed Eng 37(9):1701-1709 (2009).
- Taddei A, Distante G, Emdin M, et al. *The European ST-T database*. Eur Heart J 13:1164-1172 (1992). ODC-By 1.0.
- Wagner P, Strodthoff N, Bousseljot RD, et al. *PTB-XL, a large publicly available electrocardiography dataset*.
  Sci Data 7:154 (2020). CC-BY 4.0.
- Thygesen K, et al. *Fourth Universal Definition of Myocardial Infarction*. Circulation 138:e618-e651 (2018).

Phiên bản cũ (luật ngưỡng, tín hiệu mô phỏng) nằm trong lịch sử git, commit `27dd8ab` (thư mục `ecg_app_old/`).
