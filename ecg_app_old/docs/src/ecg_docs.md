@@TITLE Ứng dụng phân tích ECG theo bài báo 17
@@SUBTITLE Tài liệu Product · Basic design · Detail design — quy hồi ngược từ code ecg_app · Bản 2, 27/11/2026: bổ sung đoạn ST và động mạch vành

# Tổng quan và cách tiếp cận

Bộ tài liệu này được **quy hồi ngược từ code** của thư mục `ecg_app` (bản ngày 27/11/2026), để đọc và phản biện thiết kế trước khi sửa chương trình. Nó mô tả đúng những gì code đang làm, kể cả những chỗ chưa tốt.

## Thay đổi trong bản 2

Bản 2 trả lời câu hỏi: *DWT và Hilbert sau khử nhiễu có giữ và đo đúng đoạn ST không, và có truy được bệnh động mạch vành không?* Để trả lời, app được thử trên ECG thật có ST bất thường. Những gì thay đổi:

| Hạng mục | Bản 1 | Bản 2 |
| --- | --- | --- |
| Dữ liệu | Chỉ mô phỏng | Thêm ECG thật từ PhysioNet: 12 Holter European ST-T (có chú thích chuyên gia), 112 ECG 12 chuyển đạo PTB-XL |
| Dò đỉnh R | Tinh chỉnh về \|x\| lớn nhất trong ±80 ms | Tinh chỉnh 2 bước và loại sóng T; nhiều chuyển đạo dùng chung đỉnh R |
| Đo ST | Trung bình R+60…90 ms (thực chất J+20…50 ms) | Tại J+60 ms (J+40 khi nhịp > 100), J từ đường bao Hilbert, đẳng điện là đoạn PR phẳng nhất, trên kênh DWT giữ dải thấp |
| Phạm vi | 1 chuyển đạo, 9 nhóm loạn nhịp | Thêm phần **ST & động mạch vành**: gợi ý vùng cơ tim → LAD / RCA / LCX, xu hướng ST trên Holter |
| Module | 5 module lõi | 8 module lõi (thêm `wfdb_io`, `coronary`, `st_data`) và script đánh giá `tools/eval_st.py` |

Phần loạn nhịp 1 chuyển đạo **không đổi hành vi**: 11 kịch bản và 14 bản ghi của Bảng 1 vẫn cho đúng cảnh báo như bản 1. Kết quả rà soát đầy đủ ở mục 4.

## Cách tiếp cận

Tài liệu đi từ trên xuống theo 3 tầng: Product → Basic design → Detail design. Mỗi tầng trả lời một câu hỏi:

| Tài liệu | Trả lời câu hỏi | Nên phản biện ở đây |
| --- | --- | --- |
| 1. Product | Làm gì, cho ai, đến đâu là đủ? | Mục tiêu, phạm vi, tiêu chí chấp nhận, câu hỏi mở |
| 2. Basic design | Hệ thống được chia thành những phần nào, dữ liệu chạy ra sao? | Kiến trúc, luồng xử lý, các đánh đổi |
| 3. Detail design | Từng hàm làm gì, với tham số và ngưỡng nào? | Con số cụ thể: ngưỡng luật, cửa sổ đo, kiểm thử |
| 4. Rà soát đoạn ST | Cách đo ST có đúng không, đo trên dữ liệu thật được bao nhiêu? | Phương pháp kiểm chứng, số liệu, giới hạn |

## Điều cần biết trước khi đọc

- **Phần loạn nhịp dùng dữ liệu mô phỏng.** Bài báo 17 không kèm tín hiệu ECG thô, chỉ có Bảng 1 (14 bản ghi MIT-BIH). App dựng tín hiệu từ các thông số đó.
- **Phần ST & động mạch vành dùng ECG thật** từ PhysioNet (European ST-T và PTB-XL), có nhãn của chuyên gia để đối chiếu.
- **Kết quả là dự đoán và cảnh báo, không phải chẩn đoán.** Luật loạn nhịp là ngưỡng tự đặt trên 1 chuyển đạo. Luật vùng → động mạch theo ngưỡng của Định nghĩa toàn cầu lần 4 về nhồi máu cơ tim, nhưng chưa được thẩm định lâm sàng.
- **Không có database, không có đăng nhập.** Mọi thứ tính lại mỗi lần chạy, chỉ có cache trong bộ nhớ của Streamlit.
- Câu hỏi mở và điểm yếu đã biết được gom ở cuối phần Product và phần Basic design.

@@PAGEBREAK

# 1. Product (PRD)

## Tóm tắt sản phẩm

Một web app Streamlit nhận tín hiệu điện tim 1 chuyển đạo, xử lý theo quy trình của bài báo 17 (DWT → biến đổi Hilbert → PCA), rồi hiển thị biểu đồ, chỉ số nhịp tim và **cảnh báo nguy cơ** cho 9 nhóm loạn nhịp. Mỗi cảnh báo được giải thích từng bước: chỉ số nào, đo được bao nhiêu, so với ngưỡng nào.

Từ bản 2, app có thêm phần **ST & động mạch vành**: đọc ECG thật nhiều chuyển đạo, đo đoạn ST theo quy ước lâm sàng, và **gợi ý vùng cơ tim cùng động mạch vành có thể liên quan** (LAD, RCA, LCX).

**Bài báo gốc:** V. Gupta, M. Mittal, *R-peak based Arrhythmia Detection using Hilbert Transform and Principal Component Analysis*, CIPECH-2018 (IEEE), tr. 116–119.

| Bài báo có | Bài báo không có |
| --- | --- |
| Quy trình DWT → Hilbert → PCA, công thức (1)–(8) | Tín hiệu ECG thô |
| Bảng 1: 14 bản ghi MIT-BIH, số đỉnh R, TP, FN, FP, SNR | Luật phân loại từng bệnh, ngưỡng cụ thể |
| Kết quả SE = PP = F-m = 99.88%, MSE = 0.0766 | Đánh giá độ chính xác phân loại bệnh |
| Hình 5: bản ghi 102 có sóng f (rung nhĩ) | |
| Hình 6: bản ghi 114 có điểm J bất thường (thiếu máu cơ tim) | |
| Danh sách 9 nhóm: NSR, CHF, AF, VF, PVC, LBBB, CHB, ISCH, SSS | |

Cột phải là phần app **tự bổ sung**: mọi ngưỡng cảnh báo và bộ mô phỏng tín hiệu đều không lấy từ bài báo.

## Vấn đề và mục tiêu

**Vấn đề:** bài báo chỉ trình bày phương pháp và bảng kết quả. Người học khó hình dung DWT, Hilbert, PCA tác động lên tín hiệu ra sao, và vì sao một đặc trưng như khoảng RR hay đoạn ST lại gợi ý một bệnh cụ thể.

**Mục tiêu:**

1. Tái hiện quy trình DWT → Hilbert → PCA trên tín hiệu có thể xem và thay đổi được.
2. Phát hiện đỉnh R và đo hiệu năng theo công thức (5)–(8) của bài báo, để so sánh với 99.88%.
3. Đưa ra **cảnh báo nguy cơ** cho các nhóm loạn nhịp mà bài báo nêu, kèm giải thích từng tiêu chí.
4. Chạy được trên máy cá nhân chỉ với Python, không cần database.
5. *(Bản 2)* Đo đoạn ST đúng quy ước lâm sàng, kiểm chứng trên ECG thật có chú thích chuyên gia, và gợi ý vùng cơ tim → động mạch vành từ ECG 12 chuyển đạo.

**Không phải mục tiêu:** chẩn đoán y khoa, thay thế bác sĩ, hay đạt độ chính xác lâm sàng.

## Người dùng và tình huống sử dụng

| Người dùng | Cần gì | Dùng phần nào |
| --- | --- | --- |
| Sinh viên môn xử lý tín hiệu số (DSP) | Hiểu từng bước của bài báo bằng hình ảnh | Tab DWT, Hilbert, PCA, Bài báo 17 |
| Giảng viên, người chấm | Kiểm tra app có bám bài báo không | Đánh giá phát hiện R, Bảng 1 |
| Người tìm hiểu bệnh tim | Biết chỉ số nào dẫn tới cảnh báo nào | Phân tích từng bước, khung cảnh báo |
| Người có file ECG riêng | Chạy thử trên dữ liệu thật | Tải file CSV |
| Người tìm hiểu bệnh mạch vành | ST chênh ở đâu, ứng với vùng nào và động mạch nào | ST & động mạch vành |

Tình huống chính: chọn một bản ghi của Bảng 1 hoặc một kịch bản bệnh, đọc cảnh báo ở đầu trang, rồi kéo xuống phần Phân tích từng bước để xem vì sao có cảnh báo đó.

## Phạm vi

| Trong phạm vi | Ngoài phạm vi |
| --- | --- |
| Tín hiệu 1 chuyển đạo, 10–60 giây (phần loạn nhịp) | Người dùng tải ECG nhiều chuyển đạo của riêng họ |
| ECG 12 chuyển đạo 10 s (PTB-XL) và Holter 2 kênh 2 giờ (European ST-T) có sẵn trong dự án | Holter 24 giờ |
| 3 nguồn cho phần loạn nhịp: Bảng 1 mô phỏng, 11 kịch bản bệnh, file CSV; đọc trực tiếp WFDB cho dữ liệu PhysioNet có sẵn | Người dùng tải file WFDB |
| Cảnh báo bằng luật ngưỡng cho 9 nhóm bệnh + nhịp nhanh, nhịp chậm, loạn nhịp xoang | Mô hình học máy được huấn luyện |
| Gợi ý vùng cơ tim → động mạch vành bằng luật theo hướng dẫn quốc tế | Xác định động mạch thủ phạm, chỉ định can thiệp |
| Chạy một người dùng trên máy cá nhân | Đăng nhập, lưu lịch sử, database, triển khai nhiều người dùng |
| Giao diện tiếng Việt | Đa ngôn ngữ |

## Yêu cầu chức năng

Tất cả yêu cầu dưới đây đã có trong code. Ưu tiên: **P1** = bắt buộc theo đề bài, **P2** = bổ sung để giải thích, **P3** = tiện ích.

| Mã | Yêu cầu | Ưu tiên |
| --- | --- | --- |
| FR-01 | Chọn 1 trong 14 bản ghi của Bảng 1; app dựng tín hiệu với nhịp tim = số đỉnh R / 30 phút và SNR theo bảng | P1 |
| FR-02 | Chọn 1 trong 11 kịch bản bệnh, chỉnh nhịp tim (30–180 bpm) và SNR (0–30 dB) | P1 |
| FR-03 | Tải file CSV, chọn cột tín hiệu và tần số lấy mẫu (50–2000 Hz) | P2 |
| FR-04 | Bật/tắt trôi đường nền, nhiễu điện lưới 50 Hz, đổi seed ngẫu nhiên | P3 |
| FR-05 | Khử nhiễu và trôi đường nền bằng DWT; hiển thị năng lượng từng mức và hệ số theo thời gian | P1 |
| FR-06 | Phát hiện đỉnh R bằng đường bao Hilbert, có bước loại sóng T; vẽ đỉnh R đánh số và khoảng RR | P1 |
| FR-07 | Vẽ quỹ đạo Hilbert (như hình 3, 4 của bài báo) và tần số tức thời | P2 |
| FR-08 | PCA trên ma trận nhịp: scree, PC1–PC2, vector riêng, đánh dấu nhịp ngoại lai | P1 |
| FR-09 | Tính HRV: SDNN, RMSSD, pNN50, CV, Poincaré SD1/SD2; tải bảng đặc trưng từng nhịp ra CSV | P2 |
| FR-10 | So khớp đỉnh R với đỉnh chuẩn (±75 ms), tính SE, PP, F-m, MSE; chạy hàng loạt 14 bản ghi | P1 |
| FR-11 | Hiển thị cảnh báo nguy cơ với mức (cao / cần lưu ý / bình thường), dấu hiệu, gợi ý, độ tin cậy | P1 |
| FR-12 | Phân tích từng bước (7 bước): mỗi bệnh có bảng tiêu chí, giá trị đo, ngưỡng, luật kết hợp, cơ chế sinh lý | P1 |
| FR-13 | Trang tóm tắt bài báo: Bảng 1 có tính lại SE/PP/F-m/MSE, biểu đồ FN/FP | P2 |
| FR-14 | Luôn hiển thị lưu ý "dự đoán và cảnh báo, không phải chẩn đoán" | P1 |
| FR-15 | Đo ST theo quy ước lâm sàng: điểm J, ST tại J và J+60 ms (J+40 khi nhịp > 100), đẳng điện là đoạn PR phẳng nhất, độ dốc ST | P1 |
| FR-16 | Đọc dữ liệu WFDB của PhysioNet (.hea, .dat định dạng 212 và 16, chú thích .atr) không cần thư viện ngoài | P2 |
| FR-17 | PTB-XL 12 chuyển đạo: chọn nhóm và bản ghi; nhịp trung vị 12 chuyển đạo có đánh dấu J và điểm đo; cột ST so với ngưỡng; gợi ý vùng → động mạch; bảng số đo từng chuyển đạo | P1 |
| FR-18 | Holter European ST-T: xu hướng ΔST 2 giờ; tự phát hiện đoạn ST; độ nhạy và độ dự đoán dương so với đoạn của chuyên gia; so sánh nhịp tham chiếu với nhịp trong đoạn ST | P1 |
| FR-19 | Script đánh giá trên dữ liệu thật, tái lập số liệu của mục 4 (`tools/eval_st.py`) | P2 |

## Yêu cầu phi chức năng

| Mã | Yêu cầu | Hiện trạng trong code |
| --- | --- | --- |
| NFR-01 | Frontend và backend đều là Python, không database | Streamlit ≥ 1.57 (đã chạy 1.66), Python 3.14; không có lớp lưu trữ |
| NFR-02 | Thư viện tối thiểu | numpy, scipy, pandas, altair, PyWavelets |
| NFR-03 | Phản hồi nhanh khi đổi tham số | Kết quả cache trong bộ nhớ: 48 lần mô phỏng, 8 lần tải file, 24 bản ghi PTB-XL, 6 bản ghi Holter. Một Holter 2 giờ (≈ 7 300 nhịp × 2 kênh) phân tích mất khoảng 2 s |
| NFR-04 | Tái lập được kết quả | Mô phỏng dùng seed cố định (mặc định 7); cùng tham số cho cùng tín hiệu |
| NFR-05 | Riêng tư dữ liệu tải lên | File chỉ nằm trong bộ nhớ phiên, không ghi đĩa, không gửi ra ngoài |
| NFR-06 | Giao diện tiếng Việt, dễ đọc | Bố cục rộng; màu đỏ = nhịp N và cảnh báo cao, cam = nhịp V, tím = sóng P |
| NFR-07 | An toàn thông tin y tế | Lưu ý "không phải chẩn đoán" ở khung cảnh báo, bước 7 và phần ST; không đưa ra chỉ định điều trị |
| NFR-08 | Tôn trọng giấy phép dữ liệu | European ST-T: ODC-By 1.0; PTB-XL: CC-BY 4.0. Nguồn và trích dẫn ghi trong `sample_data/st_db/README.md`. Dữ liệu đã tải 82 MB |

## Tiêu chí chấp nhận

AC-01 … AC-06 đo trên **tín hiệu mô phỏng**; AC-07 … AC-11 đo trên **ECG thật** (bản 2). Các tiêu chí trên dữ liệu thật mới chỉ ghi kết quả, chưa có ngưỡng chấp nhận chính thức.

| Mã | Tiêu chí | Kết quả hiện tại |
| --- | --- | --- |
| AC-01 | Cả 9 phần giao diện chạy không lỗi | Đạt (kiểm thử tự động bằng Streamlit AppTest, kể cả 18 bản ghi PTB-XL và 3 Holter ở phần ST) |
| AC-02 | Mỗi kịch bản bệnh cho đúng cảnh báo mong đợi ở SNR ≥ 12 dB | Đạt 88/88 lần chạy (11 kịch bản × 4 seed × SNR 20 và 12 dB); kết quả giống hệt trước và sau bản 2 |
| AC-03 | Bản ghi 102 cảnh báo AF, 114 cảnh báo ISCH, các bản ghi còn lại không có cảnh báo bệnh lý | Đạt; riêng 108 báo nhịp chậm vì 1773 đỉnh / 30 phút = 59 bpm |
| AC-04 | Phát hiện đỉnh R trên 14 bản ghi đạt SE, PP ≥ 99.88% (mức của bài báo) | Đạt 100% — nhưng trên tín hiệu do chính app sinh ra, nên dễ hơn dữ liệu thật |
| AC-05 | Cảnh báo hiển thị trùng khớp với các luật được kích hoạt trong bước 6 | Đạt (kiểm tra tự động trên cả 88 lần chạy) |
| AC-06 | Ở nhiễu rất mạnh (SNR 5 dB) vẫn không sập | Đạt; nhưng có 2 lần bỏ sót CHB và AF đôi khi báo kèm PVC (đo trước khi tách bảng tiêu chí, logic luật không đổi) |
| AC-07 | Dò đỉnh R trong 92 cửa sổ 30 s quanh đoạn ST của European ST-T, so với nhãn nhịp | Se 99.32 %, PP 95.93 % (bản 1: 97.68 %, 91.51 %) |
| AC-08 | ΔST đo được so với giá trị cực đại chuyên gia ghi cho 46 đoạn ST | r = 0.957, sai số TB tuyệt đối 0.055 mV (bản 1: r = 0.639, 0.115 mV) |
| AC-09 | Tự phát hiện đoạn ST trên toàn bộ 12 Holter 2 giờ | Bắt được 39/46 đoạn của chuyên gia (85 %); 64 % đoạn app báo trùng với chuyên gia |
| AC-10 | Gợi ý vùng → động mạch trên 112 ECG PTB-XL | ECG bình thường: 0/20 báo nhầm; các nhóm bệnh khớp vùng 40–65 % |
| AC-11 | Bản 2 không làm đổi cảnh báo của phần loạn nhịp | Đạt: 11 kịch bản và 14 bản ghi Bảng 1 cho cùng cảnh báo như bản 1 |

## Giả định, rủi ro và câu hỏi mở

**Giả định đang dùng:**

- Bản ghi MIT-BIH dài đúng 30 phút, nên nhịp tim = số đỉnh R / 30.
- Bài báo chỉ mô tả riêng bản ghi 102 (rung nhĩ) và 114 (thiếu máu cơ tim), nên 12 bản ghi còn lại được mô phỏng là nhịp xoang bình thường.
- Nhiễu trong Bảng 1 được tái tạo bằng nhiễu trắng đúng SNR, cộng trôi đường nền và nhiễu 50 Hz.

**Rủi ro:**

| Rủi ro | Hệ quả | Hướng xử lý |
| --- | --- | --- |
| Bộ mô phỏng và bộ phát hiện được tinh chỉnh cùng nhau | Kết quả 100% bị "vòng tròn", không chứng minh được gì cho dữ liệu thật | Bản 2 đã thử dò R và đo ST trên ECG thật (AC-07 … AC-10). Luật loạn nhịp vẫn chỉ thử trên mô phỏng |
| Ngưỡng luật tự đặt, không có nguồn | Cảnh báo có thể sai trên người thật | Luật vùng → động mạch đã theo Thygesen 2018 và Wagner 2009. Luật loạn nhịp và luật ISCH 1 kênh vẫn tự đặt |
| Nhãn "độ tin cậy" (cao / trung bình / thấp) được gán cứng trong code | Người đọc tưởng đó là xác suất tính được | Đổi tên hoặc tính từ tỉ lệ tiêu chí thỏa |
| Script kiểm thử luật và giao diện nằm ngoài thư mục dự án | Sửa code sau này không có hồi quy để chạy lại | `tools/eval_st.py` đã vào dự án; nên đưa phần còn lại vào `ecg_app/tests` |
| Tham số dò R, loại sóng T và cách đo Q được chỉnh trên chính tập đánh giá | Số liệu AC-07 … AC-10 lạc quan | Kiểm định trên tập độc lập: phần còn lại của PTB-XL, STAFF III, Long-Term ST |
| Ngưỡng ST chênh lên dành cho thay đổi **mới**, app không có ECG cũ để so | Tái cực sớm, phì đại thất trái có thể bị báo ST chênh lên | Ghi rõ trong cảnh báo; loại trừ khi có dấu hiệu phì đại thất trái |
| Đổi tư thế, đổi trục điện tim làm ST dịch chuyển trên Holter | 36 % đoạn ST app báo không có trong nhãn chuyên gia | Nhận diện đổi trục (QRS đổi hình dạng đột ngột) để loại |
| Bảng 1 của bài báo tự mâu thuẫn: TP + FN khác số đỉnh thực ở nhiều dòng (101: 1860 + 2 ≠ 1867; 109: 2528 + 2 ≠ 2535) | So sánh với "99.88%" kém chắc chắn | Ghi chú trong app (đã có) |

**Câu hỏi mở để phản biện:**

- [ ] Theo mô tả chung của cơ sở dữ liệu MIT-BIH, bản ghi 102 là bản ghi có máy tạo nhịp, còn 109 và 111 là block nhánh trái (thông tin từ trí nhớ, cần kiểm chứng). Vậy mô phỏng 12 bản ghi "nhịp xoang bình thường" có hợp lý không?
- [ ] App nên bám sát bài báo (chỉ phát hiện đỉnh R + AF + ISCH) hay giữ 9 nhóm bệnh tự bổ sung luật?
- [ ] Ngưỡng nào cần nguồn tham khảo trước khi trình bày: CV RR > 10%, ST ≥ +0.10 mV, QRS ≥ 120 ms, ngưng > 2 s?
- [ ] Độ dài tối đa 60 s có đủ cho AF và SSS, vốn thường cần theo dõi dài hơn?
- [ ] *(Bản 2)* Luật ISCH 1 kênh (≥ +0.10 / ≤ −0.08 mV) có nên chuyển sang ngưỡng của Định nghĩa toàn cầu lần 4 (theo chuyển đạo, giới, tuổi) như phần 12 chuyển đạo?
- [ ] *(Bản 2)* Có nên tách "dấu vết nhồi máu cũ" (sóng Q) và "tổn thương cấp" (ST chênh lên) thành hai loại cảnh báo riêng ở khung cảnh báo chính?
- [ ] *(Bản 2)* Cần tập kiểm định độc lập nào trước khi trình bày con số độ khớp vùng → động mạch?
- [ ] *(Bản 2)* Có cho người dùng tải ECG 12 chuyển đạo của chính họ (CSV 12 cột hoặc WFDB) không?

Câu hỏi "có cần đọc thẳng file WFDB của PhysioNet" ở bản 1 đã được giải quyết: `core/wfdb_io.py` đọc trực tiếp.

@@PAGEBREAK

# 2. Basic design

## Kiến trúc tổng thể

App là một tiến trình Streamlit chạy cục bộ: `app.py` nhận đầu vào, gọi lần lượt các module lõi và truyền kết quả giữa chúng. Không có server riêng, API hay database.

@@IMG arch.png|Hình 1. Kiến trúc: 1 giao diện, 8 module lõi (bản 2)

Các module của phần loạn nhịp không phụ thuộc nhau, nên có thể thay bộ mô phỏng bằng dữ liệu thật, hoặc thay luật bằng mô hình khác, mà không đụng tới phần xử lý tín hiệu. Phần ST dùng lại `processing` (qua `coronary`) và đọc dữ liệu qua `wfdb_io` (qua `st_data`); không module lõi nào import Streamlit.

## Luồng xử lý tín hiệu

Hàm `processing.analyze` chạy 6 khâu đầu (cả hàng trên, cùng Đặc trưng nhịp và PCA), còn `diagnosis.diagnose` chạy 2 khâu cuối.

@@IMG flow.png|Hình 2. Luồng xử lý tín hiệu qua 8 khâu

Mỗi khâu ứng với một bước trong phần Phân tích từng bước của app, nên người dùng thấy được kết quả trung gian của từng khâu. Từ bản 2, khâu Đặc trưng nhịp đo ST tại J+60 trên kênh `filtered_st`, và khâu dò đỉnh R có thêm bước loại sóng T.

## Luồng xử lý phần ST & động mạch vành (bản 2)

Phần ST dùng lại DWT và đường bao Hilbert của bài báo, nhưng chạy trên nhiều chuyển đạo cùng lúc. Điểm khác chính: mọi chuyển đạo dùng **chung một mốc đỉnh R**, dò trên tổng đường bao của tất cả chuyển đạo. Nhờ vậy một chuyển đạo có QRS nhỏ hoặc sóng T cao không làm hỏng mốc thời gian.

@@IMG stflow.png|Hình 3. Luồng xử lý phần ST: từ ECG nhiều kênh đến gợi ý vùng → động mạch và xu hướng ST

## Thành phần và trách nhiệm

App chia thành 1 file giao diện và 8 module lõi; module lõi không import Streamlit, nên chạy được độc lập để kiểm thử.

| Module | Trách nhiệm | Phụ thuộc |
| --- | --- | --- |
| `app.py` | Giao diện: thanh bên nhập liệu, khung cảnh báo, 9 phần phân tích, cache kết quả | streamlit + 8 module lõi |
| `core/paper_data.py` | Dữ liệu trích từ bài báo: Bảng 1, kết quả, 9 nhóm bệnh, ghi chú bản ghi 102/114 | pandas |
| `core/synth.py` | Sinh tín hiệu ECG mô phỏng và đỉnh R chuẩn cho 11 kịch bản | numpy |
| `core/processing.py` | DWT (kênh `filtered` và `filtered_st`), Hilbert, phát hiện đỉnh R (có loại sóng T) và sóng P, đặc trưng từng nhịp kèm đo ST tại J+60, PCA, so khớp đỉnh, phân tích nhiều chuyển đạo | numpy, scipy, PyWavelets, pandas |
| `core/diagnosis.py` | HRV, phân loại nhịp N/V, 12 luật cảnh báo kèm bảng tiêu chí | numpy, pandas |
| `core/charts.py` | 24 hàm dựng biểu đồ Altair (cộng 6 hàm phụ) | altair, pandas |
| `core/wfdb_io.py` *(mới)* | Đọc header, tín hiệu định dạng 212/16, chú thích MIT; ghép đoạn ST của European ST-T | numpy |
| `core/coronary.py` *(mới)* | Bảng số đo từng chuyển đạo (ST, độ dốc, T, Q/R/S) và luật gợi ý vùng → động mạch | numpy, scipy, pandas, `processing` |
| `core/st_data.py` *(mới)* | Danh mục và nạp European ST-T / PTB-XL; xu hướng ΔST; phát hiện đoạn ST; so khớp với chuyên gia | numpy, pandas, `wfdb_io` |
| `tools/eval_st.py` *(mới)* | Đánh giá trên ECG thật, in ra số liệu của mục 4 | các module lõi |

## Nguồn dữ liệu đầu vào

3 nguồn của phần loạn nhịp đều quy về cùng một đầu vào: một mảng biên độ (mV) và tần số lấy mẫu fs. Phần ST dùng 2 nguồn riêng, đầu vào là ma trận (số mẫu × số chuyển đạo).

| Nguồn | Cách tạo tín hiệu | Có đỉnh R chuẩn? | fs |
| --- | --- | --- | --- |
| Bảng 1 bài báo | Mô phỏng: nhịp tim = số đỉnh R / 30 phút, SNR theo bảng; 102 = AF, 114 = ST chênh lên, còn lại = nhịp xoang | Có | 360 Hz |
| Kịch bản bệnh lý | Mô phỏng 11 kịch bản, nhịp tim và SNR do người dùng chọn | Có (trừ rung thất) | 360 Hz |
| File CSV | Đọc cột số do người dùng chọn; cắt theo độ dài; biên độ > 20 thì coi là đơn vị ADC và chia 200 | Không | Người dùng nhập, 50–2000 Hz |
| European ST-T *(phần ST)* | 12 Holter thật, 2 chuyển đạo, 2 giờ; header có chẩn đoán chụp mạch vành (RCA ×4, LAD ×4, LCX ×2, bình thường ×2) | Nhãn nhịp và 46 đoạn ST có giá trị cực đại do chuyên gia chú thích | 250 Hz |
| PTB-XL *(phần ST)* | 112 ECG thật, 12 chuyển đạo, 10 s; 6 nhóm: bình thường, nhồi máu trước / dưới / bên, thiếu máu ST-T trước / dưới | Nhãn chẩn đoán SCP (không có nhãn đỉnh R) | 500 Hz |

Thư mục `sample_data/` có 5 file CSV mẫu (cột `time_s`, `ecg_mv`, fs 360 Hz) xuất từ chính bộ mô phỏng để thử chức năng tải file. Thư mục `sample_data/st_db/` chứa dữ liệu PhysioNet ở định dạng WFDB gốc, kèm `README.md` (nguồn, giấy phép, cách chọn bản ghi) và `edb_catalog_90.csv` (danh mục đủ 90 bản ghi European ST-T để chọn tải thêm).

## Màn hình và điều hướng

App là một trang duy nhất, đọc từ trên xuống: thanh bên để nhập, khung cảnh báo và hàng chỉ số, bên dưới là bộ chọn 9 phần phân tích (mỗi lần hiện một phần). Khi ở phần **ST & động mạch vành**, khung cảnh báo và hàng chỉ số của tín hiệu 1 kênh được ẩn, thanh bên hiện ghi chú "các lựa chọn ở thanh bên không áp dụng".

| Vùng | Nội dung | Điều khiển |
| --- | --- | --- |
| Thanh bên | Nguồn tín hiệu, độ dài 10–60 s, bản ghi hoặc kịch bản hoặc file, nhịp tim, SNR, nhiễu, seed | Chọn nguồn, thanh trượt, hộp chọn, tải file |
| Khung cảnh báo | Mỗi cảnh báo: mức, tên, dấu hiệu, gợi ý, độ tin cậy; lưu ý không phải chẩn đoán | — |
| Hàng chỉ số | Nhịp tim TB, số đỉnh R, SDNN, RMSSD, QRS trung vị, ST trung vị | — |
| Phân tích từng bước *(mặc định)* | 7 bước từ DWT đến kết luận, mỗi bước có biểu đồ, chỉ số, nhận xét; bước 6 có bảng tiêu chí từng bệnh | Thanh trượt cửa sổ 10 s |
| ST & động mạch vành *(bản 2)* | PTB-XL: gợi ý vùng → động mạch, nhịp trung vị 12 chuyển đạo, cột ST so với ngưỡng, bảng vùng → động mạch, bảng số đo. Holter: 4 chỉ số so với chuyên gia, xu hướng ΔST, so sánh nhịp, bảng số đo | Chọn bộ dữ liệu, nhóm, bản ghi, đoạn ST |
| Tín hiệu ECG | Tín hiệu thô / sau lọc / gốc, đỉnh R, sóng P, phổ Welch | Cửa sổ, bật/tắt đường |
| Tiền xử lý DWT | SNR trước/sau lọc, năng lượng từng mức, hệ số theo thời gian | Cửa sổ |
| Biến đổi Hilbert | Quỹ đạo (Re z, Im z), chỉ số phân tán vòng, đường bao, tần số tức thời | Cửa sổ |
| PCA | Scree, PC1–PC2, chồng nhịp, 3 vector riêng, PCA trên đặc trưng | — |
| Nhịp tim (HRV) | Tachogram, Poincaré, bảng HRV, bảng đặc trưng từng nhịp | Tải CSV |
| Đánh giá phát hiện R | TP, FN, FP, SE, PP, F-m, MSE so với bài báo; chạy 14 bản ghi | Công tắc chạy hàng loạt |
| Bài báo 17 | Tóm tắt, kết luận bệnh dự đoán được, Bảng 1, biểu đồ FN/FP, 9 nhóm bệnh | — |

## Logic cảnh báo (mức khái niệm)

Mỗi bệnh là một **luật**: vài tiêu chí đo được từ tín hiệu, nối bằng VÀ / HOẶC. Luật thỏa thì phát cảnh báo; mọi luật đều trả về bảng tiêu chí dù thỏa hay không, để hiển thị ở bước 6. Các luật chạy theo thứ tự cố định vì một số luật phụ thuộc kết quả luật trước.

| Thứ tự | Luật | Tín hiệu chính | Mức | Phụ thuộc luật khác |
| --- | --- | --- | --- | --- |
| 1 | VF — rung thất | Phổ và độ nhọn tín hiệu (không dùng đỉnh R) | Cao | Nếu thỏa: dừng, bỏ qua mọi luật sau |
| — | Không đủ dữ liệu | < 3 nhịp hoặc < 4 s | Lưu ý | Nếu thỏa: dừng |
| 2 | CHB — block nhĩ-thất hoàn toàn | Nhịp chậm, PR thay đổi, số P > số QRS | Cao | — |
| 3 | SSS — ngưng xoang | Khoảng RR quá dài | Cao | — |
| 4 | AF — rung nhĩ | RR không đều, mất P ổn định | Cao | Không xét nếu có ngưng xoang |
| 5 | SA — loạn nhịp xoang | RR không đều nhưng P ổn định | Lưu ý | Không xét nếu có ngưng xoang hoặc PVC |
| 6 | PVC — ngoại tâm thu thất | Nhịp đến sớm + QRS rộng | Lưu ý; Cao nếu > 20% số nhịp | Có AF thì thêm điều kiện ngoại lai PCA |
| 7 | LBBB — block nhánh trái | QRS nền ≥ 120 ms | Lưu ý | Không xét nếu có CHB |
| 8 | ISCH — thiếu máu cơ tim | Đoạn ST lệch (đo tại J+60 từ bản 2) | Cao | Chỉ xét khi QRS hẹp |
| 9 | CHF — gợi ý suy tim | Nhịp nhanh, HRV rất thấp, điện thế thấp | Lưu ý | — |
| 10 | BRADY / TACHY | Nhịp tim < 60 / > 100 bpm | Lưu ý | BRADY không xét nếu có CHB |
| 11 | NSR — bình thường | Không luật nào ở trên thỏa | Bình thường | Phụ thuộc tất cả |

Một tín hiệu có thể nhận nhiều cảnh báo cùng lúc (ví dụ SSS kèm nhịp chậm). Ngưỡng cụ thể của từng tiêu chí nằm ở phần Detail design.

## Logic gợi ý vùng → động mạch (mức khái niệm, bản 2)

Mỗi chuyển đạo "nhìn" một vùng cơ tim. Một thay đổi chỉ được tính khi xuất hiện ở **ít nhất 2 chuyển đạo liền kề** trong cùng vùng. Mỗi vùng có thể nhận 3 loại gợi ý, xếp theo mức độ:

| Loại gợi ý | Dấu hiệu | Mức | Ý nghĩa |
| --- | --- | --- | --- |
| Tổn thương cấp | ST chênh lên tại điểm J | Cảnh báo cao | Dạng thường gặp khi một nhánh vành bị tắc |
| Dấu vết nhồi máu cũ | Sóng Q bệnh lý | Cần lưu ý | Vùng cơ tim đã từng bị nhồi máu |
| Thay đổi kiểu thiếu máu | ST chênh xuống ngang/dốc xuống hoặc T âm (khi không có ST chênh lên) | Theo dõi | ST chênh xuống ít có giá trị định vị động mạch |

| Vùng | Chuyển đạo | Động mạch hay gặp | Quy tắc phân biệt thêm |
| --- | --- | --- | --- |
| Vách – thành trước | V1–V4 | LAD | — |
| Thành dưới | II, III, aVF | RCA (đa số) hoặc LCX | ST III > ST II hoặc soi gương ở I/aVL → nghiêng về RCA; kèm ST chênh lên vùng bên → nghiêng về LCX |
| Thành bên | I, aVL, V5, V6 | LCX hoặc nhánh chéo của LAD | — |
| Thành sau | ST chênh xuống V1–V3 đơn độc | LCX hoặc RCA | Gợi ý đo thêm V7–V9 |
| Lan toả | ST chênh lên aVR + ST chênh xuống ≥ 6 chuyển đạo | Thân chung / nhiều nhánh | — |

Holter 2 kênh không đủ để định vị: app chỉ ghi vùng mà mỗi kênh phản ánh và theo dõi xu hướng ST theo thời gian.

## Quyết định thiết kế và đánh đổi

| Quyết định | Lý do | Đánh đổi |
| --- | --- | --- |
| Tái tạo tín hiệu bằng mô phỏng tổng hàm Gauss | Bài báo không có tín hiệu thô; đề bài yêu cầu "data mẫu nằm trong bài báo" | Có đỉnh R chuẩn để đánh giá, nhưng tín hiệu quá "sạch" so với ECG thật |
| Cảnh báo bằng luật ngưỡng, không dùng học máy | Không có dữ liệu gắn nhãn để huấn luyện; luật giải thích được từng bước | Ngưỡng tự đặt, nhạy với nhiễu và cách đo |
| Mỗi luật trả về bảng tiêu chí, kể cả khi không thỏa | Người đọc thấy vì sao có hoặc không có cảnh báo | Code dài hơn; phải giữ tiêu chí hiển thị và điều kiện thật trùng nhau |
| Đặt tên "dự đoán, cảnh báo" thay cho "chẩn đoán" | Luật trên 1 chuyển đạo không đủ cơ sở chẩn đoán | — |
| Dùng dải QRS tái tạo từ hệ số DWT (~5–40 Hz) để dò đỉnh R | Bám quy trình DWT của bài báo, không thêm bộ lọc riêng | Ranh giới dải phụ thuộc fs và số mức phân rã |
| PCA trên cửa sổ nhịp −0.25 … +0.45 s | Phát hiện nhịp lạc hình thái, đúng tinh thần công thức (4) | Bài báo dùng PCA để giảm đặc trưng; app dùng thêm cho ngoại lai, không có trong bài |
| Cache bằng `st.cache_data`, không database | Đề bài yêu cầu không cần database | Không lưu lịch sử phân tích; cache mất khi tắt server |
| Module lõi tách khỏi Streamlit | Kiểm thử và tái sử dụng dễ | — |
| *(Bản 2)* Thêm kênh `filtered_st` thay vì sửa kênh `filtered` | Giữ nguyên quy trình của bài báo cho dò R và PCA, đồng thời đo ST trên tín hiệu ít méo | Hai kênh sau lọc, người đọc cần biết số đo nào lấy từ kênh nào |
| *(Bản 2)* Đỉnh R chung cho mọi chuyển đạo | Một chuyển đạo xấu (QRS nhỏ, T cao) không làm hỏng mốc thời gian | Lệch vài ms giữa các chuyển đạo; không đáng kể với đo ST |
| *(Bản 2)* Tự viết bộ đọc WFDB thay vì cài thư viện `wfdb` | Không thêm phụ thuộc; chỉ cần định dạng 212, 16 và chú thích MIT | Không hỗ trợ định dạng khác (310, 311, nhiều đoạn) |
| *(Bản 2)* Chỉ tải một phần dữ liệu (82 MB) | Đủ để kiểm chứng; toàn bộ European ST-T là 465 MB, PTB-XL 3 GB | Tập kiểm định nhỏ, dễ khớp quá |
| *(Bản 2)* Luật vùng → động mạch theo hướng dẫn quốc tế, không học máy | Giải thích được, có nguồn | Độ nhạy trung bình (40–65 %) |

@@PAGEBREAK

# 3. Detail design

## Cấu trúc thư mục và cách chạy

```
ecg_app/
  app.py                 giao diện Streamlit
  requirements.txt       streamlit>=1.57, numpy, scipy, pandas, altair, PyWavelets
  README.md
  .streamlit/config.toml primaryColor #e03131, server.headless = true
  core/
    paper_data.py  synth.py  processing.py  diagnosis.py  charts.py
    wfdb_io.py  coronary.py  st_data.py          (bản 2)
  tools/
    eval_st.py           đánh giá trên ECG thật (bản 2)
  sample_data/           5 file CSV mẫu (time_s, ecg_mv, fs 360 Hz)
    st_db/               ECG thật PhysioNet, 82 MB (bản 2)
      README.md  edb_catalog_90.csv
      edb/               12 bản ghi × (.hea .dat .atr)
      ptbxl/             ptbxl_database.csv  scp_statements.csv
                         selection.csv  records500/ (112 bản ghi)
  docs/                  tài liệu này, ST_review.md
```

Chạy: `pip install -r requirements.txt` rồi `streamlit run app.py` trong thư mục `ecg_app`, mở http://localhost:8501. Đã chạy trên Python 3.14, Streamlit 1.66, Windows 11.

Tần số lấy mẫu mặc định **fs = 360 Hz** (giống MIT-BIH); mọi tham số thời gian bên dưới tính bằng giây rồi nhân fs, nên đúng với fs khác.

## paper_data — dữ liệu trích từ bài báo

| Tên | Kiểu | Nội dung |
| --- | --- | --- |
| `PAPER` | dict | Tên bài, tác giả, hội nghị, fs = 360, SE = PP = F-m = 99.88, MSE = 0.0766, PCA giảm 31.77% đặc trưng |
| `TABLE_1` | DataFrame 14 dòng | `record, actual_r_peaks, tp, fn, fp, snr_db` cho bản ghi 100–109, 111–114 |
| `RECORD_MINUTES` | float | 30.0 — dùng để đổi số đỉnh R ra nhịp tim |
| `RECORD_NOTES` | dict | 102 → `af` (hình 5), 114 → `ischemia` (hình 6) |
| `ARRHYTHMIA_CLASSES` | dict | 9 mã nhóm bệnh và tên tiếng Việt |
| `table_with_metrics()` | hàm | Thêm cột `hr_bpm`, `se_pct`, `pp_pct`, `fm_pct`, `mse`, `profile` |

Công thức (5)–(8) của bài báo, dùng chung cho Bảng 1 và đánh giá trong app:

@@FORMULA SE = TP / (TP + FN)      PP = TP / (TP + FP)      F-m = 2·PP·SE / (PP + SE)      MSE = (N_thực − TP)² / N_thực

## synth — mô phỏng ECG

`generate(scenario, duration=20, fs=360, hr=None, snr_db=15, baseline_wander=True, powerline=True, seed=0) → SyntheticECG`

`SyntheticECG` gồm: `fs`, `clean` (tín hiệu sạch), `noisy` (đã thêm nhiễu), `r_peaks` (chỉ số mẫu đỉnh R chuẩn), `beat_types` (N, V, L, E), `scenario`.

**Mô hình nhịp:** mỗi sóng là một hàm Gauss `(lệch so với R [s], biên độ [mV], độ rộng σ [s])`; vị trí sóng T co giãn theo √RR (kiểu Bazett).

| Sóng | Tham số (lệch, biên độ, σ) |
| --- | --- |
| P | (−0.20, 0.15, 0.025) |
| QRS thường | Q (−0.035, −0.12, 0.010) · R (0, 1.20, 0.011) · S (0.035, −0.28, 0.011) |
| T thường | (0.27, 0.32, 0.055) |
| QRS / T của PVC | (0, 1.55, 0.030), (0.075, −0.50, 0.030) / T (0.34, −0.45, 0.070) |
| QRS / T của LBBB | 3 sóng rộng σ 0.015–0.020 / T âm (0.32, −0.25, 0.070) |
| Nhịp thoát thất (CHB) | (0, 1.10, 0.022), (0.055, −0.35, 0.022) |
| ST chênh lên (ISCH) | (0.10, 0.24, 0.040) |

**11 kịch bản:**

| Kịch bản | Nhịp mặc định (bpm) | Nhịp điệu và hình thái |
| --- | --- | --- |
| normal | 72 | RR dao động hô hấp 3% + nhiễu 2% |
| bradycardia | 46 | Như normal |
| tachycardia | 122 | Như normal |
| af | 95 | RR ngẫu nhiên × 0.62–1.42, không sóng P, sóng f 6 Hz biên độ 0.07 mV |
| pvc | 76 | Nhịp thứ k có k > 1 và k mod 4 = 3 là PVC; RR trước × 0.62, nghỉ bù × 1.38 |
| lbbb | 80 | QRS rộng, T ngược hướng |
| ischemia | 70 | Thêm sóng ST chênh lên |
| sss | 52 | Khoảng 1/8 số nhịp bị ngưng 2.4–3.2 s |
| chb | 36 | Nhĩ đập riêng 78 bpm (chỉ sóng P), thất đập nhịp thoát độc lập |
| chf | 98 | RR gần như cố định (nhiễu 0.6%), biên độ QRS × 0.42 |
| vf | — | Dao động ~5 Hz biên độ thay đổi, không có QRS, không có đỉnh R chuẩn |

**Nhiễu:** nhiễu trắng với phương sai = phương sai tín hiệu / 10^(SNR/10); trôi đường nền 0.18 mV · 0.22 Hz + 0.10 mV · 0.05 Hz; điện lưới 0.03 mV · 50 Hz. Seed cố định cho cùng một tín hiệu.

## processing — xử lý tín hiệu

`analyze(x, fs) → dict` là hàm duy nhất app gọi; nó trừ trung vị khỏi tín hiệu rồi gọi lần lượt các hàm dưới đây.

| Hàm | Làm gì | Tham số chính |
| --- | --- | --- |
| `dwt_denoise` | Phân rã wavelet db4; bỏ hệ số xấp xỉ (khử trôi nền); lấy ngưỡng garrote các hệ số chi tiết; tái tạo riêng dải QRS. Bản 2: thêm kênh `filtered_st` chỉ lấy ngưỡng các mức có biên dưới ≥ `ST_SAFE_HZ`, giữ nguyên các mức thấp hơn | Số mức = ceil(log₂ fs) = 9 ở 360 Hz (giới hạn bởi độ dài); σ = trung vị\|D1\| / 0.6745; λ = σ√(2 ln N); dải QRS = các mức có biên trên > 5 Hz và biên dưới < 40 Hz; `ST_SAFE_HZ` = 15 Hz |
| `hilbert_features` | Tín hiệu giải tích z = x + jH{x}: đường bao, pha, tần số tức thời | — |
| `qrs_envelope` *(bản 2)* | Đạo hàm dải QRS → đường bao Hilbert → làm mượt; trả thêm \|đạo hàm\| làm độ dốc | Làm mượt 80 ms |
| `pick_r_peaks` *(bản 2)* | Ngưỡng thích nghi → tinh chỉnh 2 bước → loại sóng T → gộp đỉnh gần | Ngưỡng = max(0.30 × cực đại cục bộ 2.5 s, 0.15 × phân vị 99); ứng viên cách ≥ 250 ms. Tinh chỉnh: cực đại \|dải QRS\| trong ±80 ms, rồi cực đại \|x\| từ −80 ms đến +40 ms (`R_FINE_S` = 0.04). Loại T: cách R trước < max(360 ms, `T_REJECT_RR` × RR trung vị 8 nhịp) VÀ độ dốc < `T_REJECT_SLOPE` × độ dốc trung vị 8 nhịp, với `T_REJECT_RR` = 0.5, `T_REJECT_SLOPE` = 0.6. Gộp đỉnh cách < 200 ms, giữ đỉnh dốc hơn |
| `detect_r_peaks` | `qrs_envelope` rồi `pick_r_peaks` trên 1 kênh | Bản 1 tinh chỉnh thẳng về \|x\| lớn nhất trong ±80 ms nên bị sóng T cao "hút" (xem mục 4) |
| `isoelectric_level` *(bản 2)* | Mức đẳng điện cho đo ST: trung bình 20 ms phẳng nhất (tổng \|đạo hàm\| nhỏ nhất) trong R − 120 … R − 40 ms | Nếu nhịp quá sát đầu tín hiệu: dùng R − 100 … R − 70 ms |
| `st_measure` *(bản 2)* | Đo ST trên `filtered_st` từ điểm J | ST tại J+60 ms, hoặc J+40 ms khi RR < 0.6 s; mỗi mức là trung bình 5 mẫu; độ dốc = (ST tại J+80 − ST tại J) / 80 ms |
| `detect_p_waves` | Tìm sóng P ngoài vùng QRS–T | Lọc thông thấp Butterworth bậc 3, 15 Hz; che từ R − 90 ms đến R + min(0.45, max(0.22, RR sau − 0.26)) s; độ nổi ≥ max(0.045 mV, 5.5% biên độ R) |
| `beat_features` | 11 đặc trưng cho mỗi nhịp (kèm số thứ tự, chỉ số mẫu, thời điểm) | Xem bảng ngay dưới |
| `beat_matrix` | Cắt mỗi nhịp thành một vector | Cửa sổ −0.25 … +0.45 s quanh R (252 mẫu ở 360 Hz) |
| `pca` | Cov = XᶜXᶜᵀ/(N−1), phân rã trị riêng, giữ k PC đạt ≥ 95% phương sai; tính SPE và T² | var_keep = 0.95 |
| `feature_pca` | PCA trên 10 đặc trưng đã chuẩn hóa, báo % giảm chiều (so với 31.77% của bài báo) | Cần ≥ 5 nhịp |
| `match_peaks` | So khớp đỉnh phát hiện với đỉnh chuẩn, tính TP, FN, FP, SE, PP, F-m, MSE | Dung sai ±75 ms |
| `snr_db` | SNR = 10 log₁₀(Σ sạch² / Σ nhiễu²) | — |
| `median_beat` *(bản 2)* | Nhịp trung vị theo từng mẫu | Cửa sổ −0.30 … +0.55 s quanh R |
| `analyze_multilead(sig, fs, leads)` *(bản 2)* | DWT từng kênh; cộng đường bao, độ dốc, \|dải QRS\|, \|x\| của mọi kênh (mỗi kênh chia cho phân vị 99 của nó); `pick_r_peaks` trên tổng để có đỉnh R chung; rồi `beat_features` và nhịp trung vị cho từng kênh | Trả về `r_peaks`, `per_lead[kênh]` (features, filtered_st, median_beat, median_qrs…), `median_pre_s` = 0.30 |

**Đặc trưng từng nhịp** (mỗi dòng của `features`):

| Đặc trưng | Cách đo |
| --- | --- |
| `rr_prev_s`, `rr_next_s` | Khoảng tới đỉnh R trước / sau |
| Đường đẳng điện (gốc đo R, T) | Trung bình tín hiệu từ R − 100 ms đến R − 70 ms |
| `r_amp_mv` | Biên độ tại R trừ đường đẳng điện |
| `qrs_width_s` | Độ rộng vùng đường bao dải QRS > 25% đỉnh, tìm trong ±150 ms |
| Điểm J *(bản 2)* | Cuối vùng đường bao > 25% ở trên, giới hạn trong R + 20 … R + 160 ms; `j_offset_s` = J − R |
| `st_dev_mv` | **Bản 2:** ST tại J+60 ms (J+40 khi RR trước < 0.6 s) trên `filtered_st`, trừ `iso_mv`. *Bản 1: trung bình R+60…90 ms trừ đường đẳng điện cố định* |
| `st_j_mv`, `st_slope_mv_s`, `st_point_s`, `iso_mv` *(bản 2)* | ST tại J; độ dốc ST (mV/s); vị trí điểm đo so với R; mức đẳng điện (đoạn PR phẳng nhất) |
| `t_amp_mv` | Giá trị có \|biên độ\| lớn nhất trong R + 150 … R + 420 ms |
| `has_p`, `pr_s` | Có sóng P trong R − 300 … R − 110 ms không; PR = khoảng từ P gần nhất tới R |
| `hilbert_env_peak`, `inst_freq_qrs_hz`, `beat_energy` | Đỉnh đường bao, tần số tức thời TB và năng lượng trong R ± 50 ms |
| `pca_outlier`, `template_corr` | Ngoại lai nếu (z-score bền vững của SPE hoặc T² > 5 VÀ sai lệch tương đối so với nhịp trung vị > 0.15) HOẶC tương quan với nhịp trung vị < 0.85 |

**Đặc trưng toàn cục** (cho luật VF và tab Hilbert): kurtosis của tín hiệu sau lọc; phổ Welch cửa sổ 4 s; tần số trội trong 1–15 Hz; tỉ lệ năng lượng trong ±1 Hz quanh tần số trội; chỉ số phân tán vòng Hilbert = trung bình \|Z − Z̄\| / trung bình \|Z̄\| trên các nhịp.

## diagnosis — luật cảnh báo

`diagnose(result) → (findings, hrv, feats, checks)`: nhận dict từ `analyze`, trả về cảnh báo, chỉ số HRV, bảng đặc trưng có nhãn N/V, và danh sách kiểm tra tiêu chí của 12 luật.

**Cấu trúc dữ liệu:**

| Kiểu | Trường | Ghi chú |
| --- | --- | --- |
| `Finding` | `code, name, level, confidence, evidence, advice` | `level` ∈ normal / warning / danger, hiển thị là Bình thường / Cần lưu ý / Cảnh báo cao |
| `Criterion` | `label, value, threshold, met, note, excl` | `excl = True`: điều kiện loại trừ, không tính vào điểm dấu hiệu |
| `RuleCheck` | `code, name, logic, mechanism, criteria, triggered`; thuộc tính `score` | `score` = số dấu hiệu thỏa / tổng dấu hiệu (bỏ tiêu chí loại trừ) |

**Hàm phụ:**

- `hrv_metrics`: tính trên khoảng NN (bỏ nhịp PVC và nhịp ngay sau nó). Nhịp tim TB = 60 / RR trung bình (mọi nhịp); SDNN, RMSSD, pNN50, CV, SD1, SD2 tính trên NN.
- `rr_thresholds`: RR trung vị; đến sớm = 0.85 × trung vị; nghỉ bù = 1.15 × trung vị; ngưng = max(2 s, 1.8 × trung vị).
- `classify_beats`: nhịp V nếu đến sớm VÀ QRS > max(120 ms, 1.25 × QRS trung vị) VÀ (không có P HOẶC ngoại lai PCA HOẶC nghỉ bù).

Các chỉ số hình thái (P, PR, QRS, ST, biên độ R) lấy **trung vị trên các nhịp N**.

**Bảng ngưỡng từng luật** (theo thứ tự chạy; *loại trừ* = điều kiện không tính điểm):

| Luật | Tiêu chí và ngưỡng | Kết hợp | Mức / độ tin cậy gán sẵn |
| --- | --- | --- | --- |
| VF | (1) kurtosis < 4 · (2) tần số trội 3–8.5 Hz · (3) năng lượng ±1 Hz quanh tần số trội > 35% | (1) VÀ (2) VÀ (3); thỏa thì dừng | Cao / cao |
| Không đủ dữ liệu | < 3 nhịp hoặc < 4 s | thỏa thì dừng | Lưu ý / thấp |
| CHB | (1) nhịp < 50 bpm · (2) độ lệch PR > 40 ms · (3) số P > 1.15 × số QRS và P trước QRS < 70% · (4) *loại trừ:* số P ≥ 0.5 × số QRS · (5) nhịp thoát: < 45 bpm, QRS ≥ 120 ms, số P ≥ 0.8 × số QRS, P trước QRS < 80% | (1) VÀ [((2) HOẶC (3)) VÀ (4) HOẶC (5)] | Cao / trung bình |
| SSS | (1) RR dài nhất > max(2 s, 1.8 × RR trung vị) | (1) | Cao / trung bình |
| AF | (1) CV > 10% · (2) RMSSD / RR trung vị > 8% · (3) 1.4826 × MAD / trung vị > 7% · (4) P trước QRS < 40% hoặc độ lệch PR > 30 ms · (5) *loại trừ:* không có ngưng xoang | tất cả VÀ | Cao / cao nếu CV > 15%, còn lại trung bình |
| SA | (1) RR không đều (cả 3 tiêu chí RR của AF) · (2) P ≥ 40% và độ lệch PR ≤ 30 ms · (3), (4) *loại trừ:* không ngưng xoang, không PVC | tất cả VÀ | Lưu ý / thấp |
| PVC | Mỗi nhịp: (1) đến sớm · (2) QRS rộng · (3) không P / ngoại lai PCA / nghỉ bù · (4) nếu đang có AF: bắt buộc ngoại lai PCA; cảnh báo khi ≥ 1 nhịp thỏa | mỗi nhịp VÀ | Cao nếu > 20% số nhịp, còn lại Lưu ý / cao nếu ≥ 2 nhịp. Báo thêm nhịp đôi (N V N V) hoặc nhịp ba (N N V N N V) |
| LBBB | (1) QRS trung vị ≥ 120 ms · (2) *loại trừ:* không có CHB | (1) VÀ (2) | Lưu ý / trung bình |
| ISCH | (1) *loại trừ:* QRS < 120 ms · (2) ST trung vị tại J+60 ms (J+40 khi nhịp > 100) ≥ +0.10 mV hoặc ≤ −0.08 mV | (1) VÀ (2) | Cao / trung bình |
| CHF | (1) nhịp > 90 bpm · (2) SDNN < 20 ms · (3) biên độ R trung vị < 0.6 mV · (4) *loại trừ:* ≥ 10 nhịp | tất cả VÀ | Lưu ý / thấp |
| BRADY | (1) nhịp < 60 bpm · (2) *loại trừ:* không có CHB | (1) VÀ (2) | Lưu ý / cao |
| TACHY | (1) nhịp > 100 bpm | (1) | Lưu ý / cao |
| NSR | Không luật nào ở trên kích hoạt; bảng hiển thị 6 tiêu chí tham khảo (60–100 bpm, CV ≤ 10%, P ≥ 60%, QRS < 120 ms, ST trong −0.08…+0.10 mV, không PVC/ngưng) | — | Bình thường / cao |

Tên có hậu tố "xoang" (ví dụ "Nhịp chậm xoang") khi ≥ 60% nhịp N có sóng P. Mức và độ tin cậy là hằng số viết trong code, không phải xác suất tính toán.

## wfdb_io — đọc dữ liệu PhysioNet (bản 2)

| Hàm | Làm gì | Chi tiết |
| --- | --- | --- |
| `read_header(path)` | Đọc file .hea | Số kênh, fs, số mẫu; mỗi kênh: file, định dạng, gain (ADC/mV), baseline, tên chuyển đạo; các dòng chú thích `#` (tuổi, giới, chẩn đoán) |
| `read_record(base, start, length)` | Đọc tín hiệu, đổi ra mV = (ADC − baseline) / gain | Định dạng 212 (2 mẫu 12 bit trong 3 byte, European ST-T) và 16 (int16 little-endian, PTB-XL); trả về `Record(name, fs, signal[mẫu × kênh], leads, comments)` |
| `read_annotations(path)` | Đọc chú thích MIT (.atr) | Mỗi từ 16 bit: 6 bit mã + 10 bit khoảng cách. Mã đặc biệt: 59 SKIP (khoảng cách 32 bit), 63 AUX (chuỗi kèm theo), 62 CHN, 60/61 NUM/SUB |
| `st_episodes(ann, n)` | Ghép đoạn ST của European ST-T | `(ST1+` mở đoạn ở kênh 1 chiều chênh lên; `ST1+)` đóng đoạn; `AST1+200` = cực đại +200 µV. Trả về kênh, chiều, mẫu bắt đầu/kết thúc, vị trí và giá trị cực đại |

## coronary — gợi ý vùng → động mạch (bản 2)

`analyze_12lead(sig, fs, leads, sex, age)` gọi `processing.analyze_multilead`, rồi `lead_table` và `assess`. Tên chuyển đạo được chuẩn hoá: AVR → aVR, MLIII/D3 → III, MLI → I.

**Hình thái QRS trên nhịp trung vị** (`_qrs_morphology`): khởi đầu và kết thúc QRS là nơi đường bao Hilbert của dải QRS cắt 25% đỉnh (tìm trong R ± 120 ms). Mốc 0 là mức tại điểm khởi đầu QRS. R = giá trị dương lớn nhất, S = giá trị âm nhỏ nhất trong QRS. QS khi R < 0.05 mV và S ≤ −0.3 mV. Q là đoạn âm liên tục ngay trước khi tín hiệu đi lên tạo sóng R; độ sâu và độ rộng (ms) đo trên đoạn đó.

**Bảng số đo từng chuyển đạo** (`lead_table`, trung vị trên các nhịp) và ngưỡng:

| Cột | Điều kiện đạt |
| --- | --- |
| `STE` (ST chênh lên) | ST tại J ≥ ngưỡng: 0.10 mV; riêng V2–V3: 0.20 mV (nam ≥ 40 tuổi), 0.25 mV (nam < 40), 0.15 mV (nữ) |
| `STD` (ST chênh xuống) | ST tại J+60 ≤ −0.05 mV VÀ ST tại J ≤ −0.03 mV VÀ độ dốc ≤ 0.5 mV/s (ngang hoặc dốc xuống) |
| `TWI` (T âm) | R ưu thế (R ≥ 0.3 mV và R ≥ \|S\|) VÀ T ≤ −0.1 mV; không xét ở aVR |
| `Q` (Q bệnh lý) | V2–V3: QS hoặc (Q ≥ 20 ms và ≥ 0.05 mV). Chuyển đạo khác: QS hoặc (Q ≥ 30 ms và ≥ 0.1 mV). Không xét ở aVR, V1 |

**Liền kề** (`CONTIG`): V1–V2, V2–V3, V3–V4, V4–V5, V5–V6, I–aVL, II–aVF, III–aVF, II–III, I–V6, aVL–V5. Một dấu hiệu tính cho vùng khi có ít nhất một cặp liền kề cùng đạt, cả hai nằm trong vùng.

Hàm `assess(tab)` trả về danh sách `TerritoryFinding(code, territory, artery, level, pattern, leads, evidence)`:

| Mã | Điều kiện | Mức |
| --- | --- | --- |
| `STE_ANT` / `STE_INF` / `STE_LAT` | Cặp liền kề có STE trong vùng; ghi thêm soi gương (STD ở chuyển đạo ngoài vùng) và quy tắc RCA/LCX cho thành dưới | high (Cảnh báo cao) |
| `Q_ANT` / `Q_INF` / `Q_LAT` | Cặp liền kề có Q bệnh lý | medium (Cần lưu ý) |
| `ISC_ANT` / `ISC_INF` / `ISC_LAT` | Cặp liền kề có STD hoặc TWI, và vùng không có STE | low (Theo dõi) |
| `POST` | STD ở ≥ 2 trong V1–V3 và không có `STE_ANT` | medium |
| `LM` | aVR có ST tại J ≥ 0.1 mV VÀ ST tại J+60 ≤ −0.1 mV ở ≥ 6 chuyển đạo khác | high |

## st_data — dữ liệu và xu hướng ST (bản 2)

| Hàm | Làm gì | Tham số |
| --- | --- | --- |
| `edb_catalog()`, `ptbxl_catalog()` | Danh mục bản ghi đã tải: chuyển đạo, động mạch hẹp, chẩn đoán; nhóm PTB-XL | Đọc header và `selection.csv` |
| `load_edb(record)`, `load_ptbxl(file)` | Nạp tín hiệu (và đoạn ST chuyên gia với EDB) | — |
| `st_trend(ml)` | ΔST từng nhịp = ST − trung vị ST của 30 s đầu; làm trơn bằng trung vị trượt | Cửa sổ ≈ 30 s (số nhịp = 30 / RR trung vị), căn giữa |
| `detect_st_episodes(trend)` | Đoạn có \|ΔST làm trơn\| ≥ 0.1 mV, gộp khoảng hở < 30 s, giữ đoạn dài ≥ 30 s; tách chiều chênh lên / chênh xuống | `thr` = 0.10 mV, `min_s` = 30 s, `gap_s` = 30 s |
| `episode_agreement(expert, detected)` | Độ nhạy = đoạn chuyên gia có đoạn app chồng lên; PP = đoạn app có đoạn chuyên gia chồng lên | Khớp khi cùng chuyển đạo, cùng chiều và chồng thời gian |

## charts và app — giao diện

**charts:** mỗi hàm nhận dữ liệu đã tính và trả về một biểu đồ Altair; không tính toán lại tín hiệu. Màu cố định: xanh dương = tín hiệu sau lọc, xám = tín hiệu thô, đỏ = nhịp N, cam = nhịp V, tím = sóng P.

| Nhóm | Hàm |
| --- | --- |
| Tín hiệu | `ecg_chart`, `rpeak_chart` (đỉnh R đánh số, nhãn RR ms, tô vùng đến sớm/ngưng), `psd_chart` |
| DWT | `band_energy_chart`, `dwt_scalogram` |
| Hilbert | `hilbert_loop_chart`, `envelope_chart`, `inst_freq_chart` |
| PCA | `scree_chart`, `pc_scatter`, `beats_overlay`, `eigvec_chart` |
| Nhịp tim | `tachogram`, `poincare`, `rr_rule_chart` (kèm ngưỡng), `hr_band_chart` (vùng 60–100 bpm) |
| Hình thái | `beat_metric_chart` (QRS hoặc ST từng nhịp + ngưỡng), `median_beat_chart` (nhịp trung vị + vùng đo P, đẳng điện PR, QRS đến điểm J, điểm đo ST thật, T) |
| Cảnh báo, bài báo | `criteria_score_chart`, `paper_fnfp_chart` |
| ST & động mạch vành *(bản 2)* | `twelve_lead_chart` (lưới nhịp trung vị, vạch điểm J và điểm đo ST, màu theo kết luận chuyển đạo), `st_lead_bar_chart` (ST tại J và J+60 từng chuyển đạo, vạch ngưỡng), `st_trend_chart` (ΔST theo phút, đoạn chuyên gia và đoạn app), `beat_compare_chart` (nhịp tham chiếu so với nhịp trong đoạn ST); hàm phụ `lead_status` |

**app — trạng thái và cache:**

| Thành phần | Chi tiết |
| --- | --- |
| `run_synthetic(scenario, duration, hr, snr, blw, pl, seed)` | `@st.cache_data(max_entries=48)`: mô phỏng → `analyze` → `diagnose` |
| `run_upload(values, fs)` | `@st.cache_data(max_entries=8)`: `analyze` → `diagnose` |
| `read_csv(file)` | Tự nhận dấu phân cách; nếu không có dòng tiêu đề thì đặt tên `cot_0, cot_1…`; chỉ giữ cột số |
| `render_steps(start)` | Vẽ 7 bước của phần Phân tích từng bước, sinh nhận xét tự động từ các chỉ số |
| `render_summary()` | Khung cảnh báo và hàng chỉ số của tín hiệu 1 kênh; không gọi khi đang ở phần ST |
| `run_ptbxl(file, sex, age)` *(bản 2)* | `@st.cache_data(max_entries=24)`: nạp bản ghi → `coronary.analyze_12lead` |
| `run_edb(record)` *(bản 2)* | `@st.cache_data(max_entries=6)`: nạp Holter → `analyze_multilead` → xu hướng, đoạn ST, so khớp, bảng số đo. Chỉ giữ `filtered_st` và mức đẳng điện để cache nhẹ |
| `render_st_view()` *(bản 2)* | Vẽ phần ST & động mạch vành cho 2 bộ dữ liệu |
| Khóa widget | `source`, `record`, `scenario`, `hr_<kịch bản>`, `view`, `batch`; bản 2 thêm `st_src`, `ptb_grp`, `ptb_rec`, `edb_rec`, `edb_ep` |
| Cửa sổ hiển thị | 10 s (hoặc cả tín hiệu nếu ngắn hơn), thanh trượt bước 0.5 s |

Mỗi lần người dùng đổi một điều khiển, Streamlit chạy lại toàn bộ `app.py`; phần tính toán nặng được lấy từ cache nếu tham số không đổi, còn biểu đồ luôn được dựng lại.

## Xử lý lỗi và trường hợp biên

| Tình huống | Xử lý hiện tại |
| --- | --- |
| Chưa tải file CSV | Thông báo hướng dẫn, dừng trang |
| File không đọc được / không có cột số | Báo lỗi đỏ kèm nội dung lỗi, dừng trang |
| Biên độ file > 20 | Giả định đơn vị ADC, chia 200 và ghi chú ở thanh bên |
| Ít hơn 3 nhịp hoặc ngắn hơn 4 s | Cảnh báo "Không đủ dữ liệu để dự đoán" |
| Ít hơn 3 nhịp đầy đủ cửa sổ | Không chạy PCA; phần PCA và nhịp trung vị hiện thông báo |
| Rung thất (không có QRS) | Dừng sau luật VF; bước 2–5 hiện lưu ý đỉnh R không đáng tin; tab đánh giá R báo không có đỉnh chuẩn |
| File tải lên | Không có đỉnh R chuẩn, tab đánh giá R báo không tính được TP/FP/FN |
| Giá trị thiếu (NaN) | Hiển thị "—"; so sánh với NaN cho kết quả "không thỏa" |
| Chưa có thư mục `sample_data/st_db` *(bản 2)* | Phần ST hiện cảnh báo, hướng dẫn xem README để tải dữ liệu |
| Đoạn ST có < 3 nhịp trong cửa sổ so sánh *(bản 2)* | Không vẽ nhịp trung vị của cửa sổ đó |
| Chuyển đạo không dựng được nhịp trung vị *(bản 2)* | Bỏ khỏi lưới 12 chuyển đạo; số đo của chuyển đạo đó là NaN và không đạt ngưỡng nào |
| Nhịp quá sát đầu tín hiệu để tìm đoạn PR *(bản 2)* | Đẳng điện lùi về R − 100 … R − 70 ms |

**Chưa xử lý:** tần số lấy mẫu nhập sai so với file thật (mọi khoảng thời gian sẽ sai theo tỉ lệ); file có nhiều đoạn mất tín hiệu; đảo cực tính tín hiệu (đỉnh R âm) chỉ được xử lý một phần nhờ dùng \|x\| khi tinh chỉnh đỉnh.

## Kiểm thử

Kiểm thử luật và giao diện đã chạy, nhưng **đang nằm trong thư mục tạm của phiên làm việc, chưa nằm trong dự án**; dự án chưa có thư mục `tests/`. Riêng đánh giá trên ECG thật đã có trong dự án: `python tools/eval_st.py` (chạy trong `ecg_app`, khoảng 1 phút).

| Bộ kiểm thử | Phạm vi | Kết quả gần nhất |
| --- | --- | --- |
| Kiểm thử luật (gọi thẳng module lõi) | 11 kịch bản × 4 seed × SNR 20 và 12 dB; kiểm tra cảnh báo mong đợi có mặt, cảnh báo trùng luật kích hoạt, mọi biểu đồ dựng được | 88/88 đạt, 0 bỏ sót |
| Kiểm thử giao diện (Streamlit AppTest, không cần trình duyệt) | 8 phần giao diện, chế độ chạy hàng loạt, 11 kịch bản và 14 bản ghi | Không lỗi; cảnh báo đúng kỳ vọng cho mọi kịch bản và bản ghi |
| Kiểm thử chịu nhiễu (chạy trước khi tách bảng tiêu chí) | 11 kịch bản × 8 seed × 3 mức SNR, thấp nhất 5 dB | 2 lần bỏ sót CHB ở 5 dB; vài lần AF báo kèm PVC |
| Kiểm tra thủ công trên trình duyệt | Bố cục biểu đồ ở khung 1400 px, kịch bản PVC và bản ghi 100 | Đã sửa biểu đồ bị ép dẹt và nhãn bị ẩn |
| Hồi quy bản 2 (luật + dò R mô phỏng) | Chạy lại kiểm thử luật và Se/PP dò R của 10 kịch bản × 4 seed × SNR 20, 12, 6 dB, trước và sau khi sửa | Cảnh báo giống hệt; Se/PP 100% trừ LBBB ở 6 dB (99.79%, bản 1: 100% / 99.57%) |
| Giao diện bản 2 (AppTest) | 9 phần; phần ST với 6 nhóm × 3 bản ghi PTB-XL và 3 Holter (e0103, e0129, e0111) | Không lỗi |
| Đánh giá trên ECG thật (`tools/eval_st.py`) | Dò R, ΔST, đoạn ST trên European ST-T; vùng → động mạch trên PTB-XL | Xem AC-07 … AC-10 và mục 4 |
| Trình duyệt bản 2 | PTB-XL bản ghi nhồi máu thành trước; Holter e0103 | Đã sửa chú thích biểu đồ cột bị cắt và màu so sánh nhịp bị đảo |

**Nên bổ sung:**

- [ ] Đưa các script vào `ecg_app/tests/` dưới dạng pytest để chạy lại sau mỗi lần sửa.
- [ ] Kiểm định phần ST trên tập độc lập (chưa dùng để chỉnh tham số).
- [ ] Kiểm thử biên: tín hiệu phẳng, tín hiệu đảo cực, fs 125 Hz và 1000 Hz, file 1 cột không tiêu đề.

@@PAGEBREAK

# 4. Rà soát đoạn ST và động mạch vành (bản 2)

Mục này trả lời: *DWT và Hilbert sau khử nhiễu có giữ và đo đúng đoạn ST không, và có truy được bệnh động mạch vành không?* Toàn bộ số liệu trên ECG thật tái lập được bằng `python tools/eval_st.py`; bản Markdown đầy đủ ở `docs/ST_review.md`.

## Trả lời ngắn

| Câu hỏi | Kết luận |
| --- | --- |
| DWT khử nhiễu có làm méo ST? | **Ít.** Hụt 3–6% biên độ ST (riêng ST dốc lên tới 6–10%), sai số TB ≈ 0.02 mV, do ngưỡng garrote áp cả lên dải thấp chứa ST. Đã sửa bằng kênh `filtered_st`: sai số còn 0.004 mV |
| Hilbert có dò được ST? | Hilbert **chỉ dò đỉnh R**. Nhưng khi ST chênh lên mạnh, sóng T cao và bộ dò bản 1 **bắt nhầm T thành R** (e0129: chỉ 19–70% nhịp đúng), làm hỏng mọi phép đo ST phía sau. Đã sửa: tinh chỉnh 2 bước và loại sóng T |
| Đo ST có chuẩn không? | **Không.** R+60…90 ms thực chất là J+20…50 ms, sát QRS; đẳng điện đặt cố định. Đã sửa: J từ đường bao Hilbert, ST tại J+60, đẳng điện là đoạn PR phẳng nhất |
| Truy được động mạch vành? | **Từ 1 chuyển đạo thì không.** Cần 12 chuyển đạo. Module mới gợi ý vùng → động mạch: khớp nhãn PTB-XL 40–65% theo nhóm, 0/20 ECG bình thường bị báo nhầm. Mức **thử nghiệm** |

## Dữ liệu dùng để kiểm chứng

| Bộ dữ liệu | Đã tải | Dùng để |
| --- | --- | --- |
| European ST-T (Taddei 1992; ODC-By) | 12/90 Holter 2 giờ, 250 Hz, 2 kênh; hẹp 1 nhánh RCA ×4, LAD ×4, LCX ×2, mạch vành bình thường ×2 | So dò R với nhãn nhịp; so ΔST với 46 đoạn ST có giá trị cực đại do chuyên gia ghi; phát hiện đoạn ST |
| PTB-XL (Wagner 2020; CC-BY 4.0) | 112/21 799 ECG 12 chuyển đạo 10 s, 500 Hz; nhãn chắc chắn, đã người duyệt, loại LBBB/WPW/máy tạo nhịp/phì đại thất trái | So gợi ý vùng → động mạch với nhãn nhóm |

## DWT có giữ được ST? (mô phỏng, biết trước ST chuẩn)

ECG mô phỏng có ST lệch −0.3…+0.3 mV, 3 dạng (ngang, dốc xuống, dốc lên), nhịp 45/60/100 bpm, SNR 15 và 8 dB, kèm trôi nền và nhiễu 50 Hz. Chuẩn so sánh là ST tại J+60 đo trên tín hiệu sạch.

| Tiền xử lý (đo tại J+60) | Sai số TB tuyệt đối | Sai số lớn nhất | Biên độ giữ lại (ngang / dốc xuống / dốc lên) |
| --- | --- | --- | --- |
| DWT của bài báo (bỏ A9 + garrote mọi mức) | 0.016 mV | 0.091 mV | 97% / 98% / 94% |
| **DWT giữ dải thấp** (garrote chỉ dải ≥ 15 Hz) | **0.004 mV** | **0.013 mV** | 99% / 99% / 100% |
| Lọc chuẩn AHA (high-pass 0.67 Hz pha không) | 0.013 mV | 0.064 mV | 96% / 98% / 94% |

Bỏ hệ số xấp xỉ A9 (< 0.35 Hz ở 360 Hz) không hại ST, vì thấp hơn mức 0.67 Hz mà AHA chấp nhận cho bộ lọc pha không. Thủ phạm nhỏ là ngưỡng garrote trên dải thấp.

## Dò đỉnh R khi có ST bất thường (ECG thật)

92 cửa sổ 30 s quanh cực đại các đoạn ST (46 đoạn × 2 kênh), so với nhãn nhịp của European ST-T (dung sai 150 ms):

| Bộ dò | Se | PP | Cửa sổ tệ nhất (e0129, MLIII) |
| --- | --- | --- | --- |
| Bản 1 | 97.68% | 91.51% | Se 19%, PP 12% |
| **Bản 2** | **99.32%** | **95.93%** | Se 100% |

- Nguyên nhân: chuyển đạo MLIII của e0129 có QRS nhỏ dạng QS, trong khi sóng T cao tới 0.75 mV lúc ST chênh lên. Tinh chỉnh về \|x\| lớn nhất trong ±80 ms bị sóng T kéo đi.
- Riêng tinh chỉnh 2 bước đã nâng Se lên 99.3%; bước loại sóng T nâng PP từ 89.8% lên 95.9%.
- Tham số được quét trên cả mô phỏng và dữ liệu thật: cửa sổ loại T 0.5 × RR, ngưỡng độ dốc 60%, bán kính tinh chỉnh 40 ms. Cửa sổ ±60 / ±80 ms làm Se dữ liệu thật giảm còn 98.7% / 97.4%.

## Đo ST so với chuyên gia (46 đoạn ST)

ΔST = ST trong 30 s quanh cực đại đoạn − ST trong 30 s tham chiếu (ngoài mọi đoạn), so với số µV chuyên gia ghi:

| Phương pháp | r | Sai lệch TB | Sai số TB tuyệt đối | Đúng chiều và ≥ 0.08 mV |
| --- | --- | --- | --- | --- |
| Bản 1 (R+60…90 ms, bộ dò cũ) | 0.639 | −0.069 mV | 0.115 mV | 80% |
| **Bản 2** (J+60, `filtered_st`, dò R mới, đa kênh) | **0.957** | **−0.004 mV** | **0.055 mV** | **87%** |

Trên toàn bộ 12 Holter 2 giờ, app tự tìm đoạn ST (\|ΔST\| ≥ 0.1 mV kéo dài ≥ 30 s so với 30 s đầu): bắt được **39/46 đoạn chuyên gia (85%)**; 64% đoạn app báo trùng chuyên gia. Phần còn lại phần lớn do đổi tư thế / trục điện tim, chuyên gia loại còn app chưa.

## Gợi ý vùng → động mạch trên PTB-XL

"Khớp" = gợi ý đúng vùng của nhãn; với nhóm bình thường là không báo gì.

| Nhóm nhãn PTB-XL | n | Khớp | Dấu hiệu hay gặp nhất |
| --- | --- | --- | --- |
| Bình thường | 20 | **100%** | (không báo) |
| Nhồi máu thành trước | 20 | 50% | Q vùng trước (10), ST chênh lên vùng trước (3) |
| Nhồi máu thành dưới | 20 | 65% | Q vùng dưới (12), ST chênh lên vùng dưới (3) |
| Nhồi máu thành bên / sau | 12 | 50% | ST-T vùng bên (4), Q vùng bên (3) |
| Thiếu máu ST-T trước / bên | 20 | 65% | ST chênh xuống / T âm vùng bên (12) |
| Thiếu máu ST-T dưới | 20 | 40% | Vùng dưới (7) và vùng bên (7) ngang nhau |

- Đặc hiệu tốt, độ nhạy trung bình.
- Phần lớn nhồi máu trong PTB-XL là **nhồi máu cũ**, nhận ra qua sóng Q chứ không qua ST.
- Cách đo Q được chỉnh một lần trên chính tập này: mốc tại khởi đầu QRS. Trước khi chỉnh, 6/20 ECG bình thường bị báo Q giả. Cần kiểm định lại trên tập độc lập.

## Giới hạn

- Ngưỡng ST chênh lên áp dụng cho thay đổi **mới**; không có ECG cũ để so, nên tái cực sớm hoặc phì đại thất có thể bị báo.
- Vùng → động mạch là quy ước thống kê; giải phẫu mạch vành khác nhau giữa người (ưu thế phải / trái). Chỉ chụp mạch mới xác định được động mạch.
- Chưa xử lý block nhánh, máy tạo nhịp, WPW, phì đại thất trái (đã loại khỏi tập PTB-XL).
- Tập kiểm tra nhỏ (12 Holter, 112 ECG) và đã dùng một phần để chỉnh tham số. Ứng viên kiểm định độc lập: phần còn lại của PTB-XL, STAFF III (nong bóng có ghi động mạch bị tắc), Long-Term ST Database.
- Chưa loại đoạn ST do đổi tư thế (PP theo đoạn 64%).
