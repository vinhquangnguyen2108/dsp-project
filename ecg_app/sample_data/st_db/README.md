# Dữ liệu ECG có ST bất thường (tư liệu tham khảo)

Tải từ PhysioNet ngày 27/11/2026. Dữ liệu giữ nguyên định dạng WFDB gốc; app đọc bằng `core/wfdb_io.py`
(không cần cài thư viện `wfdb`). Dung lượng ~83 MB.

## 1. European ST-T Database (`edb/`)

- Nguồn: https://physionet.org/content/edb/1.0.0/ — giấy phép **Open Data Commons Attribution v1.0 (ODC-By)**.
- Trích dẫn: Taddei A, Distante G, Emdin M, et al. *The European ST-T database: standard for evaluating systems
  for the analysis of ST-T changes in ambulatory electrocardiography.* Eur Heart J 1992;13:1164-1172.
- Holter 2 giờ, 250 Hz, 2 chuyển đạo. Mỗi bản ghi gồm `.hea` (header, có chẩn đoán chụp mạch vành),
  `.dat` (tín hiệu, định dạng 212) và `.atr` (nhãn nhịp + đoạn ST/T do 2 bác sĩ chú thích).
- Chú thích đoạn ST trong `.atr` (trường aux): `(ST1+` bắt đầu đoạn ST chênh lên ở kênh 1,
  `AST1+200` cực đại +200 µV so với mức tham chiếu, `ST1+)` kết thúc đoạn.
- 12/90 bản ghi đã tải, chọn theo động mạch hẹp một nhánh để đối chiếu vùng:

| Nhóm | Bản ghi |
|---|---|
| Hẹp 1 nhánh RCA | e0103, e0129, e0136, e0213 |
| Hẹp 1 nhánh LAD | e0111, e0127, e0151, e0205 |
| Hẹp 1 nhánh LCX | e0107, e0115 |
| Mạch vành bình thường (đau thắt ngực lúc nghỉ) | e0116, e0410 |

- `edb_catalog_90.csv`: danh mục đủ 90 bản ghi (chuyển đạo, chẩn đoán, động mạch hẹp) để chọn tải thêm.

## 2. PTB-XL (`ptbxl/`)

- Nguồn: https://physionet.org/content/ptb-xl/1.0.3/ — giấy phép **Creative Commons Attribution 4.0 (CC-BY 4.0)**.
- Trích dẫn: Wagner P, Strodthoff N, Bousseljot RD, et al. *PTB-XL, a large publicly available electrocardiography
  dataset.* Sci Data 2020;7:154.
- ECG 12 chuyển đạo, 10 giây, 500 Hz (`records500/`, định dạng 16).
- `ptbxl_database.csv`, `scp_statements.csv`: metadata gốc (21 799 bản ghi, mã chẩn đoán SCP-ECG).
- `selection.csv`: 112 bản ghi đã tải, chọn bản ghi có nhãn chắc chắn (likelihood 100, đã được người kiểm duyệt),
  một nhóm duy nhất, loại trừ LBBB / WPW / máy tạo nhịp / phì đại thất trái (làm sai lệch ST):

| Nhóm | Mã SCP | Số bản ghi |
|---|---|---|
| NORM — bình thường | NORM | 20 |
| ANT_MI — nhồi máu thành trước | AMI, ASMI, ALMI | 20 |
| INF_MI — nhồi máu thành dưới | IMI, ILMI, IPMI, IPLMI | 20 |
| LAT_MI — nhồi máu thành bên / sau | LMI, PMI | 12 (chỉ có chừng này bản ghi đạt điều kiện) |
| ISC_ANT — thiếu máu ST-T trước / bên | ISCA, ISCAL, ISCAS, ISCLA | 20 |
| ISC_INF — thiếu máu ST-T thành dưới | ISCIN, ISCIL | 20 |

Lưu ý: nhãn nhồi máu của PTB-XL phần lớn là **nhồi máu cũ** (biểu hiện bằng sóng Q, T âm), không phải ST chênh lên cấp.

Trích dẫn chung PhysioNet: Goldberger AL, et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 2000;101:e215-e220.
