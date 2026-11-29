# Nguồn của ECG_App_Tai_lieu_thiet_ke.docx

- `ecg_docs.md`: nội dung tài liệu (markdown rút gọn; lệnh riêng `@@TITLE`, `@@SUBTITLE`, `@@PAGEBREAK`, `@@IMG file|chú thích`, `@@FORMULA`).
- `build.js`: chuyển `ecg_docs.md` thành .docx bằng thư viện `docx` (npm).
- `arch.png`, `flow.png`, `stflow.png`: hình 1–3. `arch2.html`, `stflow.html` là nguồn SVG của hình 1 và 3.

Dựng lại:

```powershell
npm install
node build.js ecg_docs.md ..\ECG_App_Tai_lieu_thiet_ke.docx
```

Vẽ lại hình từ HTML (Edge headless):

```powershell
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless=new --hide-scrollbars --window-size=1340,760 --screenshot="$PWD\arch.png" "file:///$PWD/arch2.html"
```
