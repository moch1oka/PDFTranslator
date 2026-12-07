# Changelog

## 0.1.0 (2026-12-08)

Bản đầu tiên.

- Pipeline PDF theo BallonsTranslator: phát hiện chữ (`pdftextlayer`, `mineru`, `ctd`,
  `windows_ocr_text`, `opencv_text`) → OCR (`windows_ocr`, `llm_ocr`) → xoá chữ (`opencv-tela`,
  `fill_bg`, `aot`, `lama_mpe`, `lama_large_512px`) → dịch → xếp chữ (không bao giờ giảm cỡ chữ) →
  vẽ lại bằng Times New Roman.
- Project lưu trong `<tên>.pdftrans.json`; giao diện sửa từng box, chạy lại từng bước, xuất PDF.
- Chế độ headless (`--headless --exec_pdfs`), chạy tiếp (`--continue`), QC (`basic`, `llm_checker`).
- Translator: `google` (mặc định), `deeplx_api` (tự bật DeepLX local), `papago`, `yandex_foswly`,
  `m2m100` (offline), `llm` (API kiểu OpenAI: glossary, history, vision), `copy_source`.
- Giữ nguyên box không cần dịch (số, ký hiệu, chữ đã là tiếng đích, tên riêng).
