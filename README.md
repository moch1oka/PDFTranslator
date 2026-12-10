# PDF Translator

Dịch PDF (mặc định Anh → Việt) theo cách của [BallonsTranslator](https://github.com/dmMaze/BallonsTranslator):
phát hiện chữ → OCR → xoá chữ gốc (inpaint) → dịch → xếp chữ vào box → vẽ lại lên PDF.
Mọi thứ lưu trong một file JSON cạnh PDF, sửa tay được trong giao diện rồi xuất lại bất cứ lúc nào.

Windows (đã test kỹ), Linux (chưa test). Python 3.12. Phiên bản 0.1.0, thay đổi xem
[CHANGELOG.md](CHANGELOG.md).

![So sánh các inpainter](docs/inpaint_compare.png)

## Cài đặt

Windows: chạy `scripts\install.bat`, xong thì mở bằng `launch_win.bat`. Python cài vào thư mục chương
trình, không đụng tới Python của máy.

| Cách | Lệnh | Môi trường |
|---|---|---|
| A (mặc định) | `scripts\install.bat` | Python 3.12 portable + pip + uv trong `python\`; máy không cần có Python |
| B | `scripts\install.bat -Method venv` | `.venv\` tạo từ Python 3.10+ có sẵn trên máy |

- PyTorch chọn theo máy: GPU NVIDIA thì bản CUDA (cu128, card cũ cu118), không thì CPU. Ép bản khác:
  `-Torch cpu|cu118|cu128`, bỏ qua: `-Torch none`.
- Cài mới từ web: tải riêng `scripts/install.ps1` rồi chạy
  `powershell -ExecutionPolicy Bypass -File install.ps1`; chương trình được tải về `.\PDFTranslator`
  (có git thì clone, không thì tải zip).
- Thư viện của từng module (torch, onnxruntime, manga-ocr, …) không cần cài trước: chọn module mà thiếu
  gói thì app tự `pip install` (Settings > General). Model tự tải về `data/models` lần đầu dùng.

Cài tay:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pdftranslator.utils.package_installer torch
```

Cập nhật: Settings > General > Updates (bản git: `git pull` an toàn; bản zip: tải release mới, bản cũ
sao lưu vào `data/last_version`). `config/`, `data/`, `fonts/` không bị đụng tới.

## Dùng nhanh

1. `launch_win.bat` (hoặc `python launch.py file.pdf`), mở PDF bằng Ctrl+O.
2. Chọn module ở **thanh dưới cùng**: Text detector, OCR, Inpaint, Translator, Quality checker. Nút
   bánh răng cạnh mỗi module để chỉnh tham số; ngôn ngữ nguồn/đích ở menu của Translator.
3. **F5** (Run pipeline): chọn trang, bật/tắt từng bước, rồi **Run**. **Continue** bỏ qua bước trang
   đã xong.
4. Bấm vào box để sửa chữ gốc / bản dịch ở bảng bên phải (Ctrl+Enter để áp dụng), hoặc dùng các nút
   **OCR box**, **Translate box**, **Refit**. Ctrl+T xem bản đã dịch.
5. **Ctrl+R** xuất PDF đã dịch.

Chuột phải một trang ở danh sách trang: chạy pipeline chỉ trang đó, hoặc bỏ trang (không dịch, không có
trong PDF xuất ra; khôi phục được).

### Sách scan

- PDF scan thường có sẵn **lớp OCR ẩn** (chữ chọn được nhưng hay sai dấu). Detector `pdftextlayer` lấy box
  từ lớp đó (nguồn `pdf_hidden`). Để đọc lại bằng OCR tốt hơn: chọn một module OCR (mặc định là
  `none_ocr`, không đọc gì) rồi trong hộp Run tick **OCR > "OCR boxes that already have text"**. Box mà
  OCR không đọc ra gì giữ chữ cũ.
- Scan không có lớp chữ: dùng detector `mineru` (hoặc `ctd`, `opencv_text`) rồi OCR.
- Một box đọc sai: chọn box, bấm **OCR box** (thanh dưới báo "text updated" / "same text as before").
  Có thể đổi sang OCR khác chỉ để đọc lại box đó.

### Phím tắt

| Phím | Việc |
|---|---|
| Ctrl+O / Ctrl+S / Ctrl+R | Mở PDF / lưu JSON / xuất PDF đã dịch |
| F5 | Run pipeline |
| Ctrl+T / Ctrl+B | Xem bản đã dịch / hiện viền box |
| PgUp / PgDown | Trang trước / sau |
| Ctrl+1 / Ctrl+0 | Vừa chiều rộng / vừa trang |
| Ctrl+Z / Ctrl+Y, Delete, Ctrl+A | Hoàn tác / làm lại, xoá box, chọn mọi box |
| Ctrl+Enter | Áp dụng chữ đã sửa ở bảng bên phải |

### Không giao diện

Dùng module và tuỳ chọn đã lưu trong `config/config.json`:

```powershell
python launch.py --headless --exec_pdfs a.pdf b.pdf [--continue] [--no-render] [--qc]
```

`--continue` bỏ qua bước đã xong, `--no-render` chỉ cập nhật JSON, `--qc` chạy kiểm tra chất lượng.

### File tạo ra

| File | Nội dung |
|---|---|
| `<tên>.pdftrans.json` | Toàn bộ box: vị trí, nguồn, chữ gốc, bản dịch, font, trạng thái xếp chữ |
| `<tên>.pdftrans/backup/` | Bản sao lưu JSON (giữ 10 bản, khôi phục ở File > Restore JSON backup) |
| `<tên>.vi.pdf` | PDF đã dịch (đuôi đổi ở Settings) |
| `.pdftrans_cache/` (thư mục chương trình) | Ảnh trang, ảnh đã inpaint, mask, cache MinerU; đổi chỗ và xem dung lượng ở Settings > General |

## Các module

| Bước | Module |
|---|---|
| Phát hiện chữ | `pdftextlayer` (mặc định), `mineru`, `ctd`, `windows_ocr_text`, `opencv_text` |
| OCR | xem bảng dưới; mặc định `none_ocr` |
| Xoá chữ | `opencv-tela` (mặc định), `fill_bg`, `aot`, `lama_mpe`, `lama_large_512px`, `llm_inpaint` |
| Dịch | `google` (mặc định), `deeplx_api`, `papago`, `yandex_foswly`, `m2m100`, `llm`, `baidu`, `caiyun`, `deepl`, `yandex`, `sakura`, `sugoi`, `eztrans`, `copy_source` |
| Kiểm tra | `basic`, `llm_checker` |

Box luôn có nguồn: `pdf_text` (chữ thật của PDF, không cần OCR), `pdf_hidden` (lớp OCR ẩn của scan),
`image` (chữ trong ảnh). OCR đọc từng dòng riêng, không bao giờ gộp dòng.

### Chọn OCR

| Module | Chạy ở | Hợp với | Ghi chú |
|---|---|---|---|
| `google_lens` | Mạng (Google) | Mọi ngôn ngữ, **tốt nhất cho tiếng Việt** | Nhiều dòng một lúc (`threads`, mặc định 16): 181 dòng trong ~10 s |
| `bing_ocr` | Mạng (Microsoft) | Mọi ngôn ngữ | Gần bằng Lens, chậm hơn ~2 lần |
| `google_screen_ai_ocr` | Máy (CPU) | Việt, Anh, Nhật, Trung, Hàn | **Tốt nhất khi offline**; tự tải ~120 MB từ Chrome lần đầu |
| `oneocr` | Máy (CPU) | Việt, Anh, Nhật, Trung, Hàn | OCR của Snipping Tool Windows 11, xem dưới |
| `windows_ocr` | Máy | Ngôn ngữ đã cài gói OCR | Rất nhanh, **không có tiếng Việt** (Microsoft không có bộ nhận dạng) |
| `easyocr` | Máy (PyTorch) | 80+ ngôn ngữ | Hay nhầm dấu câu |
| `rapidocr` | Máy (ONNX) | Trung, Nhật, Hàn, Anh | PaddleOCR v6/v5, model `auto` theo ngôn ngữ; **thiếu nhiều chữ Việt có dấu** ("Những" thành "Nhng") |
| `ppv6_onnx` | Máy (ONNX) | Trung, Nhật, Anh | PaddleOCR v6, cùng hạn chế tiếng Việt; tiếng Hàn kém |
| `manga_ocr`, `meikiocr`, `mit48px`, `mit48px_ctc`, `hayai_ocr_v2_7_supernova`, `PaddleOCRVLManga` | Máy | Tiếng Nhật (manga, game, sách in) | Từ BallonsTranslator / owocr |
| `google_vision`, `stariver_ocr`, `llm_ocr` | Mạng | | Cần API key / tài khoản / provider LLM |

Đo trên 5 trang scan, đếm khối chữ giống hệt Lens:

| | `bing_ocr` | `google_screen_ai_ocr` | `oneocr` | `easyocr` | `rapidocr` | lớp OCR cũ |
|---|---|---|---|---|---|---|
| Giải phẫu (tiếng Việt, 53 khối) | 36 | 33 | 28 | 20 | 5 | 17 |
| Murphy (tiếng Anh, 158 khối) | 135 | 145 | 143 | 74 | 112 | 107 |

**`oneocr`** cần 3 file của Snipping Tool: `oneocr.dll`, `oneocr.onemodel`, `onnxruntime.dll`. App tự lấy
từ Snipping Tool đã cài; không thì chép 3 file vào `data/models/oneocr` (lấy từ thư mục `SnippingTool`
trong gói `Microsoft.ScreenSketch_*.msixbundle`).

**`windows_ocr`** với ngôn ngữ khác tiếng Việt: thiếu gói thì chạy PowerShell quyền Admin, ví dụ
`Add-WindowsCapability -Online -Name "Language.OCR~~~ja-JP~0.0.1.0"`.

### Translator

| Key | Cần gì | Ghi chú |
|---|---|---|
| `google` | Không | Endpoint web của Google Translate |
| `deeplx_api` | Không | App tự chạy [DLX](https://github.com/OwO-Network/DLX) đi kèm ở 127.0.0.1:1188 và tắt khi thoát; dịch nhiều có thể bị DeepL chặn tạm (429) |
| `papago`, `yandex_foswly` | Không | Endpoint web không chính thức, có thể bị chặn |
| `m2m100` | Không | Offline, model 5 GB tự tải về `data/models`, CPU int8 (~1,5 GB RAM) |
| `llm` | Provider LLM | Glossary, ngữ cảnh các trang trước, gửi ảnh trang, giới hạn request/phút |
| `baidu`, `caiyun`, `deepl`, `yandex` | API key | API chính thức |
| `sakura` | Server Sakura LLM (llama.cpp) | Nhật → Trung |
| `sugoi` | Model Sugoi trong `data/models/sugoi_translator` | Nhật → Anh, offline |
| `eztrans` | Phần mềm ezTrans XP | Nhật ↔ Hàn, offline |
| `copy_source` | Không | Chép chữ gốc, để test |

Thử nhanh một translator với cài đặt đã lưu: `python -X utf8 tools/check_translator.py deeplx_api`.

### LLM

Module LLM (`llm_ocr`, `llm`, `llm_inpaint`) chọn **Provider**: OpenAI, Gemini, OpenRouter,
DeepSeek, LM Studio, Ollama, Codex (đăng nhập tài khoản ChatGPT) hoặc Custom (tự nhập `api_url`,
`model`, `api_key`). Key và danh sách model đặt một lần ở Settings > LLM providers; ở thanh dưới và hộp Run,
menu module có mục LLM → provider → model.

### MinerU (phân tích bố cục)

Detector `mineru` gọi MinerU 4.x (local hoặc cloud) để biết đoạn văn, bảng, hình, rồi lấy chữ từ lớp text
của PDF; kết quả cache theo sha256 của PDF. Cài trong venv riêng:

```powershell
python -m venv .venv_mineru
.venv_mineru\Scripts\pip install mineru
.\tools\start_mineru.ps1            # server http://127.0.0.1:8000, CPU (-Venv <đường dẫn> nếu venv ở chỗ khác)
```

- PDF có lớp chữ thật: 1–2 giây/trang; sách scan: ~2,5 phút/trang trên CPU.
- `-Vulkan` nhanh hơn nhưng có GPU bị crash ("device lost") với trang scan; thử trước khi dùng.
- MinerU lỗi hoặc không chạy thì tự lùi về lớp text của PDF + detector ảnh, kèm cảnh báo.
- Chữ trong hình (`raster_detector` = `auto`): trang có chữ thật dùng Windows OCR (trừ nguồn tiếng Việt),
  trang scan dùng `ctd`.

## Dữ liệu gửi ra ngoài

Phát hiện chữ, inpaint (trừ `llm_inpaint`) và các OCR "Máy" ở trên chạy hoàn toàn trên máy. Gửi ra ngoài:

- **Ảnh từng dòng chữ**: OCR `google_lens`, `bing_ocr`, `google_vision`, `stariver_ocr`, `llm_ocr`.
- **Chữ của từng box**: translator `google`, `papago`, `yandex_foswly`, `deeplx_api` (qua DLX tới DeepL),
  `baidu`, `caiyun`, `deepl`, `yandex`, `llm` (trừ khi dùng LM Studio / Ollama trên máy).
- **Ảnh trang**: `llm_inpaint`, `llm` khi bật gửi ảnh, MinerU cloud.

## Cách app xử lý

- **Giữ nguyên bản gốc**: box không cần dịch thì không xoá, không dịch, không vẽ lại: chỉ có số, ký hiệu,
  gạch đầu dòng; đã là tiếng đích; hoặc bản dịch trùng chữ gốc (tên riêng, mã). Ô "Keep original" bật/tắt
  từng box; box giữ nguyên hiện màu xám.
- **Phát hiện lại** giữ box cũ và bỏ box trùng (`dedup_iou`, `dedup_contain`).
- **Xếp chữ**: tự xuống dòng → nới box vào chỗ trống → nới rộng vừa đủ → giảm giãn dòng → đẩy box phía
  dưới → hoàn tác cẩn thận. **Không bao giờ giảm cỡ chữ.** Nhãn trong hình giữ dáng như bản gốc, không
  tràn ra ngoài hình.
- **Font**: font của box → font mặc định (Settings > Typesetting) → thư mục `fonts/` → Times New Roman của
  hệ thống → Liberation Serif / Tinos (Linux).
- **QC `basic`** đánh dấu box chưa dịch, font thiếu glyph, box ảnh OCR không đọc được.

## Phát triển

| Thư mục | Nội dung |
|---|---|
| `pdftranslator/` | `pdf/` (đọc/ghi PDF), `modules/` (detector, OCR, inpainter, translator, QC), `textfit/` (xếp chữ), `ui/`, `utils/` |
| `tests/` | pytest; `gen_test_pdfs.py` tạo PDF mẫu, `run_e2e.py` chạy cả pipeline |
| `tools/` | Chạy MinerU, DeepLX, thử translator |
| `scripts/` | Cài đặt |
| `docs/` | Thiết kế (`02_pdf_changes.md`), hình minh hoạ |

```powershell
python -m pytest tests -q
python -m pytest -q --doctest-modules --ignore=pdftranslator/ui pdftranslator   # 5 doctest của registry.py (chép từ BT) lỗi sẵn
python -X utf8 tests/run_e2e.py --translator copy_source --ocr none_ocr
```

## Hạn chế đã biết

- Chưa chạy trọn một cuốn sách; chưa test trên Linux.
- Đã chạy thật: translator `google`, `papago`, `yandex_foswly`, `deeplx_api`, `m2m100`; mọi OCR trừ
  `google_vision`, `stariver_ocr`, `llm_ocr` (cần key). `llm`, `sakura`, `sugoi`, `eztrans` mới test phần
  báo lỗi (chưa có server / model / phần mềm).
- `google_lens`, `bing_ocr`, `papago`, `yandex_foswly` dùng endpoint không chính thức, có thể đổi hoặc bị
  chặn bất cứ lúc nào.

## Giấy phép

GPL-3.0 (xem [LICENSE](LICENSE)), như BallonsTranslator: nhiều phần được chuyển hoặc chép từ
BallonsTranslator (hệ module, inpainter, detector `ctd`, translator, glossary). OneOCR binding theo
[AuroraWright/oneocr](https://github.com/AuroraWright/oneocr) (MIT). Model tải về, file của Snipping
Tool và DLX theo giấy phép riêng của chúng.
