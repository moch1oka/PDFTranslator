# PDF Translator

Dịch PDF (mặc định Anh → Việt) theo cách của [BallonsTranslator](https://github.com/dmMaze/BallonsTranslator):
phát hiện chữ → OCR → xoá chữ gốc (inpaint) → dịch → xếp chữ vào box → vẽ lại bằng Times New Roman.
Mọi thứ lưu trong một file JSON cạnh PDF, sửa tay được trong giao diện rồi xuất lại bất cứ lúc nào.

Chạy trên Windows (đã test kỹ) và Linux (chưa test). Python 3.12. Phiên bản 0.1.0, xem
[CHANGELOG.md](CHANGELOG.md).

![So sánh các inpainter](docs/inpaint_compare.png)

## Cài đặt

Windows, giống BallonsTranslator: chạy `scripts\install.bat`, xong thì mở bằng `launch_win.bat`.
Python được cài vào môi trường riêng trong thư mục chương trình, không đụng tới Python của máy.

| Cách | Lệnh | Môi trường |
|---|---|---|
| A (mặc định) | `scripts\install.bat` | Python 3.12 portable (bản embeddable của python.org) + pip + uv trong `python\`; máy không cần có Python |
| B | `scripts\install.bat -Method venv` | `.venv\` tạo từ Python 3.10+ đã cài trên máy |

PyTorch được chọn theo máy: có GPU NVIDIA (`nvidia-smi`) thì bản CUDA (cu128 cho card compute ≥ 7.5,
cu118 cho card cũ hơn), không có thì bản CPU. Ép bản khác: `-Torch cpu|cu118|cu128`, bỏ qua: `-Torch none`.
Cài mới từ đầu (tải chương trình về `.\PDFTranslator`): chạy riêng file `install.ps1` ở thư mục bất kỳ,
có git thì clone (cập nhật bằng git), không thì tải zip.

Cài tay:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pdftranslator.utils.package_installer torch      # torch hợp với máy
```

Thư viện riêng của từng module (torch, manga-ocr, deepl, onnxruntime, …) không cần cài trước: khi chọn
module mà thiếu gói, chương trình tự `pip install` (Settings > General > "Install missing libraries
automatically"; tắt thì báo lệnh pip để tự chạy). Model tự tải về `data/models` lần đầu dùng (kiểm tra
sha256, mirror Hugging Face đặt được trong Settings). MinerU (khuyên dùng, xem bên dưới) cài trong venv
riêng.

### Cập nhật

Settings > General > Updates: nguồn cập nhật là một fork GitHub (`owner/repo`) và nhánh. Bản cài bằng
git: `git fetch` rồi `merge --ff-only` (thay đổi chưa commit được `stash` trước). Bản zip: lấy release
mới nhất, sao lưu bản cũ vào `data/last_version`, không đụng `config/`, `data/`, `fonts/`, môi trường
Python. requirements.txt đổi thì cài lại gói. Bật "Check for updates at startup" để được báo ở thanh dưới.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `pdftranslator/` | Mã nguồn: `pdf/` (đọc/ghi PDF), `modules/` (detector, OCR, inpainter, translator, QC), `textfit/` (xếp chữ), `ui/`, `utils/` |
| `tests/` | Test pytest; `gen_test_pdfs.py` tạo PDF mẫu, `run_e2e.py` chạy cả pipeline |
| `tools/` | Script chạy MinerU, DeepLX, thử translator |
| `resources/` | Icon, theme của giao diện |
| `docs/` | Thiết kế (`02_pdf_changes.md`) và hình minh hoạ |
| `config/`, `data/`, `fonts/`, `logs/` | Tạo khi chạy: cấu hình, model, font thêm, log (không đưa lên git) |

## Chạy

Giao diện:

```powershell
python launch.py file.pdf
```

Không giao diện (dùng module và tuỳ chọn đã lưu trong `config/config.json`):

```powershell
python launch.py --headless --exec_pdfs a.pdf b.pdf [--continue] [--no-render] [--qc]
```

- `--continue`: bỏ qua bước đã xong (chạy tiếp sau khi dừng giữa chừng).
- `--no-render`: chỉ cập nhật JSON, không xuất PDF.
- `--qc`: chạy kiểm tra chất lượng sau pipeline.

### File tạo ra

| File | Nội dung |
|---|---|
| `<tên>.pdftrans.json` | Toàn bộ box: vị trí, nguồn, chữ gốc, bản dịch, font, căn lề, trạng thái fit |
| `<tên>.pdftrans/` | Ảnh đã inpaint, mask, cache MinerU, bản sao lưu JSON (giữ 10 bản) |
| `<tên>.vi.pdf` | PDF đã dịch (đuôi đổi ở `render.output_suffix`) |

## MinerU (phân tích bố cục)

Detector `mineru` gọi MinerU 4.x qua API (local hoặc cloud) để biết đoạn văn, bảng, hình, rồi lấy chữ
từ lớp text của PDF. Kết quả cache theo sha256 của PDF nên chạy lại không tốn thời gian.

```powershell
python -m venv .venv_mineru
.venv_mineru\Scripts\pip install mineru
.\tools\start_mineru.ps1            # server http://127.0.0.1:8000, chạy CPU (-Venv <đường dẫn> nếu venv ở chỗ khác)
```

- PDF có lớp chữ thật: 1–2 giây/trang. Sách scan: khoảng 2,5 phút/trang trên CPU.
- `-Vulkan` nhanh hơn trên trang nhỏ nhưng **crash ("device lost") trên RX 5500M** với trang sách scan
  thật. Chỉ dùng sau khi đã thử trên GPU của bạn.
- MinerU lỗi hoặc không chạy thì detector tự lùi về lớp text của PDF + detector ảnh, kèm cảnh báo.
- `raster_detector` = `auto`: trang có lớp chữ thật dùng Windows OCR để đọc nhãn trong hình
  (đọc nguyên cụm, không cắt chữ), trang scan dùng `ctd`.

## Các module

| Bước | Module | Ghi chú |
|---|---|---|
| Phát hiện chữ | `pdftextlayer` (mặc định), `mineru`, `ctd`, `windows_ocr_text`, `opencv_text` | Box luôn có nguồn: `pdf_text` (chữ thật), `pdf_hidden` (lớp OCR ẩn), `image` (chữ trong ảnh) |
| OCR | `windows_ocr`, `llm_ocr`, `none_ocr`, và từ BallonsTranslator: `mit48px`, `mit48px_ctc`, `manga_ocr`, `ppv6_onnx` (PaddleOCR ONNX), `PaddleOCRVLManga`, `hayai_ocr_v2_7_supernova`, `google_vision`, `google_lens`, `google_screen_ai_ocr`, `stariver_ocr`; `bing_ocr` (từ ocr-sub-cloud); `oneocr` (Snipping Tool Windows 11), `rapidocr`, `easyocr`, `meikiocr` (từ owocr / LunaTranslator; `oneocr` cần 3 file của Snipping Tool trong `data/models/oneocr` hoặc Snipping Tool đã cài) | Mỗi dòng OCR giữ riêng, không bao giờ gộp dòng. `google_lens`/`bing_ocr` gửi ảnh từng dòng lên Google/Microsoft, nhiều dòng một lúc (`threads`). Tiếng Việt: `google_lens`, `bing_ocr`, `oneocr`, `easyocr` (PaddleOCR thiếu nhiều chữ Việt có dấu) |
| Xoá chữ | `opencv-tela` (mặc định), `fill_bg`, `aot`, `lama_mpe`, `lama_large_512px`, `llm_inpaint` | `llm_inpaint`: model sinh ảnh (OpenAI `images/edits`, Gemini/OpenRouter qua chat, Codex) |
| Dịch | `google` (mặc định), `deeplx_api`, `papago`, `yandex_foswly`, `m2m100`, `llm`, `copy_source`, `baidu`, `caiyun`, `deepl`, `yandex`, `sakura`, `sugoi`, `eztrans` | Chuyển từ BallonsTranslator, xem bảng dưới |
| Kiểm tra | `basic`, `llm_checker` | Sửa qua bộ vá an toàn, không ghi đè bừa |

Module LLM (`llm_ocr`, `llm`, `llm_inpaint`) có ô **Provider**: Custom (tự nhập `api_url`, `model`,
`api_key`), OpenAI, Gemini, OpenRouter, DeepSeek, LM Studio, Ollama, Codex. Key, URL và danh sách model
của từng provider đặt một lần ở Settings > LLM providers; Codex đăng nhập bằng tài khoản ChatGPT (hoặc
lấy đăng nhập của Codex CLI). Ở thanh dưới và hộp Run, nút chọn module có mục "LLM" → provider → model,
và Language → Source/Target cho translator.

### Settings

General (giao diện sáng/tối, mở lại project cuối, DPI raster — 0 = DPI gốc của ảnh trong PDF, đuôi file,
số bản sao lưu, thư mục cache + dung lượng + xoá cache, giải phóng VRAM, cập nhật, mirror PyPI/Hugging
Face, tự cài thư viện, cài PyTorch) → LLM providers → Text detection / OCR / Inpaint / Translator (cài
đặt chung của bước ở trên, rồi module và tham số) → Typesetting (font, giãn dòng, lề trang, bước giãn
dòng) → Quality check. Đổi thư mục cache thì cache cũ được chuyển sang và PDF đang mở được mở lại.

Chuột phải một trang ở danh sách trang: chạy pipeline chỉ trang đó, hoặc bỏ trang (không dịch, không có
trong PDF xuất ra; khôi phục được; hỏi xác nhận, có ô "không hỏi lại").

### Translator

Chuyển từ BallonsTranslator. Khác biệt chung:
gọi API bằng `requests` (không cần `openai`, `httpx`), lỗi thì báo lỗi rõ ràng chứ không trả chuỗi rỗng
hay `[ERROR]`, ngôn ngữ dùng đúng tên trong danh sách ngôn ngữ của app.

| Key | Cần gì | Ngôn ngữ | Ghi chú |
|---|---|---|---|
| `google` | Không | 25 | Endpoint web của Google Translate, tự thử lại khi gặp 429/5xx |
| `deeplx_api` | Không (app tự bật DeepLX đi kèm) | 19 | Gửi cả mảng, ≤1400 ký tự/request; server cũ không nhận mảng thì tự chuyển về từng đoạn |
| `papago` | Không | 17 | Endpoint web không chính thức, có thể bị chặn |
| `yandex_foswly` | Không | 25 | Endpoint của Yandex.Browser |
| `m2m100` | Không (model đã tải) | 25 | Offline, CPU chạy int8 (~1.5 GB RAM) |
| `llm` | Server/API kiểu OpenAI (`api_url`, `model`, có thể cần `api_key`) | 25 | Glossary, history các trang trước, gửi ảnh trang (vision), json_schema, giới hạn request/phút |
| `copy_source` | Không | — | Chép chữ gốc, để test |
| `baidu` | appId + key | | API Baidu Fanyi |
| `caiyun` | token | | API Caiyun (Trung/Anh/Nhật) |
| `deepl` | auth key | | Gói `deepl` (tự cài) |
| `yandex` | API key | | Yandex Translate v1.5 |
| `sakura` | Server Sakura LLM (llama.cpp) | Nhật → Trung | Bản 0.9 / 1.0 / GalTransl, glossary, thử lại khi lệch dòng |
| `sugoi` | Model Sugoi trong `data/models/sugoi_translator` | Nhật → Anh | ctranslate2 + sentencepiece |
| `eztrans` | Phần mềm ezTrans XP (32-bit) | Nhật → Hàn | Qua `msl-loadlib` |

Trong `yandex_foswly` đã bỏ MSEdge (Microsoft tắt endpoint lấy token, lỗi 404) và YandexCloud (không key
thì lỗi 419, có key là API trả phí).

Thử một translator với cài đặt đã lưu (`config/config.json`; key nếu có không in ra):

```powershell
python -X utf8 tools/check_translator.py deeplx_api
```

### Cài đặt từng translator

- **`deeplx_api`**: chọn là dùng. URL mặc định `http://127.0.0.1:1188/translate`; nếu chưa có server ở
  đó, app tự chạy DeepLX đi kèm (ẩn, chỉ nghe ở 127.0.0.1) và tắt nó khi thoát app. Tắt ô "Start the
  bundled DeepLX if needed" nếu dùng server riêng; `tools/start_deeplx.ps1` để chạy tay. File chạy là bản
  chính thức v1.3.2 của [DLX](https://github.com/OwO-Network/DLX) (tên cũ DeepLX), đã kiểm sha256.
  Không cần key nhưng giới hạn 1500 ký tự/request và có thể bị DeepL chặn tạm (429) nếu dịch nhiều.
- **`m2m100`**: không cần làm gì, model (5 GB, đã kiểm sha256) ở `data/models/m2m100-1.2B-ctranslate2`.
  Lần đầu nạp model mất ~15 giây. Cần các gói `ctranslate2`, `sentencepiece`, `transformers` (đã cài).

LLM chưa chuyển: tóm tắt trang/bộ nhớ nén, đánh dấu prompt cache. Số token của history được ước lượng theo độ dài chữ (BT dùng tiktoken).

### Google dùng vào việc gì

Chỉ khi chọn translator `google` (mặc định vì không cần key): gọi endpoint web của Google Translate.
Chữ của từng box được gửi lên Google. OCR, phát hiện chữ và inpaint đều chạy trên máy.

### Windows OCR và tiếng Việt

Windows OCR **không có bộ nhận dạng tiếng Việt** (cũng không có Thái, Do Thái, Hindi). Lệnh
`Add-WindowsCapability -Name "Language.OCR~~~vi-VN~0.0.1.0"` báo thành công nhưng không cài gì. Khi
nguồn là tiếng Việt, `raster_detector=auto` của MinerU dùng thẳng `ctd`. Cần đọc chữ Việt trong ảnh thì
dùng `llm_ocr`.

Ngôn ngữ khác: `language_tag=auto` theo ngôn ngữ nguồn. Nếu thiếu gói, chạy PowerShell quyền Admin:

```powershell
Add-WindowsCapability -Online -Name "Language.OCR~~~ja-JP~0.0.1.0"
```

## Cách app xử lý

- **Giữ nguyên bản gốc** (`keep_original`): box không cần dịch thì không xoá, không dịch, không vẽ lại.
  Đó là box chỉ có số, ký hiệu, gạch đầu dòng; chữ đã là tiếng đích; trang phần lớn đã là tiếng đích; hoặc
  bản dịch trùng chữ gốc (tên riêng, mã). Trong giao diện có ô "Keep original" để bật/tắt từng box; box
  giữ nguyên hiện màu xám.
- **Phát hiện lại** giữ box cũ và bỏ box trùng (`dedup_iou`, `dedup_contain`).
- **Xếp chữ** theo thứ tự: tự xuống dòng → nới box vào chỗ trống → nới rộng (chỉ vừa đủ để giữ chiều cao
  box, không kéo thành một dòng dài) → giảm giãn dòng → đẩy box phía dưới → hoàn tác cẩn thận.
  **Không bao giờ giảm cỡ chữ.** Nhãn nằm trong hình được ưu tiên giữ dáng như bản gốc: giảm giãn dòng
  trước, rồi nới vừa đủ nhưng không ra ngoài hình, rồi thêm dòng xuống chỗ trống của hình; chỉ khi
  không được mới dùng các bước chung.
- Font: font của box → `pdf.default_font_path` → thư mục `fonts/` → Times New Roman của hệ thống →
  Liberation Serif / Tinos (Linux).
- QC `basic` đánh dấu: box chưa dịch, font thiếu glyph, và box ảnh mà OCR không đọc được (`unread`).
  Box tràn hoặc phải đẩy được bước xếp chữ ghi cảnh báo riêng.

## Test

```powershell
python -m pytest tests -q
python -X utf8 tests/run_e2e.py --translator copy_source --ocr none_ocr
```

## Hạn chế đã biết

- Chưa chạy trọn một cuốn sách; chưa test trên Linux.
- Translator đã chạy thật: `google`, `papago`, `yandex_foswly`, `deeplx_api` (DLX local), `m2m100`.
  `llm` mới test bằng request giả lập (chưa có server LLM).
- MinerU trên GPU (Vulkan) crash với RX 5500M, phải chạy CPU.
- Windows OCR không đọc tiếng Việt (xem trên).

## Giấy phép

GPL-3.0 (xem [LICENSE](LICENSE)), như BallonsTranslator: nhiều phần được chuyển hoặc chép từ
BallonsTranslator (hệ module, inpainter, detector `ctd`, translator, glossary). Model tải về và DeepLX
(DLX) theo giấy phép riêng của chúng.
