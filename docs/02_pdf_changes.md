# 02 — Thay đổi khi đối tượng là PDF

> **Bước 2** theo `pdftrans_prompt.md`. Đầu vào: đặc tả (`pdftrans_prompt.md`) và phân tích Bước 1 (`docs/01_ballons_analysis.md`, viết tắt **[01-X]** = Phần X của tài liệu đó).
> Tài liệu này là bản thiết kế để Bước 3 viết code: thay đổi hàm, thuật toán và data model nào, theo từng tầng.
> Viết tắt: **BT** = BallonsTranslator, **PT** = PDF Translator.

---

## 0. Đã kiểm chứng trước khi thiết kế

Chạy thử bằng PyMuPDF 1.28.6 với `C:\Windows\Fonts\times.ttf`:

| Điểm | Kết quả | Hệ quả thiết kế |
|---|---|---|
| Nhận diện text ẩn | `get_text("dict")`: span ẩn có `alpha = 0`; `get_texttrace()`: `type = 3` (render mode 3). Span hiện: `alpha = 255`, `type = 0` | Phân loại `pdf_text` / `pdf_hidden` theo `alpha == 0` (kiểm tra chéo bằng texttrace khi cần) |
| Redact chỉ xoá chữ | `apply_redactions(images=PDF_REDACT_IMAGE_NONE)` xoá cả text hiện lẫn text ẩn trong vùng, **giữ nguyên ảnh** | Xoá chữ `pdf_text`/`pdf_hidden` bằng redact, không đụng ảnh/vector |
| Đo chữ | `fitz.Font(fontfile=...).text_length(s, fontsize)` hoạt động với chữ Việt | Đo bằng PyMuPDF, đúng đặc tả |
| Glyph bbox | `Font.glyph_bbox()` trả bbox **chung của font**, không phải từng glyph | Ngưỡng "ỵ"/"Ổ" **phải** dùng cách render pixmap trong RAM (đúng hướng bruteforce của đặc tả) |
| Ngưỡng "ỵ"/"Ổ" | Times New Roman 12pt: khoảng cách baseline tối thiểu **12.7pt ≈ 1.058 × cỡ chữ** (ỵ dòng trên, Ổ dòng dưới, render ×8) | Line spacing tối thiểu xấp xỉ 1.06; vẫn tính động theo (font, cỡ) và cache |
| Thay/xoá ảnh | `Page.replace_image(xref, ...)`, `Page.delete_image(xref)` có sẵn | Ghi ảnh đã inpaint và dời ảnh khi đẩy xuống |
| Khoảng trắng | Text trích ra có thể chứa `\xa0` thay vì dấu cách | Chuẩn hoá `\xa0` → `' '` và NFC khi trích |
| Ảnh | `get_image_info(xrefs=True)` trả `xref`, `bbox`, `transform` | Danh sách ảnh của trang lấy từ đây |

MinerU (theo tài liệu công khai, chưa chạy thử):
- **Local** (`mineru-api`, `mineru-router`): `GET /health`, `POST /file_parse` (đồng bộ), `POST /tasks` + `GET /tasks/{id}` + `GET /tasks/{id}/result` (bất đồng bộ). Một số bản mới có tiền tố `/v1`. Nguồn: [MinerU quick usage](https://opendatalab.github.io/MinerU/usage/quick_usage), [PyPI mineru](https://pypi.org/project/mineru/).
- **Cloud** mineru.net v4: `POST /api/v4/extract/task` (nhận **URL** file), `GET /api/v4/extract/task/{id}`; file cục bộ phải qua `POST /api/v4/file-urls/batch` lấy URL upload rồi `GET /api/v4/extract-results/batch/{batch_id}`. Bắt buộc `Authorization: Bearer <token>`. Giới hạn ≤ 200 MB, ≤ 600 trang. Nguồn: [mineru.net API](https://mineru.net/apiManage), [mineru.net docs](https://mineru.net/doc/docs/index_en).
- **Toạ độ**: `content_list.json` dùng bbox chuẩn hoá 0–1000; `middle.json` (`pdf_info[].para_blocks`, `images`, `discarded_blocks`, kèm `page_size`) dùng toạ độ trang (pt). Nguồn: [MinerU output files](https://opendatalab.github.io/MinerU/reference/output_files). → PT đọc **`middle.json`**, và tự phát hiện nếu bbox bị chuẩn hoá (giá trị > `page_size` hoặc ≤ 1).

---

## 1. Nguyên tắc chuyển đổi

1. **Giữ kiến trúc BT**: registry lười + decorator, `BaseModule` và các cặp public/hook, params → UI, `pcfg`, `ModuleManager` + worker thread + `stop_event`, cửa sổ/canvas/panel. [01-A, 01-D, 01-E]
2. **Thay đơn vị làm việc**: "trang" là trang của một file PDF, không phải file ảnh; toạ độ textbox là **pt** (float) trong hệ toạ độ trang PyMuPDF (gốc trên-trái, `page.rect`).
3. **Không phân loại trang.** Khác biệt nằm ở thuộc tính `source` của từng textbox.
4. **Tách layout khỏi Qt.** Đo, fit, render bản dịch nằm trong gói thuần Python dùng PyMuPDF; canvas Qt chỉ hiển thị kết quả.
5. **Bỏ** những gì đặc thù manga: bóng thoại, text effect/transform, ruby, chữ dọc CJK, codex, PS bridge… (bảng ở [01 §0.5]).

---

## 2. Cấu trúc dự án PT (đề xuất cho Bước 3)

```
pdftranslator/
  __main__.py, launch.py            ← từ BT (bỏ codex/update/torch dialog)
  modules/
    base.py, lazy_registry.py, exceptions.py, prepare_local_files.py   ← giữ
    textdetector/
      base.py                        ← sửa: thêm detect_page()
      detector_mineru.py             ← mới
      detector_pdftextlayer.py       ← mới (chỉ dùng text layer, chạy offline, dùng cho test)
      detector_ctd.py, ctd/…         ← giữ
      mineru/                        ← gói con (không bị registry quét)
        client.py, adapter_local_sync.py, adapter_local_async.py, adapter_cloud.py, layout.py
    ocr/            base.py (sửa) + ocr_mit.py, mit48px*.py, ocr_ppv6_onnx.py, ocr_windows.py, ocr_llm.py …
    inpaint/        base.py, inpaint_default.py, lama.py, aot.py, patch_match.py   ← giữ
    translators/    base.py, trans_google.py, trans_m2m100.py, trans_llm.py, llm_translation_contract.py …
    qualitychecker/ base.py, qc_llm_checker.py, qc_basic.py            ← mới
    llm_chat.py, llm_vision.py                                         ← giữ (thêm part PDF)
  pdf/                               ← mới, thuần dữ liệu
    document.py   (mở PDF theo thread, trang, ảnh, transform)
    textlayer.py  (trích span/line, phân loại hiện/ẩn, chuẩn hoá)
    geometry.py   (pt ↔ px ảnh nhúng ↔ px raster trang)
    renderer.py   (PdfRenderer: redact, thay/dời ảnh, chèn text vector)
  textfit/                           ← mới, thuần dữ liệu (không import Qt)
    metrics.py, wrap.py, pitch.py, obstacles.py, fit.py, layout.py
  utils/
    textblock.py   ← viết lại (PdfTextBlock)
    proj_pdftrans.py ← thay proj_imgtrans.py
    config.py, registry.py, shared.py, logger.py, io_utils.py, secret_store.py, llm_profiles.py ← giữ/sửa nhẹ
  ui/  mainwindow.py, mainwindowbars.py, canvas.py, configpanel.py, drawingpanel.py,
       module_manager.py, run_pipeline_dialog.py, custom_widget/, framelesswindow/,
       text_engine/(item.py, geometry.py, editing/, formatting/ — rút gọn) …
resources/  themes.json, stylesheet.css, icons/   ← giữ
fonts/      (font nhúng; cấu hình đường dẫn)
tests/      gen_test_pdfs.py + unit test
```

---

## 3. Data model

### 3.1 `PdfTextBlock` (thay `TextBlock`)

BT: `xyxy` int pixel, không có `id`, nhận diện bằng chỉ số list, `font_size` px theo LDPI, không có justify, `to_dict = vars(self)` [01-D §3]. PT viết lại thành dataclass mới, **giữ cơ chế** `deprecated_attributes` để đọc file cũ có trường lạ.

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `id` | str (uuid4 ngắn) | Định danh ổn định — dùng cho undo, QC replace, khớp bản dịch |
| `source` | `"pdf_text" \| "pdf_hidden" \| "image"` | Nguồn của box, quyết định cách xoá chữ gốc |
| `det_model` | str | Detector đã tạo box (`mineru`, `pdftextlayer`, `ctd`…) |
| `xyxy` | list[float] (pt) | bbox hiện hành (sau fit nếu đã fit) |
| `orig_xyxy` | list[float] (pt) | bbox gốc lúc detect |
| `fit_xyxy` | list[float] \| None | bbox do thuật toán fit đề xuất |
| `lines` | list[LineInfo] | Mỗi dòng gốc: `bbox` (pt), `baseline` (pt), `text` |
| `text` | list[str] | Text gốc **theo dòng**, `len(text) == len(lines)`; dòng hỏng = `''` |
| `translation` | str | Bản dịch (có thể chứa `\n` cứng) |
| `direction` | `"h" \| "v"` | Ngang / dọc |
| `align` | `"left" \| "center" \| "right" \| "justify"` | Căn lề |
| `font_family` | str | Tên font hiển thị |
| `font_file` | str \| None | Đường dẫn font nhúng (None = mặc định trong config) |
| `font_size` | float (pt) | Cỡ chữ |
| `color` | [r,g,b] 0–255 | Màu chữ |
| `bold`, `italic` | bool | Định dạng cơ bản (lấy từ `span.flags`) |
| `line_spacing` | float | Hệ số = khoảng cách baseline / font_size (chữ ngang) |
| `letter_spacing` | float | Khoảng cách ký tự (dùng cho chữ dọc) |
| `image_ref` | {page, xref, occurrence} \| None | Ảnh chứa box (`pdf_hidden`, `image`) |
| `caution` | None \| {code, message} | Cờ vàng: `fit_overflow`, `font_missing_glyph`… |
| `fit_state` | `"none" \| "fitted" \| "reverted" \| "manual"` | Trạng thái fit |
| `locked` | bool | Người dùng khoá, fit/QC không được sửa |

Quy định:
- `to_dict()` xuất **danh sách trường cố định** (không dùng `vars`), làm tròn toạ độ 2 chữ số.
- Không còn `rich_text`, `text_effects`, `text_transform`, `fontformat` lồng nhau, `_bounding_rect`, `angle` (PDF chỉ có ngang/dọc thẳng).
- `get_text()` của BT **bị bỏ**. Thay bằng hai hàm tách bạch:
  - `source_lines()` → `text` nguyên dòng (hiển thị, QC, lưu);
  - `translation_input()` → ghép dòng bằng dấu cách, nối lại từ bị gạch nối cuối dòng (`exam-` + `ple` → `example`). Chỉ dùng làm đầu vào translator, **không ghi ngược** vào `text`.

### 3.2 Project: `ProjPdfTrans` (thay `ProjImgTrans`)

BT: JSON `imgtrans_<thư mục>.json` trong thư mục ảnh; trang lấy từ việc quét thư mục; một bản backup [01-D].

PT:
- File project: `<tên>.pdftrans.json` **cạnh file PDF**; thư mục làm việc `<tên>.pdftrans/` chứa `images/` (ảnh đã inpaint, đặt tên `p{trang}_x{xref}.png`), `masks/`, `cache/mineru/`, `backup/`.
- Danh sách trang lấy từ PDF (`len(doc)`), key `"0"…"N-1"`.
- Ghi bằng tmp + `os.replace` (giữ của BT). Backup có timestamp trước mỗi lần lưu do pipeline/QC sửa hàng loạt, giữ N bản gần nhất (config).

```json
{
  "version": 1,
  "pdf": {"path": "book.pdf", "sha256": "…", "page_count": 12},
  "current_page": 0,
  "pages": {
    "0": {
      "size_pt": [595.0, 842.0],
      "rotation": 0,
      "raster_dpi": 144,
      "images": [{"xref": 5, "bbox": [50, 300, 250, 400], "transform": [200,0,0,100,50,300], "px_size": [800, 400], "inpainted": "images/p0_x5.png"}],
      "finish_code": 7,
      "blocks": [ { "id": "a1b2c3", "source": "pdf_text", "xyxy": [60, 89.3, 135.9, 102.6], "…": "…" } ]
    }
  },
  "settings_snapshot": {"src_lang": "English", "tgt_lang": "Tiếng Việt"}
}
```

- Mở project: nếu `sha256` khác PDF hiện tại → cảnh báo, cho tiếp tục (giữ nguyên tắc "đọc thụ động không phá dữ liệu" của BT [01 AGENTS]).
- `finish_code`: bitmask mở rộng `DET=1, OCR=2, INPAINT=4, TRANSLATE=8, FIT=16`. QC không tính vào bitmask (chạy theo yêu cầu).

### 3.3 Hệ toạ độ — một chỗ duy nhất (`pdf/geometry.py`)

| Hệ | Dùng cho |
|---|---|
| **pt trang** (chuẩn) | Mọi bbox trong JSON, fit, render, canvas scene |
| px ảnh nhúng | Detector/OCR/inpaint chạy trên ảnh gốc theo xref |
| px raster trang | Khi chạy detector trên ảnh raster cả trang (option), hiển thị canvas |

Hàm: `img_px_to_pt(img_info, pts)`, `pt_to_img_px(img_info, rect)` (dựa trên `transform` của ảnh, xử lý lật/xoay 90°), `raster_px_to_pt(dpi, pts)`, `pt_to_raster_px(dpi, rect)`. Trang có `/Rotate ≠ 0`: chuẩn hoá về `page.rect` của PyMuPDF; phải có test riêng.

---

## 4. Pipeline & điều phối

### 4.1 Thứ tự stage

| BT | PT |
|---|---|
| detect → OCR → translate → inpaint (translate có thể chạy song song) | detect → OCR → inpaint → translate → **fit** → (QC theo yêu cầu) |

- Inpaint và translate độc lập nhau nên vẫn có thể chạy translate trên `TranslateThread` song song như BT; **fit** chạy sau khi trang có bản dịch.
- Render PDF là hành động riêng (menu/nút "Render PDF"), không nằm trong vòng lặp từng trang — vì kết quả là một file PDF.

### 4.2 `ModuleManager` / `ImgtransThread` → `PdfTransThread`

Giữ: mỗi loại module một `ModuleThread` để load; một worker chạy pipeline từng trang; `stop_event` tạo mới mỗi job; signal tiến độ → `page_trans_finished` → `MainWindow`.

Sửa:
1. **Thêm stage** `qualitychecker` vào `MODULETYPE_TO_REGISTRIES` và Bottom bar; thêm stage `fit` (không phải module, là bước cố định).
2. **Detect theo trang PDF**: gọi `textdetector.detect_page(proj, page_idx, existing, stop_event)` thay cho `detect(img, proj)` (mục 5).
3. **Giữ box cũ**: thay khối `ui/module_manager.py:1136-1141` bằng `merge_detections(existing, new)` (mục 5.5); **không** vô hiệu bản dịch của box cũ (BT `begin_detection` xoá bản dịch cả trang).
4. **OCR chỉ box cần**: truyền vào `run_ocr` các box `text` rỗng (hoặc tất cả nếu bật `force_ocr`).
5. **Inpaint theo `source`** (mục 7).
6. **Bỏ** đoạn `on_pagtrans_finished` ghi đè line/letter spacing và effect của mọi block bằng format toàn cục (`ui/mainwindow.py:~2048`) — giá trị đo được ở detect phải được giữ.
7. **Sửa lỗi BT** khi chép: `translate_finished()` báo xong sớm khi OCR tắt; `global_callbacks.user_request_stop()` tra sai key. [01 §0.4]
8. **Thread safety**: `fitz.Document` không thread-safe → mỗi worker mở document riêng qua `pdf/document.py` (`open_for_thread()`); mọi thao tác sửa `proj.pages` đi qua phương thức của `ProjPdfTrans` có `threading.RLock`.

### 4.3 Chạy theo range, chạy lại một bước

Giữ `RunPipelineDialog` (RUN / CONTINUE / RENDER + cờ `enable_*` + `pages_to_process`). Thêm:
- cờ `keep_existing_blocks` (đổi tên hiển thị của `keep_exist_textlines`), `force_ocr`;
- cờ `enable_fit`;
- RENDER → gọi `PdfRenderer` cho range trang, xuất `<tên>.vi.pdf` (tên file cấu hình được).

### 4.4 Headless

Giữ mô hình BT (QApplication offscreen). Đổi `--exec_dirs` thành `--exec_pdfs "a.pdf,b.pdf"`; bỏ `input()` chờ thư mục tiếp (headless phải tự thoát).

---

## 5. Text detection

### 5.1 Contract mới

```python
class TextDetectorBase(BaseModule):
    # giữ: _detect(img: np.ndarray RGB uint8, proj) -> (mask HxW uint8, List[PdfTextBlock])  (toạ độ px của img)
    def detect_page(self, proj, page_idx, existing: list, stop_event) -> DetectResult: ...

@dataclass
class DetectResult:
    blocks: list            # PdfTextBlock, toạ độ pt, đã gán source/det_model
    masks: dict             # {(page, xref) | "page": mask np.ndarray}  — mask theo ảnh nhúng
    image_regions: list     # vùng ảnh cần detector raster quét tiếp (MinerU trả về)
```

- `detect_page` **mặc định** (dùng cho `ctd` và các detector raster chuyển từ BT): với mỗi ảnh nhúng của trang (hoặc ảnh raster cả trang nếu bật `full_page_raster`) → lấy pixmap ở **độ phân giải gốc** → `_detect` → đổi px → pt (`img_px_to_pt`) → `source="image"`, `image_ref` → trả mask theo `(page, xref)`.
- `detector_mineru` và `detector_pdftextlayer` **override** `detect_page`.

### 5.2 Trích text layer (`pdf/textlayer.py`) — dùng chung

1. `page.get_text("dict", flags=TEXT_PRESERVE_WHITESPACE | TEXT_PRESERVE_LIGATURES | TEXT_MEDIABOX_CLIP)`.
2. Mỗi `line`: chuẩn hoá NFC, `\xa0`→space; `dir` → hướng (`(1,0)` ngang; `(0,±1)` dọc; góc khác → đánh dấu bỏ qua + log).
3. Phân loại: mọi span `alpha == 0` → dòng **ẩn**; còn lại **hiện**. Dòng lẫn lộn → tách theo span.
4. Thuộc tính dòng: bbox, baseline (`span.origin.y`), cỡ chữ (trung vị span size), màu (span chiếm nhiều ký tự nhất), bold/italic (`span.flags`), font gốc.
5. Dòng ẩn: gắn `image_ref` = ảnh có diện tích giao lớn nhất với bbox dòng.

### 5.3 Gom dòng thành block, đo line spacing & align

Khi có MinerU: block = `para_blocks` của MinerU (loại text/title/list…), gán dòng PyMuPDF vào block có chứa **tâm dòng**. Dòng không thuộc block nào → gom bằng heuristic dưới. Khi không có MinerU (`pdftextlayer`): heuristic:
- Hai dòng liên tiếp cùng block nếu: cùng hướng, cùng loại hiện/ẩn, cỡ chữ lệch ≤ 15%, khoảng baseline ≤ 1.8 × cỡ chữ, chồng nhau theo trục ngang ≥ 30% bề rộng nhỏ hơn.

Đo cho mỗi block (chữ ngang; chữ dọc đổi trục):
- `line_spacing` = trung vị (baseline[i+1] − baseline[i]) / `font_size`; block 1 dòng → giá trị mặc định config (1.15).
- `align` với ngưỡng `tol = 0.5 × font_size`, xét các dòng trừ dòng cuối khi kiểm justify:
  - x0 lệch ≤ tol **và** x1 lệch ≤ tol (≥ 2 dòng trước dòng cuối) → `justify`;
  - chỉ x0 thẳng → `left`; chỉ x1 thẳng → `right`; tâm thẳng → `center`;
  - 1 dòng hoặc không xác định → `left` (đúng đặc tả).
- Chữ dọc: `letter_spacing` = trung vị khoảng cách ký tự theo trục dọc / `font_size`.

Có thể tái dùng ý tưởng từ BT: `group_output` (gom box, `utils/textblock.py:1038`) và `balanced_flow_breaks`; BT **không** có sẵn bước ước lượng line spacing/align [01-B §6].

### 5.4 Module MinerU

- `detector_mineru.py`: `@register_textdetectors('mineru')`, params literal:
  - `api_url` (editor), `api_key` (secret, được để trống), `endpoint_type` (selector `local_sync | local_async | cloud_v4`), `backend` (selector `pipeline | vlm | hybrid`, gửi tuỳ chọn nếu API hỗ trợ), `timeout_s`, `poll_interval_s`, `full_page_raster` (checkbox), `raster_detector` (selector: detector raster chạy tiếp trên vùng ảnh, mặc định `ctd`, hoặc `none`).
- `mineru/client.py`: interface chung

```python
class MinerUClient(Protocol):
    def health(self) -> dict: ...
    def parse(self, pdf_path: str, page_range: tuple[int, int] | None, stop_event) -> dict: ...  # trả middle.json
```

- Adapter:
  - `local_sync`: `POST {api_url}/file_parse` (multipart), yêu cầu trả `middle_json`.
  - `local_async`: `POST /tasks` → poll `GET /tasks/{id}` → `GET /tasks/{id}/result`. Kiểm tra tiền tố `/v1` qua `/health` hoặc thử lần lượt.
  - `cloud_v4`: `POST /api/v4/file-urls/batch` lấy URL upload → PUT file → poll `GET /api/v4/extract-results/batch/{batch_id}` → tải zip kết quả → đọc `*_middle.json`. Token bắt buộc: báo lỗi rõ nếu trống. Kiểm tra trước giới hạn 200 MB / 600 trang; file lớn hơn thì chia range.
- **Cache** kết quả theo `(sha256 PDF, page_range, endpoint, backend)` trong `<tên>.pdftrans/cache/mineru/` — MinerU xử lý cả file một lần, các trang sau đọc cache.
- `mineru/layout.py`: chuẩn hoá `middle.json` → danh sách block (loại, bbox pt, text nếu có) + vùng ảnh; tự phát hiện bbox bị chuẩn hoá (0–1 hoặc 0–1000) và quy đổi bằng `page_size`.
- `detect_page` của MinerU:
  1. Lấy kết quả MinerU (cache/gọi API).
  2. Ghép block text của MinerU với dòng PyMuPDF (5.2–5.3) → `pdf_text` (dòng hiện) / `pdf_hidden` (dòng ẩn). Text lấy từ PDF (chính xác hơn OCR của MinerU); nếu block MinerU không có dòng PDF nào (trang scan không text layer) → tạo box `source="image"` với text của MinerU làm OCR sẵn (đây là phần "điền text OCR" đặc tả cho phép trong text detection).
  3. Nếu `raster_detector ≠ none`: chạy detector đó trên các vùng ảnh (`image_regions`) theo `detect_page` mặc định → box `image`.
  4. Gộp bằng `merge_detections`.
- Lỗi mạng/timeout → `ModuleRunError` với thông báo rõ (BT đã có cơ chế hiện dialog lỗi).

### 5.5 `merge_detections(existing, new)`

- Bỏ box mới nếu với một box cũ bất kỳ: IoU ≥ 0.5 **hoặc** ≥ 80% diện tích box mới nằm trong box cũ (ngưỡng trong config).
- Box cũ giữ nguyên `id`, text, bản dịch.
- Mask: OR theo từng `(page, xref)`.
- Sắp thứ tự: trên→dưới, trái→phải (không dùng `sort_regions` của BT vì nó tự chuyển sang phải→trái khi có box dọc).
- Ghi chú: hàm `union_area` của BT thực chất tính diện tích giao — viết lại, đặt tên đúng.

---

## 6. OCR

| BT | PT |
|---|---|
| `run_ocr` xoá `blk.text` mọi block rồi `blk.text = postprocess_ocr_text(blk.get_text())` → nối dòng (`modules/ocr/base.py:89-94`) | `run_ocr` chỉ nhận box cần OCR; **không** gọi `get_text`; `text` giữ dạng list theo dòng |
| Engine có thể trả số chuỗi ≠ số dòng (lọc theo prob, `split_textblk`) | Base chuẩn hoá: `len(text) == len(lines)`; dòng hỏng = `''` |
| Một số engine tự bỏ `\n` (`ocr_llm`, `ocr_google_vision`, `ocr_windows`…) | Engine theo vùng trả chuỗi nhiều dòng → base tách theo `\n` rồi khớp với `lines` (thừa → nối vào dòng cuối, thiếu → `''`) |

- OCR chạy trên **ảnh nhúng ở độ phân giải gốc** (crop theo `pt_to_img_px`). Box `pdf_hidden`: mặc định **không** OCR (đã có text); OCR lại khi bật `force_ocr`.
- Box tạo từ detector raster có `lines` từ detector (đa giác px) → đổi sang `LineInfo` pt.
- Giữ các engine Latin: `mit48px`/`mit48px_ctc`, `ppv6_onnx`, `windows` (Windows), `llm`, `google_vision`. Bỏ `manga_ocr`, `paddleVL_manga`, `stariver`, `hayai_supernova` (đặc thù Nhật/manga hoặc dịch vụ riêng).

---

## 7. Inpaint (xoá chữ gốc)

Chọn cách xoá theo `source`:

| `source` | Cách xoá | Khi nào thực hiện |
|---|---|---|
| `pdf_text` | Redact theo **bbox từng dòng** (co vào 0.5pt để không chạm dòng kề), `images=PDF_REDACT_IMAGE_NONE`, line art giữ nguyên | Lúc **render** (PdfRenderer), không sửa PDF gốc |
| `pdf_hidden` | Inpaint pixel ảnh nhúng (mask sinh từ bbox dòng → px ảnh, nới 1–2 px) **và** redact text ẩn | Inpaint ở stage inpaint; redact lúc render |
| `image` | Inpaint pixel ảnh nhúng bằng mask của detector | Stage inpaint |

- Inpainter giữ nguyên contract BT `_inpaint(img, mask, textblock_list)` [01-C §3]; PT gọi trên **ảnh nhúng gốc** (`Pixmap(doc, xref)`), không trên raster trang. Ảnh có SMask/alpha: tách alpha, inpaint RGB, ghép lại. CMYK/Gray: đổi sang RGB để inpaint, khi ghi lại giữ nguyên RGB (chấp nhận).
- Kết quả lưu `images/p{trang}_x{xref}.png`; canvas hiển thị lớp inpaint từ đây (giống `inpaintLayer` của BT).
- **Ảnh dùng chung xref** (cùng ảnh xuất hiện nhiều chỗ/nhiều trang): không `replace_image` (sẽ đổi mọi chỗ) mà lúc render `delete_image` tại chỗ đó + `insert_image` ảnh mới vào đúng rect. Phát hiện bằng đếm số lần xref xuất hiện trong `get_image_info` của toàn tài liệu.
- Inpaint thủ công trên canvas (DrawingPanel của BT): nét vẽ ở scene (pt) → ánh xạ về px ảnh nhúng theo xref; vùng nằm ngoài mọi ảnh → bỏ qua (nền trang không phải ảnh thì không cần inpaint).
- Giữ: `inpaint_default` (OpenCV), `patch_match`, `aot`, `lama`. Bỏ: Qwen/Flux, `inpaint_llm`. `patch_match` nạp DLL khi import → bọc để thiếu lib thì báo lỗi rõ, không làm hỏng registry.

---

## 8. Translator

- Giữ contract BT `_translate(List[str]) -> List[str]` và `translate_textblk_lst` [01-C §3]; đầu vào mỗi box là `translation_input()` (mục 3.1).
- Ngôn ngữ: `English` → `Tiếng Việt` (tên hiển thị như BT). Kiểm tra từng translator hỗ trợ tiếng Việt (DeepL bản hiện tại thiếu; m2m100 dùng `'Vietnamese'` — chuẩn hoá `lang_map`).
- LLM translator: giữ lõi (`trans_llm.py`, `llm_translation_contract.py`, glossary). **Chia lô** theo số ký tự/ token cho trang PDF dày chữ (BT gửi một request cho cả trang). Khớp kết quả theo `id` box thay vì chỉ số 1..N. Bỏ history/summary/memory (giai đoạn này).
- Translator Google nuốt lỗi trả chuỗi rỗng → đổi thành ném lỗi để pipeline biết.
- Bản dịch đặt vào `translation`; đổi bản dịch → `fit_state` về `none` để fit lại.

---

## 9. Fit layout bản dịch — gói `textfit`

BT không có bước tương ứng: layout BT dựa trên bóng thoại, chỉ co cỡ chữ, wrap bằng Qt và còn ghi `\n` vào `translation` [01-F]. PT viết mới, **không import Qt**, đo bằng `fitz.Font`.

### 9.1 Thành phần

| File | Nội dung |
|---|---|
| `metrics.py` | `FontCache`: `fitz.Font` theo đường dẫn; `width(text, size)`; ascender/descender; kiểm `has_glyph` cho mọi ký tự (thiếu → caution `font_missing_glyph`) |
| `wrap.py` | Wrap theo bề rộng: tôn trọng `\n` cứng, không ngắt giữa từ (từ dài hơn bề rộng → ngắt ký tự), có thể dùng `balanced_flow_breaks` của BT cho dòng cân |
| `pitch.py` | `min_pitch(font, size)`: render "ỵ" trên, "Ổ" dưới vào pixmap trong RAM, giảm dần khoảng baseline đến khi ink chạm, trả giá trị ngay trước đó; cache `(font_file, size)` |
| `obstacles.py` | Tập vật cản của trang: các box khác (theo `xyxy` hiện hành), ảnh (bbox), lề trang (`page_margin_pt`, config) |
| `layout.py` | `LayoutResult`: danh sách dòng (text, x, baseline, width) theo align; justify = rải khoảng trống giữa các từ (trừ dòng cuối); chữ dọc đổi trục |
| `fit.py` | Thuật toán fit (9.2) trên **bản sao** trạng thái trang |

### 9.2 Thuật toán (mỗi box, chữ ngang)

```
for box in page.blocks sắp trên→dưới, trái→phải, bỏ qua box locked / chưa có bản dịch:
    snapshot = copy(page geometry)
    W = width(box); lines = wrap(translation, W)
    if fits_height(lines, box.line_spacing): commit; continue

    # 1. Giãn ngang theo align đến vật cản
    left_lim, right_lim = nearest obstacles theo trục ngang trong dải [box.y0, box.y1]
    left → nới x1 tới right_lim; right → nới x0 tới left_lim;
    center/justify(center: giãn đều; justify: như left)
    lines = wrap(translation, W_mới); if fits: commit; continue

    # 2. Thu line spacing
    ls_min = min_pitch(font, size) / size
    thử giảm line_spacing từ hiện tại xuống ls_min (bước 0.01) đến khi vừa
    if fits: commit; continue

    # 3. Đẩy xuống (dùng ls_min)
    need = chiều cao cần − chiều cao box; box.y1 += need
    push_chain(box, need):
        hàng đợi = [box]
        while hàng đợi: b = pop
            for o in objects (box khác + ảnh) nằm dưới b và giao theo trục ngang, có o.y0 < b.y1:
                d = b.y1 − o.y0 (+ khoảng cách ban đầu giữa chúng)
                o.y0 += d; o.y1 += d; push(o)
    if mọi object còn trong trang (y1 ≤ page.height − page_margin_pt): commit; continue

    # 4. Huỷ
    restore(snapshot); box.caution = {code: "fit_overflow"}; box.fit_state = "reverted"
```

- Huỷ = khôi phục **toàn bộ** thay đổi do box đó gây ra (kể cả chuỗi đẩy) — đã chốt trong đặc tả.
- **Không** giảm cỡ chữ.
- Chữ dọc: thay "line spacing" bằng `letter_spacing`, giãn theo trục dọc, đẩy theo trục ngang (cột kề) — cùng khung thuật toán, hoán trục.
- Ảnh bị đẩy: ghi offset vào `pages[].images[].moved_to` (bbox mới); PdfRenderer dời ảnh lúc render.
- Kết quả fit ghi `fit_xyxy`, `xyxy`, `line_spacing`, `fit_state`; giữ `orig_xyxy` để hoàn tác bằng tay.
- Vector graphics (khung, kẻ, nền màu) **không** tham gia vật cản/không bị dời ở giai đoạn này.

### 9.3 Preview trên canvas

- Trong lúc sửa, `TextBlkItem` vẽ chữ bằng Qt nhưng **theo đúng các dòng và vị trí trong `LayoutResult`** (không để Qt tự wrap), nên ngắt dòng khớp PDF.
- Chế độ "Xem bản render": canvas hiển thị pixmap của trang do `PdfRenderer` tạo trong RAM — khớp tuyệt đối với file xuất.

---

## 10. Render PDF — `pdf/renderer.py`

```
out = fitz.open(pdf_gốc)                         # luôn từ bản gốc, không render chồng
for page in range:
    1. redact: bbox dòng của box pdf_text + pdf_hidden đã có bản dịch (hoặc đánh dấu "xoá")
       apply_redactions(images=PDF_REDACT_IMAGE_NONE, graphics=PDF_REDACT_LINE_ART_NONE)
    2. ảnh: có bản inpaint → replace_image(xref, filename) nếu xref không dùng chung,
            ngược lại delete_image + insert_image(rect)
            ảnh có moved_to → delete_image + insert_image(rect mới) (dùng ảnh inpaint nếu có)
    3. text: với mỗi box có bản dịch → LayoutResult → TextWriter.append từng dòng/từ
            (font = fitz.Font(fontfile), size, color); tw.write_text(page)
out.subset_fonts(); out.save(<tên>.vi.pdf, garbage=3, deflate=True)
```

- Font: `font_file` của box → config `default_font_path` → Windows `C:\Windows\Fonts\times.ttf` → Linux fallback Liberation Serif / Tinos (tìm qua `font_registry` của BT, phần parser). Không tìm thấy → dừng render với thông báo rõ.
- Nhúng font + subset → chữ Việt là text vector, tìm kiếm/copy được.
- Box `caution` vẫn render (với geometry đã khôi phục); báo số box caution sau khi xuất.

---

## 11. Giao diện

Giữ khung BT (TitleBar, LeftBar, PageList, Canvas, DrawingPanel/TextPanel, BottomBar, ConfigPanel, ModuleParamDialog, theme). Sửa:

| Chỗ | Thay đổi |
|---|---|
| Mở file | Mở `.pdf` (menu, kéo thả, recent); tự mở `<tên>.pdftrans.json` nếu có |
| PageList | Thumbnail render bằng PyMuPDF (lazy, thread riêng); biểu tượng trạng thái trang (đã detect/dịch/fit, có caution) |
| Canvas | Scene tính bằng **pt**: `baseLayer.rect = page.rect`; raster trang ở `raster_dpi` đặt với `setScale(72/dpi)`; gom mọi đổi toạ độ vào `pdf/geometry.py`; zoom cao → render lại raster DPI cao hơn (debounce) |
| Lớp ảnh | `inpaintLayer`: raster trang + ảnh đã inpaint đè đúng rect; opacity slider giữ như BT |
| Textbox | Viền: hồng (chọn), xanh (textblock mode), **vàng (caution)** hiện ở mọi chế độ + tooltip lý do; tuỳ chọn vẽ `orig_xyxy` nét đứt |
| TextPanel | Rút gọn: font, cỡ, màu, bold/italic, align (4 kiểu), line spacing, letter spacing, hướng, nút "Fit lại", "Khôi phục bbox gốc", "Khoá" |
| BottomBar | Thêm selector **Quality checker** |
| Menu | "Render PDF", "Render trang hiện tại (xem trước)", "Khôi phục từ backup" |
| Undo | Giữ 2 `QUndoStack` của BT cho thao tác trên trang; thao tác nhiều trang (fit range, QC) → backup JSON + lệnh khôi phục |
| Bỏ | Effect/transform/ruby/vertical CJK panel, codex, PS bridge, spellcheck, merge, update, font refresh, `render_result_img` |

---

## 12. Quality checker

- Registry mới `qualitychecker` (file `qc_*.py`, decorator `@register_qualitychecker`), cùng cơ chế params → UI.

```python
class QualityCheckerBase(BaseModule):
    def check(self, proj, pages: list[int], stop_event) -> QCResult: ...   # public
    def _check(...) -> QCResult: ...                                        # hook

@dataclass
class QCResult:
    patches: list[BlockPatch]   # {page, block_id, attr, new_value, reason}
    report: list[str]
```

- **`ProjectPatcher.apply(patches)`** — đường duy nhất để QC sửa JSON:
  - whitelist thuộc tính sửa được (config: `translation`, `align`, `line_spacing`, `font_size`, `xyxy`, `color`, `caution`…);
  - validate kiểu/giá trị (toạ độ trong trang, align thuộc 4 giá trị, số dương…);
  - chỉ áp vào box có `id` khớp và không `locked`;
  - backup JSON trước khi ghi; ghi một entry undo (khôi phục toàn bộ backup).
- `qc_basic.py` (khung thuật toán, phát triển sau): ví dụ dò box chưa dịch, box caution, box thiếu glyph.
- `qc_llm_checker.py`:
  1. Params: `profile` (LLMProfile của BT), `prompt_file`, `attributes` (check_group), `send_pdf` (gốc/bản dịch/cả hai/không), `send_images`.
  2. Render range trang → PDF tạm (gốc + bản dịch qua `PdfRenderer`), ảnh trang (PNG).
  3. Trích JSON các box: `id` + attributes đã chọn.
  4. Ghép prompt soạn sẵn + JSON (nguyên tắc "dữ liệu không phải lệnh" của BT).
  5. Gọi LLM qua `LLMChatRequester` (OpenAI-compatible). **Thêm** part file PDF (`{"type":"file","file":{filename, file_data}}`) và cờ `support_pdf` trong profile; provider không nhận PDF → gửi ảnh trang thay thế.
  6. Parse JSON chịu lỗi (bóc code fence, cắt `{…}` — mẫu của BT), chuyển thành `BlockPatch`, đi qua `ProjectPatcher`.

---

## 13. Config mới (gom một chỗ)

| Khoá | Mặc định |
|---|---|
| `pdf.raster_dpi` | 144 |
| `pdf.default_font_path` | `C:\Windows\Fonts\times.ttf` (Win) / fallback Liberation Serif, Tinos |
| `detect.keep_existing_blocks` | true |
| `detect.dedup_iou` / `detect.dedup_contain` | 0.5 / 0.8 |
| `detect.full_page_raster` | false |
| `ocr.force_ocr` | false |
| `layout.default_line_spacing` | 1.15 |
| `layout.page_margin_pt` | 18 |
| `layout.line_spacing_step` | 0.01 |
| `project.backup_keep` | 10 |
| `render.output_suffix` | `.vi.pdf` |

---

## 14. Bảng ánh xạ file BT → PT

| BT | PT | Hành động |
|---|---|---|
| `modules/base.py`, `lazy_registry.py`, `utils/registry.py` | giữ tên | Giữ; thêm registry `qualitychecker`; deepcopy `params` theo instance |
| `utils/config.py` | giữ | Sửa: thêm khoá mục 13, thứ tự stage, bỏ khoá manga |
| `modules/textdetector/base.py` | giữ | Sửa: thêm `detect_page`, `DetectResult` |
| `detector_ctd.py`, `ctd/*` | giữ | Giữ (chạy trên ảnh nhúng) |
| — | `detector_mineru.py`, `mineru/*`, `detector_pdftextlayer.py`, `pdf/textlayer.py` | Mới |
| `modules/ocr/base.py` | giữ | Sửa: bỏ join, chuẩn hoá 1-1 dòng |
| `modules/inpaint/*` (default, lama, aot, patch_match) | giữ | Giữ contract; bọc import patch_match |
| `modules/translators/base.py`, google, m2m100, llm | giữ | Sửa: `translation_input()`, chia lô, khớp `id`, lỗi rõ |
| `modules/llm_chat.py`, `llm_vision.py`, `utils/llm_profiles.py`, `secret_store.py` | giữ | Sửa: part PDF, `support_pdf` |
| — | `modules/qualitychecker/*`, `utils/project_patcher.py` | Mới |
| `utils/textblock.py` | giữ tên | Viết lại (`PdfTextBlock`) |
| `utils/proj_imgtrans.py` | `utils/proj_pdftrans.py` | Viết lại theo mục 3.2 |
| `utils/text_layout.py`, `ui/text_engine/*layout*`, `pipeline_formatting.py` | `textfit/*` | Thay bằng gói mới |
| — | `pdf/document.py`, `pdf/geometry.py`, `pdf/renderer.py` | Mới |
| `ui/module_manager.py` | giữ | Sửa: mục 4.2 |
| `ui/mainwindow.py`, `mainwindowbars.py`, `canvas.py`, `run_pipeline_dialog.py`, `drawingpanel.py` | giữ | Sửa: mục 11 |
| `ui/text_engine/item.py`, `geometry.py`, `editing/*`, `formatting/*` | giữ | Rút gọn, vẽ theo `LayoutResult` |
| `ui/custom_widget/*`, `framelesswindow/*`, `menu_style.py`, `icon_rendering.py`, `resources/*` | giữ | Giữ nguyên |
| effects, transforms, ruby, vertical CJK, codex, PS bridge, spellcheck, merge, update, font refresh, `merger.py`, docx | — | Bỏ |

---

## 15. Kế hoạch test (cho Bước 3)

`tests/gen_test_pdfs.py` sinh PDF (ảnh hardsub vẽ bằng PIL — chỉ dùng để **tạo** dữ liệu test; text vector bằng PyMuPDF, font Times New Roman):

| File | Nội dung | Kiểm tra |
|---|---|---|
| `t1_hardsub_plain.pdf` | Ảnh to có chữ vẽ sẵn, không text layer | detector raster + OCR + inpaint ảnh |
| `t2_hardsub_hidden.pdf` | Như t1 + text layer ẩn (render mode 3) đúng vị trí | `pdf_hidden`, mask từ bbox, redact text ẩn |
| `t3_softsub_bigimage.pdf` | Ảnh to + text vector trên nền trắng | `pdf_text`, redact, render |
| `t4_multi_images.pdf` | Nhiều ảnh nhỏ (có ảnh chứa chú thích chữ) + text vector | trộn `pdf_text` + `image`, giữ box cũ khi chạy lại detection |
| `t5_vertical.pdf` | Text dọc | hướng, letter spacing |
| `t6_align.pdf` | Box trái/giữa/phải/justify, box 1 dòng | đo align |
| `t7_fit.pdf` | Box chật để bản dịch giả lập dài: giãn ngang, thu spacing, đẩy dây chuyền, và 1 ca tràn trang | fit + caution |
| `t8_shared_xref.pdf` | Một ảnh dùng ở 2 chỗ | thay ảnh không lan sang chỗ khác |

Unit test: `textlayer` (phân loại hiện/ẩn, `\xa0`, NFC), đo align/line spacing, `merge_detections`, `geometry` (px↔pt, ảnh lật), `pitch.min_pitch`, `fit` (từng nhánh + rollback), `ProjectPatcher` (whitelist, validate, backup/undo), MinerU adapter với server giả (HTTP mock) cho cả 3 endpoint.

---

## 16. Rủi ro & điểm còn mở

1. **MinerU**: giao thức đổi theo phiên bản (`/v1`, uploads/jobs → tasks). Cần một server thật (local hoặc token cloud) để kiểm thử cuối; trong Bước 3 dùng server giả theo tài liệu.
2. **Trang xoay / CropBox ≠ MediaBox**: cần test thật; có thể phải chuẩn hoá toạ độ qua `page.rotation_matrix`.
3. **Redact theo bbox dòng** có thể xoá ký tự của dòng khác nếu các dòng chồng nhau (line spacing rất nhỏ) — co bbox và kiểm tra lại bằng texttrace sau redact.
4. **Ảnh có alpha/mask phức tạp** (SMask, ImageMask, JPX): inpaint và ghi lại có thể đổi màu nhẹ.
5. **Kết quả MinerU trên trang scan** (không text layer): text của MinerU dùng làm OCR sẵn — độ chính xác phụ thuộc backend.
6. **Hiệu năng `min_pitch`** bruteforce: cache theo (font, cỡ), làm tròn cỡ chữ 0.5pt để tăng tỉ lệ trúng cache.
7. **Sai lệch preview Qt và PDF**: chấp nhận khác biệt nhỏ về nét chữ; vị trí dòng luôn lấy từ `LayoutResult` nên ngắt dòng khớp.

### Quyết định mới trong tài liệu này (chưa có trong đặc tả)

- Thêm detector phụ `pdftextlayer` (không cần MinerU) để chạy offline và test.
- Lề trang cho fit: `page_margin_pt = 18`.
- Line spacing mặc định khi box chỉ 1 dòng: 1.15.
- Box `pdf_hidden` mặc định không OCR lại.
- File xuất: `<tên>.vi.pdf`; thư mục làm việc `<tên>.pdftrans/`.
- Ảnh dùng chung xref: thay tại chỗ (delete + insert), không `replace_image`.

