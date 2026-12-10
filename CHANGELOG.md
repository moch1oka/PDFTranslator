# Changelog

## Chưa phát hành

- Cài đặt kiểu BallonsTranslator: `scripts\install.bat` (cách A: Python 3.12 portable + pip + uv trong
  `python\`; cách B `-Method venv`: `.venv` từ Python có sẵn), PyTorch chọn theo GPU (cu128 / cu118 /
  CPU, `-Torch` để ép), `launch_win.bat` để mở. `python -m pdftranslator.utils.package_installer torch`.
- Module thiếu thư viện thì tự `pip install` khi chọn (torch đúng bản CUDA/CPU, mirror PyPI); model tự
  tải theo danh sách kiểu BT (nhiều file, zip, sha256 được nhớ theo cỡ + ngày sửa, mirror Hugging Face).
- OCR đám mây nhanh hơn, học theo moch1oka/ocr-sub-cloud: gửi nhiều dòng một lúc (`threads`, mặc định
  16), giữ kết nối mỗi luồng, không chờ giữa hai request (`min_interval`, mặc định 0; BT chờ 1,5 s mỗi
  dòng), gửi lại khi gặp 429/5xx. `google_lens` trên 5 trang scan cuốn Giải phẫu: 181 dòng trong
  9,7 s (trước khoảng 5 phút), chữ y như khi chạy từng dòng. Gợi ý ngôn ngữ (`language`, mặc định `auto`)
  lấy theo ngôn ngữ nguồn của project, không còn cố định tiếng Nhật. Lỗi mạng/429 nay báo lỗi rõ
  thay vì trả dòng rỗng.
- Module Lens lấy từ BT đổi tên `google_lens_exp` → `google_lens`; config cũ tự chuyển (lựa chọn + tham số; bỏ `delay`, `target_language` đã thay bằng `min_interval`, `language`, nên không còn cảnh báo "Found invalid google_lens config" khi mở app).
- OCR mới `bing_ocr` (Bing Visual Search, miễn phí, không cần key, tự cài `curl_cffi`): 181 dòng trong
  21 s; trên bản scan tiếng Việt đọc kém Lens một chút (còn "bán", "mô tá"). Như owocr/LunaTranslator:
  đi theo redirect tải ảnh sang máy chủ Bing khu vực.
- OCR chạy trên máy lấy từ owocr / LunaTranslator (thư viện tự cài khi chọn):
  - `oneocr`: OCR của Snipping Tool Windows 11, offline, không cần GPU, 60–100 ms/dòng; đọc đúng Việt, Nhật,
    Trung, Hàn, Anh trên chữ in sạch. Scan Murphy (tiếng Anh): 143/158 khối giống Lens (Bing 135). Scan
    Giải phẫu (tiếng Việt): sau Lens và Bing, còn sót dấu ("phầu", "Chú biên"). Lấy 3 file
    (oneocr.dll, oneocr.onemodel, onnxruntime.dll) từ `data/models/oneocr`, `~/.config/oneocr` hoặc
    Snipping Tool đã cài; chạy trong tiến trình con vì `onnxruntime.dll` của nó trùng tên với bản pip
    mà app đã nạp (LunaTranslator cũng làm vậy).
  - `rapidocr`: PaddleOCR PP-OCRv6/v5 trên ONNX Runtime; `auto` chọn v6 (Latin, Trung, Nhật) hoặc bộ nhận
    dạng v5 của ngôn ngữ (Hàn, Kirin, Thái, Ả Rập...). Mặc định chỉ nhận dạng (ảnh dòng đã là một dòng),
    khoảng 80 ms/dòng; bật "Detect lines in crop" cho box của detector ảnh có thể gộp nhiều hàng.
  - `easyocr` (PyTorch, 80+ ngôn ngữ, có tiếng Việt), `meikiocr` (tiếng Nhật in/game, ~80 ms/dòng).
  - Không lấy: Tesseract (phải cài riêng tesseract.exe; đã bỏ), NDLOCR-Lite (gói pip cài thẳng các module `ocr`, `config`, `model` vào site-packages và
    hạ numpy), WeChat/QQ OCR (cần WeChat + DLL riêng của Luna), Apple Vision/Live Text (chỉ macOS).
    TTime chỉ có PaddleOCR (đã có), immersive-translate không có mã nguồn OCR.
- `google_screen_ai_ocr` (Chrome Screen AI): giải phóng module rồi tải lại (giải phóng bộ nhớ, đổi OCR qua lại,
  hai bản module) làm **sập cả app** (0xC0000409) vì DLL bị khởi tạo lần hai sau `UninitializeOCR`; nay
  cả tiến trình dùng chung một engine. Đo lại: chữ sạch 5 ngôn ngữ đúng, 30–120 ms/dòng; scan Giải phẫu 33/53
  khối giống Lens (Bing 36, OneOCR 28), scan Murphy 145/158 (OneOCR 143, Bing 135), 22–27 dòng/s.
- Dịch: số mục mà máy dịch làm rơi dấu chấm ("3.6. Movements" → "3.6 Các chuyển động", m2m100) được trả
  lại "3.6."; trước chỉ sửa chiều ngược lại ("4 It" → "4. Việc").
- `windows_ocr` báo thiếu bộ nhận dạng tiếng Việt: nay gợi ý `google_screen_ai_ocr`/`oneocr` (offline),
  `google_lens`/`bing_ocr` thay vì chỉ `llm_ocr`.
- `google_lens` đọc dấu mũ thành chữ "hat" ở dòng chữ in hoa cắt sát ("HÀ NỘI - 2025" thành
  "H hat A N hat QI - 2025", trang 1 cuốn Giải phẫu, lần nào cũng vậy): gặp chữ đó (ngoài tiếng Anh) thì
  gửi lại dòng đó với lề màu nền quanh ảnh. Không thêm lề cho mọi dòng: thử trên cả hai sách thì Lens đọc
  sai chỗ khác và đọc thêm cả chấm đầu dòng, chữ lề ("C When", "1 They"). Các dòng khác gửi y như cũ.
- Nút "OCR box" bị tắt với box của lớp OCR ẩn (`pdf_hidden`, sách scan) nên bấm không có phản hồi gì:
  nay bật cho cả loại box này (box đọc ra rỗng thì giữ chữ cũ, như pipeline). Nút bị tắt (box của lớp
  chữ thật trong PDF) nay mờ, viền đứt nét và có chú thích lý do; trước trông y như nút bật. Bấm xong,
  thanh dưới báo "text updated" / "same text as before" / "read nothing, text kept".
- Hộp Run: ô "Pages to Run" chỉ hiện được một chữ số ("7" của 730) vì stylesheet chừa 36 px cho nút tăng/giảm đã ẩn; nay hiện đủ số trang (thử 730, 12000).
- `google_lens` không còn in dòng DEBUG "Lens server returned non-critical error: Type=0" cho mỗi dòng chữ
  (mọi phản hồi của Lens đều có trường lỗi rỗng này; lỗi thật vẫn được báo).
- Lưu ý PaddleOCR (`ppv6_onnx`, `rapidocr`): bộ ký tự PP-OCRv6 thiếu phần lớn chữ Việt có dấu chồng
  (ả, ạ, ấ, ữ, ờ...) nên "Những" thành "Nhng"; tiếng Việt nên dùng `google_lens`, `bing_ocr`, `easyocr`
  hoặc `oneocr`.
- Engine tự phát hiện dòng (Bing, OneOCR, RapidOCR, EasyOCR, meikiocr): mẩu bị cắt đôi ở khoảng trống rộng
  được ghép lại thành một hàng; mẩu của dòng trên/dưới lọt vào phần đệm ảnh dòng bị bỏ.
- Cài thư viện tự động: không cài `opencv-python-headless` khi đã có `opencv-python` (rapidocr,
  meikiocr, easyocr đòi bản headless, cài vào sẽ ghi đè `cv2`); phần còn lại cài đúng như pip tính.
- Sách scan có lớp OCR sẵn (cuốn Giải phẫu): dấu thanh mà lớp OCR cũ đọc thành chữ rác riêng
  (`1 •`, `* * A`, `Ấ` trên dòng tiêu đề) không còn thành box nhỏ đè lên dấu; chỉ bỏ mẩu ≤ 3 chữ/số,
  nhỏ hơn 0,65 lần dòng chữ thật nó nằm trên, của lớp OCR ẩn (cả cuốn 730 trang: 18 mẩu, toàn rác).
- "OCR boxes that already have text" (Force OCR) nay đọc lại cả box của lớp OCR ẩn bằng module OCR
  đang chọn, từ ảnh gốc, từng dòng ("ngưòi … cuôn Giải phân" → "người … cuốn Giải phẫu"); dòng nào
  module không đọc được thì giữ chữ cũ. Trước đây OCR chỉ chạy trên box lấy từ ảnh.
- `google_lens`, `google_vision`: không chèn dấu cách sau mọi dấu câu nữa ("3.6.", "(H.5)",
  "PGS.TS.", "2,5 cm" giữ nguyên).
- Sửa sau khi chạy thử thật từng module:
  - Translator không có model (deepl, …) giờ cũng tự cài thư viện trước khi dịch.
  - Cài thêm `torchvision`/`torchaudio` lấy đúng bản đi với torch đang có (không cài lại torch); pip
    đổi một gói đang nạp thì báo khởi động lại thay vì chạy tiếp với thư viện lệch bản.
  - `google_screen_ai_ocr` tự tải thành phần ScreenAI; `google_vision` gửi key qua header (không lọt
    vào log), báo thiếu key / lỗi API thay vì trả chuỗi rỗng; `stariver_ocr` báo thiếu tài khoản,
    không ghi file lỗi vào thư mục đang đứng.
  - `llm_inpaint` không thử lại lỗi cấu hình; lỗi HTTP của LLM chỉ ghi lý do ngắn (không in cả
    trang HTML) kèm địa chỉ đã gọi.
- OCR từ BallonsTranslator: `mit48px`, `mit48px_ctc`, `manga_ocr`, `ppv6_onnx`, `PaddleOCRVLManga`,
  `hayai_ocr_v2_7_supernova`, `google_vision`, `google_lens`, `google_screen_ai_ocr`, `stariver_ocr` (chạy trên từng dòng
  như OCR của app; dòng dọc được xoay).
- Translator từ BallonsTranslator: `baidu`, `caiyun`, `deepl`, `yandex`, `sakura`, `sugoi`, `eztrans`.
- Provider LLM dùng chung (OpenAI, Gemini, OpenRouter, DeepSeek, LM Studio, Ollama, Codex đăng nhập
  ChatGPT) cho `llm_ocr`, `llm` và inpainter mới `llm_inpaint` (OpenAI `images/edits` có mask, model ảnh
  qua chat, Codex). Nút chọn module có menu LLM → provider → model và Language → Source/Target.
- Hộp Run theo kiểu BT: bật/tắt từng bước, chọn module + nút cài đặt module, khoảng trang bằng thanh
  kéo hai đầu (trang đã xong đánh dấu xanh), các tuỳ chọn chung của từng bước gập/mở được.
- Chuột phải trang: "Run only this page", "Remove page" (bỏ khỏi pipeline và PDF xuất, khôi phục được,
  hỏi xác nhận có ô không hỏi lại).
- DPI raster 0 = DPI gốc: trung vị DPI các ảnh lớn trong PDF (72–600).
- Settings sắp lại: General (sáng/tối, mở lại project cuối, DPI, đuôi file, sao lưu, thư mục cache +
  dung lượng + xoá + mở, giải phóng VRAM, hiện lại mọi xác nhận, cập nhật + mirror + tự cài thư viện +
  cài PyTorch) → LLM providers → các bước (cài đặt chung ở trên, module ở dưới) → Typesetting → Quality
  check. Đổi thư mục cache thì chuyển cache cũ sang và mở lại PDF đang mở.
- Cập nhật từ fork/nhánh GitHub (git `fetch` + `merge --ff-only`, hoặc release zip có sao lưu), hộp
  Updates và kiểm tra khi mở app; phiên bản hiện dạng `0.1.0+<commit>`.
- Cache PDF (lõi mới, `pdf/cache.py`): mỗi PDF có một thư mục trong thư mục cache (mặc định
  `.pdftrans_cache` cạnh chương trình, đổi được bằng `cache.dir`), tên = tên PDF rút gọn + mã đường
  dẫn, kèm `info.json` (tên, cỡ, ngày tạo/sửa, md5 100 KB đầu, dấu vân tay từng trang). Trong đó:
  ảnh trang JPG, thumbnail, đối tượng gốc từng trang (lớp chữ, ảnh, link) dạng JSON, ảnh inpaint và
  mask. PDF chỉ mở một lần; tách trang chạy nền bằng nhiều tiến trình (trang đang xem làm trước), hỏng
  pool thì tự làm tuần tự. Mở lại: cùng cỡ và ngày sửa thì không tính gì; PDF đổi thì chỉ trang đổi
  được tách lại và ảnh làm việc của trang đó bị bỏ. Project cũ: ảnh inpaint/mask được chuyển vào cache.
  JSON project ghi `fingerprint` (cỡ + md5 đầu file) thay cho sha256 cả file.
- Mở PDF nhanh hơn nhiều: lấy xref ảnh không còn qua `get_image_info(xrefs=True)` (băm mọi ảnh, ~0,1 s
  mỗi trang scan, 46 s với sách 399 trang), nay khớp theo cỡ điểm ảnh, chỉ dùng cách chậm khi một trang
  có hai ảnh cùng cỡ. Cùng kết quả trên 1353 trang thử.
- Python báo quá tải khi CPU chỉ ~30 %: tắt "power throttling" (EcoQoS) của Windows 11 cho tiến trình,
  OpenCV/torch dùng đủ số nhân.
- Preview bản dịch trực tiếp trên canvas, không cần render PDF: ảnh trang → ảnh đã inpaint đúng vị trí
  → che chữ gốc của box đã dịch → bong bóng nới → bản dịch, xếp bằng đúng code và font của bộ render
  PDF (kết quả trùng bản render). Cập nhật ngay khi JSON đổi (pipeline, sửa tay, undo).
- Thanh dưới: bấm biểu tượng của detector / OCR / inpaint / translator để bật/tắt bước đó (combo mờ
  khi tắt); nút góc phải bật/tắt bản dịch, ảnh inpaint, mask (đỏ), vẽ box và viền box (Ctrl+B). Bỏ
  bóng đổ, nút phẳng.
- Khung giữa (preview) luôn chiếm ít nhất 60 % chiều ngang; panel chữ cuộn được thay vì đòi đủ chỗ.
- Kiểu chữ trong dòng (in đậm, nghiêng, gạch chân, gạch ngang, đổi màu, chỉ số trên/dưới như H₂O,
  10⁶) đi được từ OCR tới PDF:
  - OCR trả markdown (`**đậm**`, `*nghiêng*`, `<u>`, `<span style="color:…">`, `^trên^`, `~dưới~`
    và các thẻ HTML tương đương) được đọc bằng markdown-it-py (thay cho pandoc: thuần Python, không
    cần cài file chạy riêng). Chữ gốc vẫn lưu dạng chữ thường, kiểu chữ lưu theo đoạn ký tự trên từng
    dòng (`lines[].styles`) nên mọi luật dọn OCR không đổi. Kiểu chữ chung cả box (cả box in đậm)
    thành kiểu của box.
  - `llm_ocr` có tuỳ chọn "Read bold / italic / underline / colour (markdown)", bật mặc định.
  - Google nhận đoạn có kiểu chữ dạng HTML (endpoint `translateHtml` giữ thẻ trên đúng từ đã dịch),
    từ có chỉ số trên/dưới gửi dạng giữ nguyên không dịch; LLM nhận markdown; translator khác chỉ
    giữ được kiểu chữ chung cả box.
  - Bản dịch có kiểu chữ lưu dạng markdown (`markup: "md"`), sửa tay được trong panel (ô "Translation
    is markdown"). Xếp chữ đo từng đoạn bằng đúng font Bold/Italic cùng họ, gạch chân/gạch ngang vẽ
    bằng nét vector, màu theo từng đoạn.
- Bỏ các luật sửa nội dung bản dịch: bản dịch là của máy dịch, phần mềm chỉ lo định dạng, vị trí và
  hình thức. Đã gỡ: "Unit" → "Bài", giữ nguyên lựa chọn / từ gợi ý / từ
  được luyện tiếng Anh ("is / are", "(leave)", "with might"), dòng công thức "chủ động / bị động", bỏ
  loại từ ("Cái đầu" → "Đầu"), viết hoa chữ đầu theo bản gốc, giữ tiếng Anh cho trang đáp án / hàng
  tiểu từ / trích dẫn tài liệu, sửa nhãn y khoa theo từ điển thuật ngữ.
- Chữ trong ảnh mà bản dịch không vừa khung ở cỡ chữ gốc, kể cả sau khi nới box, thu giãn dòng và
  đẩy box (phải bẻ giữa từ: tab hẹp "Unit 79" thành "Đơ / n vị"), giờ giữ nguyên ảnh gốc, có cảnh báo
  để sửa tay (lý do giữ nguyên mới "unfit"), thay vì vẽ chữ bị bẻ vụn.
- Lời thoại "B:" in chữ hoa nhỏ bị OCR đọc thành "s:" được sửa lại.
- Đầu bo tròn của dải tiêu đề bị lớp OCR đọc thành "<" ("< Reported speech") được bỏ, chữ dịch nằm
  đúng chỗ trong dải thay vì dồn sát mép trái.

- Xếp chữ: nới box chỉ vừa đủ để giữ chiều cao, không kéo thành một dòng dài. Nhãn trong hình giữ dáng
  như bản gốc (giảm giãn dòng → nới trong phạm vi hình → thêm dòng xuống chỗ trống của hình) thay vì
  chạy ngang đè lên hình hoặc lòi ra ngoài.
- Sửa: box từng bị nới ra ngoài hình ở lần xếp trước không còn bị coi là nằm ngoài hình khi xếp lại.
- Lớp OCR ẩn của sách scan:
  - đậm/nghiêng/cỡ chữ tính theo số chữ cái, không theo đoạn dài nhất (câu có hai từ đậm không còn
    bị in đậm cả câu; chỗ trống "....." và chữ viết tay không kéo nhỏ cỡ chữ);
  - ô tròn đầu dòng bị đọc thành "C", "C)", "0" nằm chung dòng với chữ được bỏ, ô tròn trong ảnh
    được giữ lại;
  - mũi tên bị đọc thành "--1", "~", "_." được đổi lại thành "→".
- Dịch: chỗ trống điền từ ("........", "____") được giữ qua bản dịch; dòng tác giả cố ý xuống dòng
  (câu kết thúc sớm, dòng sau là câu mới) được giữ xuống dòng; Google giữ được xuống dòng.
- MinerU: lỗi rớt kết nối khi server đang bận được thử lại thay vì bỏ cả lượt phân tích.
- MinerU chạy được cả sách: thời gian chờ tính theo số trang (900 s cố định bỏ cuộc với 10 trang scan
  trên CPU); sách được gửi từng phần 20 trang, mỗi phần xong được lưu cache nên chạy lại sẽ tiếp tục.
- Bài tập / danh sách trong sách scan:
  - hai cột câu đánh số trên cùng hàng ("1 ... 7 ...") được tách thành hai cột;
  - hàng từ cách xa nhau ("buy   catch   cost") thành từng ô dịch riêng, giữ vị trí;
  - dòng tiếp nối MinerU bỏ sót ("........ £100.") được gộp về câu phía trên;
  - hai mẩu của cùng một dòng (OCR tách đôi) được nối lại trước khi chia cột;
  - ô bảng liệt kê mỗi dòng một từ ("I / she / they") được dịch theo từng dòng;
  - cỡ chữ OCR lệch vài pt so với thân bài được đồng bộ; dòng chỉ có "....." không kéo nhỏ cỡ chữ.
- Dịch: chỗ trống "....." co giãn theo chỗ còn trống thay vì đẩy cả trang; nếu Google tự điền vào
  chỗ trống thì dịch lại câu đó với ký hiệu khác; số thứ tự giữ dạng gốc ("4" không thành "4.");
  rác OCR của chữ viết tay ("cLUL ~ou") bị bỏ.
- Xếp chữ: nhãn OCR thấp hơn khung chữ thật không còn bị coi là tràn (nhãn "Unit" không bị bẻ đôi đè
  lên số); nới ngang tìm độ rộng theo chữ trước rồi mới xét vật cản; khi đẩy box, cả hàng (các ô
  cùng dòng) đi cùng nhau; box giữ nguyên bản gốc (không dịch) không bị đẩy.
- Dòng chỉ đậm một nửa ("go → **went**") vẽ thường; cần hơn 70% chữ đậm mới vẽ đậm.
- Ô bảng liệt kê mỗi dòng một từ ("saw / went") được dịch cả cột một lượt rồi tách lại (không còn
  "saw" → "cái cưa"); nhãn của cùng một hình đồng bộ cỡ chữ
  và đậm/nghiêng; trên trang tiếng Việt, từ đơn viết thường ("amydala") và thuật ngữ mà chính trang
  đó dùng nguyên dạng ("Sarcoidosis") không bị dịch.
- Nhãn trong ảnh (X-quang, siêu âm):
  - Windows OCR đọc ảnh hai lượt (gốc và ảnh xám phóng to hơn), mỗi dòng giữ bản đọc sạch hơn;
  - sửa vị trí nhãn lệch khi Windows OCR tự nắn nghiêng ảnh (nhãn "Head" bị vẽ cao hơn 15 px và chữ
    gốc không bị xoá);
  - nhãn OCR đọc ra chữ vô nghĩa ("P4t lower", "pui•nonaty") được giữ nguyên chữ gốc thay vì vẽ đè
    bản dịch vô nghĩa (lý do giữ nguyên mới: "OCR đọc nhãn ra chữ vô nghĩa").
- Nhãn hình trong sách scan: đọc lại bằng Windows OCR chỉ nhận bản đọc đủ dòng, đủ chữ (không còn
  mất "circum-" / "artery"); nhãn được tách theo khoảng cách dòng khi OCR viết hoa nhầm đầu dòng.
- Bảng không kẻ ô: các ô cùng hàng cách xa nhau ("Sarcoidosis      Lymphoma") không bị gộp.
- Murphy: ô vuông đầu dòng ví dụ bị OCR thành "=", ":J" (khung cao trùm lên dòng trên) được bỏ, không
  còn làm box ví dụ chồng lên dòng tiêu đề; chữ viết tay (đáp án mẫu) OCR thành rác "9~?..~?" thành
  chỗ trống "........".
- Tiêu đề trên nền màu: hai dòng sát nhau được tách đúng; cỡ chữ ước theo chiều cao chữ thường nên
  tiêu đề không còn bị phóng to (tiêu đề phụ lục từng thành chữ 79 pt tràn cả trang).
- Bản dịch lẫn ký tự hệ chữ khác ("nguyên형") được dịch lại, vẫn lẫn thì bỏ ký tự đó.
- Xoá chữ trong ảnh: vùng xoá được tô bằng màu nền xung quanh khi nền phẳng (không còn vệt mờ/bóng
  chữ trên nền trắng của sách scan); màu chữ lấy theo phần nét đậm nhất của chữ gốc.
- Nhãn giữ nguyên chữ gốc trong ảnh được giữ cả khung, không chỉ những dòng OCR đọc được ("Right /
  heart / border" từng mất chữ "heart" khi nhãn bên cạnh được xoá).
- Xếp chữ nhãn: chọn ảnh nhỏ nhất chứa nhãn làm khung (trang scan có thêm ảnh phủ cả trang của ghi chú
  viết tay từng cho nhãn nới ngang ra cả trang); không nới rộng hơn mức cần; hai nhãn có box OCR chồng
  nhau một chút được cắt ở giữa để chữ dịch không dính vào nhau.
- Nhãn hình sách scan: nhãn bị OCR tách đôi ("Medial circorn" / "Ilex femoral artery") được ghép lại
  khi dòng trên kết thúc bằng mẩu từ không có trong sách; nhãn còn mẩu vô nghĩa ("arc um") được giữ
  nguyên chữ gốc.
- Box trùng: box ctd phủ lên dòng MinerU đã đọc được bỏ; bảng có ô cách xa trên cùng hàng được cắt ô;
  đậm/nghiêng của nhãn cùng hình theo đa số.
- Murphy: chữ viết tay (đáp án mẫu) và mẩu rác dính số/ký hiệu ("H9.0", "QA.r", "c&") thành chỗ
  trống; đoạn chỉ có chữ viết tay và dấu chấm được giữ nguyên.
- Sách scan (Murphy):
  - khung hội thoại liệt kê mỗi dòng một câu được tách thành từng câu, mỗi câu đúng dòng của nó
    (Google từng gộp hai câu làm lệch cả khung); cột câu canh lề phải được nhận ra là canh phải;
  - ô số bài ("30.4", "93.2") bị lớp OCR đọc thành rác ("~-.,", "ililliiii•", "G") không còn bị gộp
    vào tiêu đề, ô số giữ nguyên; số trong ô vuông đọc thành chữ to ("W", "CD") được bỏ;
  - dấu "/" bị đọc thành "I" ("(looking I for I you)", "afraid I frightened I scared OF") được sửa
    lại; "~Additional" thành "→ Additional"; "Units 47-48, SO" thành "50";
  - khung lý thuyết: dòng từ khoá ("afraid / frightened OF ...") và dòng ví dụ thụt vào được tách
    riêng thay vì gộp thành một đoạn;
  - câu trả lời ở cuối dòng sau chỗ trống ("Yes, but ...... for ages.") không bị cắt thành hai ô;
  - thêm luật dọn rác chữ viết tay ("hwyen)b", "!':Yl(.g.nt.", "t.h", "CQ-.f"); dòng hỏng quá nửa
    giữ nguyên chữ gốc;
  - khối chỉ có 1-3 chữ in hoa ("RV", "CD") không dịch;
  - dòng thoại lớp OCR bỏ sót ("reservation in your name.") được đọc bằng ảnh thay vì giữ tiếng Anh.
- Khung thoại (speech bubble) trong ảnh:
  - nhận ra khung kín quanh chữ (viền, màu nền, độ dày viền, bo góc); chữ dịch được xuống dòng bên
    trong khung, không chạy đè qua viền;
  - bản dịch dài hơn khung ở cỡ chữ gốc thì vẽ một khung lớn hơn cùng kiểu (nền, viền, bo góc) phủ lên
    khung cũ, đuôi khung giữ nguyên - không bao giờ thu nhỏ chữ;
  - viền khung không bị xoá khi xoá chữ sát viền;
  - hai mẩu của cùng một khung (một dòng do lớp OCR đọc, một dòng đọc bằng ảnh) được gộp thành một câu;
    chữ trong các khung của một trang cùng một cỡ;
  - viền khung bị OCR đọc thành "(" ... ">" / "~" được bỏ (không còn bị coi là rác thành "........").
- Murphy (tiếp):
  - ô vuông trước câu ví dụ bị OCR thành "U", "L", "CJ", "()" không còn lẫn vào câu ("UI don't want"
    từng thành "Giao diện người dùng...");
  - "1/he/she/it" thành "I/he/she/it";
  - danh sách động từ có mũi tên mà lớp OCR làm mất mũi tên ở vài dòng ("see saw" → "bập bênh")
    được thêm lại mũi tên theo các dòng bên cạnh;
  - bảng kẻ ô: dòng OCR vắt qua đường kẻ giữa hai ô ("was I/he/she/it?") được cắt theo đường kẻ;
  - dấu "<" của tab tiêu đề ("< Reported speech") không còn lẫn vào bản dịch;
  - mũi tên chân trang đọc thành "-+" ("Unit 66A -+") thành "→", mã "66A" không bị coi là rác;
  - dòng bài tập phần lớn là chữ viết tay ("You ask: .. .H.~Y.e HO.(A") lấy cỡ chữ của trang thay vì
    cỡ của nét viết tay (từng ra chữ 7.7 pt giữa trang 13.5 pt);
  - đề bài không đẩy được phần bên dưới (hàng từ gợi ý giữ nguyên) thì dãn lên khoảng trống phía
    trên thay vì đè lên hàng từ;
  - hàng từ gợi ý ("fix  help  leave  meet") được dàn lại cách đều khi từ dịch dài hơn từ gốc
    ("sửa chữa"), không còn xuống dòng đè lên câu 1;
  - mục bài tập dài hơn chỗ trống trước dòng chấm ("1 Một chiếc mũ dành cho phụ nữ") chạy tiếp lên
    đầu dòng chấm như chữ viết trên dòng kẻ, thay vì xuống dòng đè lên mục dưới; mẩu chấm cuối
    khối (" ..") không còn kéo dài bản dịch;
  - mục đánh số có dòng sau thụt vào (thụt treo) không còn bị coi là căn giữa;
  - ô số bài tập ("137.3" chữ trắng nền xanh) sát đầu dòng đề không còn bị xóa cùng dòng;
  - tab "Unit" OCR ra toàn ký hiệu rác giữ nguyên ảnh gốc; "use-'s or-'" tách đúng thành
    "-'s", "-'"; mũi tên chân trang "_." thành "→";
  - dấu "/" giữa hai dạng để chọn bị OCR thành "I" ("doesn't I don't", "Does I Do", "it is I they
    are") được đọc lại thành "/";
  - mục bài tập kết thúc bằng dòng chấm không còn bị coi là ô căn phải ("6 Ten pounds aren't
    enough. ......" từng bị đẩy sang phải);
  - "(do)ing", "(s)he", "friend(s)" không còn bị coi là chữ viết tay; "Whafs" thành "What's";
  - dòng lượt lời "You ask: ... / She says: ...", "A: / B:" giữ xuống dòng riêng;
  - bóng thoại có khung OCR lấn qua viền ("(How long ... stay?~") vẫn được nhận ra, viền không
    còn bị xóa.
- Nhãn hình có gạch nối ở cuối dòng ("Coracoid process- / scapula") nối thành
  "process-scapula" thay vì "processscapula" (từng bị coi là chữ OCR hỏng và giữ tiếng Anh).
- Trang scan: các mẩu chữ đọc bằng ảnh (khung thoại, ô số, biển hiệu) không còn bị ép chung một cỡ chữ
  như nhãn của cùng một hình (cả trang là một ảnh); biển hiệu chữ in hoa vẽ trong tranh ("IMMIGRATION")
  được giữ nguyên.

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
