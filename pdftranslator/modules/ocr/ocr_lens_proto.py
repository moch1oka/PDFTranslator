# Ported from BallonsTranslator (GPL-3.0) modules/ocr/ocr_lens_proto.py.
# Lens_OCR_exp.py
# https://github.com/AuroraWright/owocr
import re
import numpy as np
import time
import random
from typing import List, Dict, Any, Tuple, Optional, Union
from math import sqrt
import io
import os
import json

import requests
from PIL import Image, ImageFile

import betterproto

try:
    from .utils.lens_betterproto import *
except ImportError:
    try:
        from .utils.lens_betterproto import *
    except ImportError:
        raise ImportError(
            "Could not import lens_betterproto. "
            "Make sure lens_betterproto.py exists."
        ) from None

from ..exceptions import ModuleRunError
from .cloud_common import SessionPool, Spacing, cloud_lang, post_with_retry

try:
    from .base import register_OCR, OCRBase, TextBlock
except ImportError:

    class OCRBase:
        def __init__(self, **params):
            self.params = params
            self.debug_mode = int(os.environ.get("OCR_DEBUG", 0))
            # Basic logger implementation if run standalone
            import logging

            self.logger = logging.getLogger(__name__)
            if not self.logger.hasHandlers():
                handler = logging.StreamHandler()
                formatter = logging.Formatter(
                    "[%(levelname)-5s] %(name)s:%(funcName)s:%(lineno)d - %(message)s"
                )
                handler.setFormatter(formatter)
                self.logger.addHandler(handler)
            self.logger.setLevel(logging.DEBUG if self.debug_mode else logging.INFO)
            self.logger.info(
                "Running Lens_OCR_exp without .base module. Using placeholder classes."
            )

        def get_param_value(self, key):
            return self.params.get(key)

        def updateParam(self, key, value):
            self.params[key] = value

    def register_OCR(name):
        return lambda cls: cls

    class TextBlock:
        def __init__(self):
            self.xyxy = (0, 0, 0, 0)
            self.text = ""


ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    import fpng_py

    OPTIMIZED_PNG_ENCODE = True
except ImportError:
    OPTIMIZED_PNG_ENCODE = False


def _pil_image_to_bytes(
    img: Image.Image,
    img_format="png",
    png_compression=6,
    jpeg_quality=80,
    optimize=False,
) -> bytes:
    """Converts PIL Image object to bytes of the specified format."""
    if img_format == "png" and OPTIMIZED_PNG_ENCODE and not optimize:
        try:
            rgba_img = img.convert("RGBA")
            raw_data = rgba_img.tobytes()
            image_bytes = fpng_py.fpng_encode_image_to_memory(
                raw_data, img.width, img.height
            )
            return image_bytes
        except Exception:
            pass  # Fallback to PIL

    image_bytes_io = io.BytesIO()
    save_kwargs = {}
    img_to_save = img
    if img_format == "jpeg":
        if img.mode == "RGBA" or (img.mode == "P" and "transparency" in img.info):
            background = Image.new("RGB", img.size, (255, 255, 255))
            try:
                background.paste(img, mask=img.split()[3])
            except IndexError:
                background.paste(img)
            img_to_save = background
        elif img.mode != "RGB":
            img_to_save = img.convert("RGB")

        save_kwargs["quality"] = jpeg_quality
        save_kwargs["subsampling"] = 0
        save_kwargs["optimize"] = optimize
    elif img_format == "png":
        save_kwargs["compress_level"] = png_compression
        save_kwargs["optimize"] = optimize

    img_to_save.save(image_bytes_io, format=img_format.upper(), **save_kwargs)
    return image_bytes_io.getvalue()


# a mark Lens spells out as a word: "HÀ NỘI - 2025" came back "H hat A N hat QI - 2025"
_GLYPH_WORD = re.compile(r"(?<![^\W\d_])hat(?![^\W\d_])")


def spelled_marks(text: str, lang: str) -> bool:
    """Lens named a diacritic instead of reading it ("hat" for a circumflex). Not in English,
    where "hat" is a word.

    >>> spelled_marks('H hat A N hat QI - 2025', 'vi'), spelled_marks('HÀ NỘI', 'vi')
    (True, False)
    >>> spelled_marks('a hat', 'en'), spelled_marks('chát, hạt', 'vi')
    (False, False)
    """
    return not (lang or '').lower().startswith('en') and bool(_GLYPH_WORD.search(text or ''))


def pad_crop(img: np.ndarray) -> np.ndarray:
    """A margin of a quarter of the height around the crop, in the background colour (median of
    the crop's border; repeating the edge smears glyph slivers into letters). With it Lens reads
    the line above right; it is not sent every time: on whole books it read other lines worse
    and picked up bullets and margin marks at the crop's ends.

    >>> pad_crop(np.full((40, 100, 3), 255, np.uint8)).shape
    (60, 120, 3)
    """
    p = max(4, img.shape[0] // 4)
    edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).reshape(-1, *img.shape[2:])
    out = np.empty((img.shape[0] + 2 * p, img.shape[1] + 2 * p) + img.shape[2:], img.dtype)
    out[...] = np.median(edge, axis=0).astype(img.dtype)
    out[p:-p, p:-p] = img
    return out


def _preprocess_image_for_lens(img: Image.Image) -> Tuple[Optional[bytes], int, int]:
    """Prepares image for Google Lens Protobuf API."""
    try:
        original_width, original_height = img.size
        max_pixels = 3_000_000
        if original_width * original_height > max_pixels:
            aspect_ratio = original_width / original_height
            new_w = int(sqrt(max_pixels * aspect_ratio))
            new_h = int(new_w / aspect_ratio)
            img_to_process = (
                img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                if new_w > 0 and new_h > 0
                else img
            )
        else:
            img_to_process = img

        img_bytes = _pil_image_to_bytes(img_to_process, img_format="png")
        return (img_bytes, img_to_process.width, img_to_process.height)
    except Exception as e:
        # Use print for safety if logger isn't available reliably
        print(f"ERROR: Image preprocessing failed: {e}")
        return (None, 0, 0)


@register_OCR("google_lens")
class OCRGoogleLens(OCRBase):
    """
    OCR using the experimental Google Lens Protobuf API (using requests).
    Requires 'betterproto', 'requests', and 'lens_betterproto.py'.
    """

    dependencies = ['betterproto']

    # after moch1oka/ocr-sub-cloud: many requests at once over kept-alive sessions, no pause
    # between them (BT waited 1.5 s per request, one at a time)
    params = {
        "threads": {
            "value": 16,
            "description": "Lines sent to Google Lens at once. More is faster but more likely to be rate limited (HTTP 429).",
            "display_name": "Parallel requests",
        },
        "min_interval": {
            "value": 0.0,
            "description": "Seconds between the starts of two requests (0 = none). Raise it when Google answers HTTP 429.",
            "display_name": "Min. interval (s)",
        },
        "language": {
            "value": "auto",
            "description": "Language hint: auto = the project's source language (Translator settings), or a code such as ja, en, vi.",
            "display_name": "Language",
        },
        "newline_handling": {
            "type": "selector",
            "options": ["preserve", "remove"],
            "value": "preserve",
            "description": "Handle newline characters in the final OCR string.",
            "display_name": "Newline Handling",
        },
        "no_uppercase": {
            "type": "checkbox",
            "value": False,
            "description": "Convert text to lowercase except first letter of sentences.",
            "display_name": "No Uppercase",
        },
        "proxy": {
            "value": "",
            "description": 'Proxy (requests format: e.g., http://user:pass@host:port or {"http": ..., "https": ...})',
        },
        "description": "OCR using Google Lens Protobuf API (requests backend)",
    }

    def parallel_requests(self) -> int:
        try:
            return max(1, int(self.get_param_value("threads")))
        except (TypeError, ValueError):
            return 1

    @property
    def request_delay(self) -> float:
        try:
            return max(0.0, float(self.get_param_value("min_interval")))
        except (ValueError, TypeError):
            return 0.0

    @property
    def newline_handling(self) -> str:
        handling = self.get_param_value("newline_handling")
        return handling if handling in ["preserve", "remove"] else "preserve"

    @property
    def no_uppercase(self) -> bool:
        no_upper = self.get_param_value("no_uppercase")
        return bool(no_upper) if no_upper is not None else False

    @property
    def target_language(self) -> str:
        return cloud_lang(self.get_param_value("language")).lens_lang

    @property
    def proxy(self) -> Optional[Dict[str, str]]:
        val = self.get_param_value("proxy")
        if isinstance(val, str) and val.strip().startswith("{"):
            try:
                d = json.loads(val)
            except Exception:
                return None
            if isinstance(d, dict):
                out = {k.lower().rstrip(":/"): v for k, v in d.items() if k.lower().rstrip(":/") in ("http", "https")}
                return out or None
            return None
        if isinstance(val, str) and val.strip():
            return {"http": val.strip(), "https": val.strip()}
        return None

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self._spacing = Spacing()
        self._sessions = SessionPool(self._new_session)
        self._api_url = "https://lensfrontend-pa.googleapis.com/v1/crupload"
        self._api_key = "AIzaSyDr2UxVnv_U85AbhhY8XSHSIavUW0DC-sY"
        self._api_headers = {
            "Host": "lensfrontend-pa.googleapis.com",
            "Connection": "keep-alive",
            "Content-Type": "application/x-protobuf",
            "X-Goog-Api-Key": self._api_key,
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-Mode": "no-cors",
            "Sec-Fetch-Dest": "empty",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept-Encoding": "gzip, deflate, br",
            "Accept-Language": "en-US,en;q=0.9",
        }

    def _new_session(self) -> requests.Session:
        s = requests.Session()
        s.headers.update(self._api_headers)
        s.proxies = self.proxy or {}
        s.verify = os.environ.get("OCR_SKIP_SSL_VERIFY", "false").lower() not in ("true", "1", "yes")
        return s

    def _prepare_protobuf_request(
        self, image_bytes: bytes, width: int, height: int
    ) -> Optional[bytes]:
        """Creates and serializes the Protobuf request."""
        try:
            request = LensOverlayServerRequest()
            req_id = request.objects_request.request_context.request_id
            client_ctx = request.objects_request.request_context.client_context
            locale_ctx = client_ctx.locale_context
            img_data = request.objects_request.image_data

            req_id.uuid = random.randint(0, 2**64 - 1)
            req_id.sequence_id = 1
            req_id.image_sequence_id = 1
            req_id.analytics_id = random.randbytes(16)

            client_ctx.platform = Platform.WEB
            client_ctx.surface = Surface.CHROMIUM
            lang = cloud_lang(self.get_param_value("language"))
            locale_ctx.language = lang.lens_lang
            locale_ctx.region = lang.lens_region
            locale_ctx.time_zone = ""

            filter_obj = AppliedFilter(filter_type=LensOverlayFilterType.AUTO_FILTER)
            client_ctx.client_filters.filter.append(filter_obj)

            img_data.payload.image_bytes = image_bytes
            img_data.image_metadata.width = width
            img_data.image_metadata.height = height

            return bytes(request)
        except Exception as e:
            self.logger.error(
                f"Failed to prepare Protobuf request: {e}", exc_info=self.debug_mode
            )
            return None

    def _parse_protobuf_response(
        self, response_proto: LensOverlayServerResponse
    ) -> str:
        """Extracts text from Protobuf response, ignoring non-critical error Type=0."""
        extracted_text = ""
        has_error_type_0 = False

        try:
            if response_proto.error:
                err_type = response_proto.error.error_type
                if (
                    err_type != LensOverlayServerErrorErrorType.UNKNOWN_TYPE
                ):  # Check against enum value 0
                    error_type_name = LensOverlayServerErrorErrorType(err_type).name
                    self.logger.error(
                        f"Lens server returned critical error: Type={err_type} ({error_type_name})"
                    )
                    return ""
                else:
                    # every answer carries an empty error (Type 0): not worth a log line per crop
                    has_error_type_0 = True

            text_layout = getattr(
                getattr(response_proto, "objects_response", None), "text", None
            )
            paragraphs = getattr(
                getattr(text_layout, "text_layout", None), "paragraphs", None
            )

            if paragraphs:
                paragraph_texts = []
                for paragraph in paragraphs:
                    para_text_builder = io.StringIO()
                    for line in getattr(paragraph, "lines", []):
                        for word in getattr(line, "words", []):
                            para_text_builder.write(getattr(word, "plain_text", ""))
                            separator = getattr(word, "text_separator", None)
                            if separator is not None:
                                para_text_builder.write(separator)
                    paragraph_texts.append(para_text_builder.getvalue())
                    para_text_builder.close()
                extracted_text = "".join(paragraph_texts).strip()
                extracted_text = re.sub(r"\s+", " ", extracted_text).strip()

                if self.debug_mode and has_error_type_0:
                    self.logger.debug(
                        "Successfully extracted text despite non-critical error Type=0."
                    )

            elif not has_error_type_0:
                if self.debug_mode:
                    self.logger.debug(
                        "Text layout not found in Protobuf structure (and no error reported)."
                    )

        except Exception as e:
            self.logger.error(
                f"Failed to parse Protobuf response structure: {e}",
                exc_info=self.debug_mode,
            )
            return ""

        return extracted_text

    def _execute_ocr_request(
        self, image_bytes: bytes, width: int, height: int
    ) -> Optional[LensOverlayServerResponse]:
        """Sends the request on this thread's session; ModuleRunError when Google keeps
        refusing it (rate limit, network) or the answer cannot be read."""
        payload = self._prepare_protobuf_request(image_bytes, width, height)
        if not payload:
            raise ModuleRunError("google_lens: could not build the request")
        self._spacing.wait(self.request_delay)
        r = post_with_retry(self._sessions.get(), self._api_url, "google_lens",
                            stop=self.stop_requested, data=payload, timeout=(10.0, 30.0))
        try:
            return LensOverlayServerResponse().parse(r.content)
        except Exception as e:
            raise ModuleRunError(f"google_lens: answer could not be read ({e})") from e

    def _read(self, img: np.ndarray) -> str:
        processed_bytes, width, height = _preprocess_image_for_lens(Image.fromarray(img))
        if not processed_bytes:
            raise ModuleRunError("google_lens: could not encode the image")
        return self._parse_protobuf_response(self._execute_ocr_request(processed_bytes, width, height))

    def ocr_img(self, img: np.ndarray, **kwargs) -> str:
        """Text of one crop (RGB numpy array). Thread safe: OCRBase sends several at once."""
        if img is None or img.size == 0:
            return ""
        full_text = self._read(img)
        if spelled_marks(full_text, self.target_language):
            again = self._read(pad_crop(img))
            if not spelled_marks(again, self.target_language):
                full_text = again
        if self.newline_handling == "remove":
            full_text = re.sub(r"\s+", " ", full_text).strip()
        full_text = self._apply_punctuation_and_spacing(full_text)
        if self.no_uppercase:
            full_text = self._apply_no_uppercase(full_text)
        return full_text or ""

    def _apply_no_uppercase(self, text: str) -> str:
        """Applies lowercase except for first letter of sentences."""

        def process_sentence(sentence):
            sentence = sentence.strip()
            return sentence[0].upper() + sentence[1:].lower() if sentence else ""

        if self.target_language.lower().startswith("ja"):
            return text  # No case change for Japanese

        sentences = re.split(r"(?<=[.!?…])\s+", text)
        return " ".join(process_sentence(s) for s in sentences if s)

    @staticmethod
    def _apply_punctuation_and_spacing(text: str) -> str:
        """Drops spaces before punctuation. Lens gives the spaces between words itself; BT also
        put a space after every mark, which broke "3.6.", "(H.7)", "PGS.TS." and "1,5".

        >>> OCRGoogleLens._apply_punctuation_and_spacing('3.6. Các cử động (H.7) , 1,5 cm ; PGS.TS. Huy')
        '3.6. Các cử động (H.7), 1,5 cm; PGS.TS. Huy'
        """
        text = re.sub(r"\s+([,.!?…:;])", r"\1", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()
