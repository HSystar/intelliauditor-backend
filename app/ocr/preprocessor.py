"""
app/ocr/preprocessor.py
Image preprocessing pipeline optimised for scanned Pakistani utility bills.

KE/LESCO/MEPCO bills typically have:
  - Low contrast  (thermal-printed text on grey/cream paper)
  - Slight skew   (hand-held scanning, ±10°)
  - Salt-and-pepper noise (ageing scanner CCD)
  - Mixed orientations (portrait bill + landscape table)
  - Under/over exposed  (bright spots from glossy paper)

Pipeline (applied per page, runs in a thread pool):
  1. Grayscale conversion
  2. DPI estimation + upscale to 300 DPI if needed
  3. Contrast enhancement  (CLAHE adaptive histogram equalisation)
  4. Deskew               (Hough-line angle detection + rotation correction)
  5. Denoise              (cv2 fastNlMeansDenoising)
  6. Adaptive binarisation (cv2 adaptiveThreshold — better than Otsu for bills
                           that have gradient lighting or shadows)
  7. Morphological cleanup (small hole fill, speckle removal)

All heavy work runs in a thread pool so FastAPI stays non-blocking.
Each step degrades gracefully: if it fails the image is passed through unchanged.
"""
from __future__ import annotations

import asyncio
import io
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from app.core.logging import get_logger

log = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ocr-pre")

TARGET_DPI   = 300
MIN_GOOD_DPI = 180


@dataclass
class PreprocessedPage:
    index:          int
    image_bytes:    bytes
    original_size:  tuple[int, int]
    processed_size: tuple[int, int]
    skew_angle:     float
    estimated_dpi:  int
    was_upscaled:   bool
    mime_type:      str = "image/png"
    # Enhancement metrics (for debug logging)
    steps_applied:  list[str] = field(default_factory=list)


@dataclass
class PreprocessResult:
    pages:         list[PreprocessedPage]
    source_mime:   str
    page_count:    int
    total_ms:      int


async def preprocess_file(
    file_bytes: bytes,
    mime_type:  str,
    bill_id:    str = "",
) -> PreprocessResult:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        _POOL,
        _preprocess_sync,
        file_bytes, mime_type, bill_id,
    )


def _preprocess_sync(
    file_bytes: bytes,
    mime_type:  str,
    bill_id:    str,
) -> PreprocessResult:
    import time
    start = time.monotonic()

    try:
        from PIL import Image
    except ImportError:
        log.warning("preprocessor.pillow_missing", bill_id=bill_id)
        page = PreprocessedPage(
            index=0, image_bytes=file_bytes,
            original_size=(0, 0), processed_size=(0, 0),
            skew_angle=0.0, estimated_dpi=TARGET_DPI, was_upscaled=False,
            mime_type=mime_type,
        )
        return PreprocessResult(pages=[page], source_mime=mime_type,
                                page_count=1, total_ms=0)

    images = _load_images(file_bytes, mime_type)
    processed: list[PreprocessedPage] = []

    for idx, img in enumerate(images):
        try:
            page = _process_one_page(img, idx, bill_id)
            processed.append(page)
            log.debug(
                "preprocessor.page_done",
                bill_id=bill_id, page=idx,
                skew=f"{page.skew_angle:.1f}°",
                dpi=page.estimated_dpi,
                upscaled=page.was_upscaled,
                steps=page.steps_applied,
            )
        except Exception as e:
            log.warning("preprocessor.page_failed", bill_id=bill_id, page=idx, error=str(e))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            processed.append(PreprocessedPage(
                index=idx, image_bytes=buf.getvalue(),
                original_size=img.size, processed_size=img.size,
                skew_angle=0.0, estimated_dpi=TARGET_DPI, was_upscaled=False,
                steps_applied=["fallback_raw"],
            ))

    elapsed = int((time.monotonic() - start) * 1000)
    log.info("preprocessor.done", bill_id=bill_id, pages=len(processed), ms=elapsed)
    return PreprocessResult(
        pages=processed, source_mime=mime_type,
        page_count=len(processed), total_ms=elapsed,
    )


def _load_images(file_bytes: bytes, mime_type: str) -> list[Any]:
    from PIL import Image
    if mime_type == "application/pdf":
        try:
            import pdf2image
            return pdf2image.convert_from_bytes(file_bytes, dpi=TARGET_DPI, fmt="png", thread_count=2)
        except ImportError:
            log.warning("preprocessor.pdf2image_missing")
            return [Image.new("RGB", (1, 1), color="white")]
    return [Image.open(io.BytesIO(file_bytes)).convert("RGB")]


def _process_one_page(img: Any, idx: int, bill_id: str = "") -> PreprocessedPage:
    """
    Full preprocessing pipeline for one PIL Image.
    Uses cv2 for all heavy processing when available, falls back to PIL.
    """
    import numpy as np
    from PIL import Image

    steps: list[str] = []
    original_size    = img.size

    # ── Step 1: Grayscale ──────────────────────────────────────────────────
    gray = np.array(img.convert("L"))
    steps.append("grayscale")

    # ── Step 2: DPI estimation + upscale ──────────────────────────────────
    h, w            = gray.shape
    long_side       = max(w, h)
    estimated_dpi   = int(long_side / 11.7)  # A4 = 11.69 inches
    was_upscaled    = False

    if estimated_dpi < MIN_GOOD_DPI and estimated_dpi > 30:
        scale   = TARGET_DPI / max(estimated_dpi, 60)
        new_w   = int(w * scale)
        new_h   = int(h * scale)
        try:
            import cv2
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            was_upscaled = True
            steps.append(f"upscale_{estimated_dpi}→{TARGET_DPI}dpi")
        except ImportError:
            pass

    # ── Step 3: Contrast enhancement (CLAHE) ──────────────────────────────
    try:
        import cv2
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray  = clahe.apply(gray)
        steps.append("clahe_contrast")
    except Exception:
        # PIL fallback: simple auto-contrast
        try:
            from PIL import ImageOps, ImageEnhance
            pil_img = Image.fromarray(gray, mode="L")
            pil_img = ImageOps.autocontrast(pil_img, cutoff=1)
            pil_img = ImageEnhance.Contrast(pil_img).enhance(1.4)
            gray    = np.array(pil_img)
            steps.append("pil_contrast")
        except Exception:
            pass

    # ── Step 4: Deskew ────────────────────────────────────────────────────
    skew_angle = 0.0
    try:
        skew_angle = _detect_skew_cv2(gray)
        if abs(skew_angle) > 0.4:
            import cv2
            h2, w2  = gray.shape
            cx, cy  = w2 // 2, h2 // 2
            M       = cv2.getRotationMatrix2D((cx, cy), skew_angle, 1.0)
            gray    = cv2.warpAffine(gray, M, (w2, h2),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=255)
            steps.append(f"deskew_{skew_angle:.1f}deg")
    except Exception as e:
        log.debug("preprocessor.deskew_failed", error=str(e))

    # ── Step 5: Denoise ────────────────────────────────────────────────────
    try:
        import cv2
        # h=10 is the filter strength — higher removes more noise but blurs text
        # Use lower value (7) for bills to preserve fine characters
        gray = cv2.fastNlMeansDenoising(gray, h=7, templateWindowSize=7,
                                        searchWindowSize=21)
        steps.append("denoise_nlm")
    except Exception:
        try:
            from PIL import ImageFilter
            pil_img = Image.fromarray(gray, mode="L")
            gray    = np.array(pil_img.filter(ImageFilter.MedianFilter(size=3)))
            steps.append("denoise_median")
        except Exception:
            pass

    # ── Step 6: Adaptive binarisation ────────────────────────────────────
    # cv2.adaptiveThreshold handles uneven lighting / shadows better than Otsu
    try:
        import cv2
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,   # neighbourhood size (must be odd)
            C=4,            # constant subtracted from mean
        )
        # Ensure text is black-on-white (most OCR engines prefer this)
        # If majority is dark → invert
        if binary.mean() < 127:
            binary = cv2.bitwise_not(binary)
        gray   = binary
        steps.append("adaptive_threshold")
    except Exception:
        # PIL Otsu fallback
        try:
            gray = _otsu_threshold(gray)
            steps.append("otsu_threshold")
        except Exception:
            pass

    # ── Step 7: Morphological cleanup ─────────────────────────────────────
    # Remove small speckles (salt noise) without affecting character strokes
    try:
        import cv2
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        # Opening = erosion then dilation → removes speckles
        gray   = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        steps.append("morph_open")
    except Exception:
        pass

    # ── Serialise to PNG ──────────────────────────────────────────────────
    final_pil = Image.fromarray(gray, mode="L")
    buf       = io.BytesIO()
    final_pil.save(buf, format="PNG", optimize=False, compress_level=1)

    return PreprocessedPage(
        index          = idx,
        image_bytes    = buf.getvalue(),
        original_size  = original_size,
        processed_size = final_pil.size,
        skew_angle     = round(skew_angle, 2),
        estimated_dpi  = estimated_dpi,
        was_upscaled   = was_upscaled,
        steps_applied  = steps,
    )


def _detect_skew_cv2(gray_arr: "np.ndarray") -> float:
    """
    Detect document skew using cv2 Canny + HoughLines.
    Returns angle in degrees.  Falls back to 0.0 on any error.
    """
    try:
        import cv2
        import numpy as np

        # Edge detection
        edges = cv2.Canny(gray_arr, 50, 150, apertureSize=3)

        # Probabilistic Hough — faster and more robust than standard Hough
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=max(50, edges.shape[1] // 8),  # adaptive threshold
            minLineLength=max(30, edges.shape[1] // 10),
            maxLineGap=10,
        )
        if lines is None or len(lines) == 0:
            return 0.0

        # Collect angles of all detected lines
        angles: list[float] = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 == 0:
                continue
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            # Only consider near-horizontal lines (bill text lines)
            if abs(angle) < 30:
                angles.append(angle)

        if not angles:
            return 0.0

        # Use median to ignore outlier lines
        angles_arr = np.array(angles)
        median_angle = float(np.median(angles_arr))

        # Clamp to ±20° — anything more is probably not a simple deskew issue
        return max(-20.0, min(20.0, median_angle))

    except Exception:
        return 0.0


def _otsu_threshold(gray_arr: "np.ndarray") -> "np.ndarray":
    """Otsu global threshold as PIL fallback."""
    import numpy as np

    hist = np.bincount(gray_arr.ravel(), minlength=256)
    total = gray_arr.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b, w_b = 0.0, 0
    max_var, threshold = 0.0, 128

    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        mean_b = sum_b / w_b
        mean_f = (sum_total - sum_b) / w_f
        var = w_b * w_f * (mean_b - mean_f) ** 2
        if var > max_var:
            max_var = var
            threshold = t

    binarised = (gray_arr > threshold).astype(np.uint8) * 255
    if binarised.mean() < 127:
        binarised = 255 - binarised
    return binarised
