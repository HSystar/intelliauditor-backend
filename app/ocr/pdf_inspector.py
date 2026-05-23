"""
app/ocr/pdf_inspector.py
PDF Inspector — determines whether a PDF is digital (text-layer) or scanned.

Used to decide whether to skip straight to Tesseract/Document AI
rather than wasting time on pdfplumber for image-heavy PDFs.

Detection heuristics:
  - digital_text_ratio  : chars / max(page_area, 1) — high → digital
  - image_coverage      : embedded image count / pages — high → scanned
  - words_per_page      : low → scanned / poor quality
  - has_embedded_images : any full-page raster images
"""
from __future__ import annotations

import io
from dataclasses import dataclass


@dataclass
class PDFInspectionResult:
    """Profile of a PDF document."""
    page_count:          int   = 0
    total_chars:         int   = 0
    total_words:         int   = 0
    total_images:        int   = 0
    words_per_page:      float = 0.0
    chars_per_page:      float = 0.0
    images_per_page:     float = 0.0

    # Classification
    is_digital:          bool  = False   # confident it has a text layer
    is_scanned:          bool  = False   # confident it is image-only
    is_mixed:            bool  = False   # has both text and images
    is_unknown:          bool  = True    # couldn't determine

    # Confidence in the classification (0-1)
    classification_confidence: float = 0.0

    # Recommended first engine
    recommended_engine:  str   = "pdfplumber"

    def to_dict(self) -> dict:
        return {
            "page_count":       self.page_count,
            "total_chars":      self.total_chars,
            "total_words":      self.total_words,
            "total_images":     self.total_images,
            "words_per_page":   round(self.words_per_page, 1),
            "chars_per_page":   round(self.chars_per_page, 1),
            "images_per_page":  round(self.images_per_page, 2),
            "is_digital":       self.is_digital,
            "is_scanned":       self.is_scanned,
            "is_mixed":         self.is_mixed,
            "recommended_engine": self.recommended_engine,
            "classification_confidence": round(self.classification_confidence, 3),
        }


def inspect_pdf(pdf_bytes: bytes) -> PDFInspectionResult:
    """
    Analyse a PDF to classify it as digital, scanned, or mixed.
    Falls back to 'unknown / recommend pdfplumber' if pdfplumber unavailable.
    """
    result = PDFInspectionResult()

    try:
        import pdfplumber
    except ImportError:
        result.recommended_engine = "tesseract"
        return result

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            result.page_count = len(pdf.pages)
            if result.page_count == 0:
                return result

            for page in pdf.pages:
                text   = page.extract_text() or ""
                words  = page.extract_words()
                images = page.images   # list of embedded image dicts

                result.total_chars  += len(text)
                result.total_words  += len(words)
                result.total_images += len(images)

        n = result.page_count
        result.chars_per_page   = result.total_chars  / n
        result.words_per_page   = result.total_words  / n
        result.images_per_page  = result.total_images / n

        # ── Classification ────────────────────────────────────────────────
        # Thresholds tuned for KE bills (typically 1-2 pages, ~500-2000 chars)

        if result.chars_per_page >= 200 and result.images_per_page < 1.0:
            # Clear digital: enough text, no full-page images
            result.is_digital  = True
            result.is_unknown  = False
            result.classification_confidence = min(
                1.0, result.chars_per_page / 1000
            )
            result.recommended_engine = "pdfplumber"

        elif result.images_per_page >= 0.8 and result.chars_per_page < 50:
            # Clear scan: lots of images, almost no text
            result.is_scanned  = True
            result.is_unknown  = False
            result.classification_confidence = min(
                1.0, result.images_per_page * 0.8
            )
            result.recommended_engine = "tesseract"

        elif result.chars_per_page >= 50 and result.images_per_page >= 0.5:
            # Mixed: has both — try pdfplumber first, it may have the text layer
            result.is_mixed    = True
            result.is_unknown  = False
            result.classification_confidence = 0.6
            result.recommended_engine = "pdfplumber"

        elif result.chars_per_page < 50:
            # Low text — likely scanned but not image-heavy (e.g. white bg scans)
            result.is_scanned  = True
            result.is_unknown  = False
            result.classification_confidence = 0.5
            result.recommended_engine = "tesseract"

        else:
            # Unknown — conservative: try pdfplumber
            result.recommended_engine = "pdfplumber"

    except Exception:
        # If inspection fails, default to pdfplumber (safe)
        pass

    return result
