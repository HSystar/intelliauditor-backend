"""
app/ocr/document_ai_client.py
Google Document AI client — production-grade wrapper.

Handles:
  - Single-page and multi-page documents
  - Structured page / block / paragraph / word / symbol data
  - Per-token confidence scores
  - Form field extraction (key-value pairs from utility bills)
  - Table extraction
  - Layout-aware text ordering (reading order preserved)
  - Retry logic with exponential backoff
  - Cost tracking (Document AI charges per page)
  - Mock client for unit tests (no real GCP credentials needed)

Document AI pricing (May 2025):
  - OCR processor: $0.0015 / page  (General OCR)
  - Form Parser:   $0.0600 / page  (key-value + tables)
  - We default to General OCR for cost efficiency;
    Form Parser enabled per-tenant for industrial accounts.
"""
from __future__ import annotations

import asyncio
import io
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="docai")


# ── Result data classes ────────────────────────────────────────────────────

class ProcessorType(str, Enum):
    OCR        = "OCR_PROCESSOR"           # cheapest, text only
    FORM       = "FORM_PARSER_PROCESSOR"   # key-value + tables
    LAYOUT     = "LAYOUT_PARSER_PROCESSOR" # heading/section detection


@dataclass
class BoundingBox:
    """Normalised bounding box (0.0–1.0 relative to page size)."""
    x:      float = 0.0
    y:      float = 0.0
    width:  float = 0.0
    height: float = 0.0


@dataclass
class TokenResult:
    text:       str
    confidence: float
    bbox:       BoundingBox = field(default_factory=BoundingBox)


@dataclass
class WordResult:
    text:       str
    confidence: float
    tokens:     list[TokenResult] = field(default_factory=list)
    bbox:       BoundingBox = field(default_factory=BoundingBox)


@dataclass
class LineResult:
    text:       str
    confidence: float
    words:      list[WordResult] = field(default_factory=list)
    bbox:       BoundingBox = field(default_factory=BoundingBox)


@dataclass
class BlockResult:
    text:       str
    confidence: float
    block_type: str = "TEXT"   # TEXT | TABLE | FORM_FIELD | HEADING
    lines:      list[LineResult] = field(default_factory=list)
    bbox:       BoundingBox = field(default_factory=BoundingBox)


@dataclass
class FormField:
    """Extracted key-value pair from Form Parser."""
    key:              str
    value:            str
    key_confidence:   float
    value_confidence: float
    bbox:             BoundingBox = field(default_factory=BoundingBox)


@dataclass
class TableCell:
    text:       str
    row:        int
    col:        int
    row_span:   int = 1
    col_span:   int = 1
    confidence: float = 1.0
    is_header:  bool = False


@dataclass
class TableResult:
    cells:       list[TableCell] = field(default_factory=list)
    row_count:   int = 0
    col_count:   int = 0
    confidence:  float = 1.0
    bbox:        BoundingBox = field(default_factory=BoundingBox)

    def to_rows(self) -> list[list[str]]:
        """Return cells as 2D list of text strings."""
        if not self.cells:
            return []
        rows: list[list[str]] = [
            [""] * self.col_count for _ in range(self.row_count)
        ]
        for cell in self.cells:
            if cell.row < self.row_count and cell.col < self.col_count:
                rows[cell.row][cell.col] = cell.text
        return rows


@dataclass
class PageResult:
    """Structured data for one document page."""
    page_number:    int
    width_px:       int
    height_px:      int
    text:           str           # full page text, reading-order preserved
    confidence:     float         # average across all tokens on the page
    blocks:         list[BlockResult]  = field(default_factory=list)
    form_fields:    list[FormField]    = field(default_factory=list)
    tables:         list[TableResult]  = field(default_factory=list)
    detected_lang:  str | None = None
    rotation_deg:   float = 0.0


@dataclass
class DocumentAIResult:
    """Complete OCR result for a document."""
    # Full extracted text (all pages joined)
    full_text:         str

    # Per-page structured data
    pages:             list[PageResult]

    # Aggregate quality metrics
    avg_confidence:    float
    min_page_confidence: float
    page_count:        int

    # Processing metadata
    engine:            str = "document_ai"
    processor_type:    str = ProcessorType.OCR
    processor_version: str = "pretrained"
    processing_ms:     int = 0
    cost_estimate_usd: float = 0.0

    # Raw GCP response (if stored)
    raw_json:          dict = field(default_factory=dict)

    # All form fields aggregated across pages (for Form Parser)
    all_form_fields:   list[FormField] = field(default_factory=list)

    # All tables aggregated across pages
    all_tables:        list[TableResult] = field(default_factory=list)

    @property
    def is_high_confidence(self) -> bool:
        return self.avg_confidence >= 0.85

    @property
    def needs_human_review(self) -> bool:
        return self.min_page_confidence < 0.60

    def confidence_summary(self) -> dict:
        return {
            "average":    round(self.avg_confidence, 4),
            "min_page":   round(self.min_page_confidence, 4),
            "high_conf":  self.is_high_confidence,
            "needs_review": self.needs_human_review,
        }


# ── Main client ────────────────────────────────────────────────────────────

class DocumentAIClient:
    """
    Async wrapper for Google Document AI.

    Usage:
        client = DocumentAIClient()
        result = await client.process(file_bytes, "application/pdf", bill_id="abc")
    """

    # Cost per page by processor type (USD, May 2025)
    _COST_PER_PAGE = {
        ProcessorType.OCR:    0.0015,
        ProcessorType.FORM:   0.0600,
        ProcessorType.LAYOUT: 0.0200,
    }

    def __init__(
        self,
        processor_type: ProcessorType = ProcessorType.OCR,
        mock_mode: bool = False,
    ) -> None:
        self.processor_type = processor_type
        self.mock_mode      = mock_mode or not settings.DOCUMENT_AI_PROCESSOR_ID

    async def process(
        self,
        file_bytes:  bytes,
        mime_type:   str,
        bill_id:     str = "",
        page_hint:   int = 1,    # expected page count (for cost logging)
    ) -> DocumentAIResult:
        """
        Process a document and return structured DocumentAIResult.
        Non-blocking — runs GCP call in thread pool.
        """
        start_ms = int(time.monotonic() * 1000)

        log.info(
            "docai.process_start",
            bill_id=bill_id,
            mime=mime_type,
            size_kb=len(file_bytes) // 1024,
            processor=self.processor_type,
            mock=self.mock_mode,
        )

        if self.mock_mode:
            result = self._mock_result(file_bytes, mime_type, page_hint)
        else:
            result = await asyncio.get_event_loop().run_in_executor(
                _POOL,
                self._call_document_ai_sync,
                file_bytes, mime_type,
            )

        result.processing_ms      = int(time.monotonic() * 1000) - start_ms
        result.cost_estimate_usd  = (
            self._COST_PER_PAGE.get(self.processor_type, 0.0) * result.page_count
        )

        log.info(
            "docai.process_done",
            bill_id=bill_id,
            pages=result.page_count,
            confidence=f"{result.avg_confidence:.3f}",
            ms=result.processing_ms,
            cost_usd=f"${result.cost_estimate_usd:.4f}",
        )
        return result

    # ── GCP call (blocking — runs in thread pool) ─────────────────────────

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=15),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _call_document_ai_sync(
        self,
        file_bytes: bytes,
        mime_type:  str,
    ) -> DocumentAIResult:
        """Blocking Document AI call — wrapped in retry logic."""
        from google.cloud import documentai
        from google.api_core.exceptions import GoogleAPIError

        client = documentai.DocumentProcessorServiceClient()
        name   = self._processor_name()

        raw_doc = documentai.RawDocument(content=file_bytes, mime_type=mime_type)
        request = documentai.ProcessRequest(name=name, raw_document=raw_doc)

        try:
            response = client.process_document(request=request)
        except GoogleAPIError as e:
            log.error("docai.api_error", error=str(e), processor=name)
            raise

        return self._parse_response(response.document)

    def _processor_name(self) -> str:
        return (
            f"projects/{settings.GOOGLE_CLOUD_PROJECT}"
            f"/locations/{settings.DOCUMENT_AI_LOCATION}"
            f"/processors/{settings.DOCUMENT_AI_PROCESSOR_ID}"
        )

    # ── Response parser ────────────────────────────────────────────────────

    def _parse_response(self, doc: Any) -> DocumentAIResult:
        """Convert a Document AI Document proto → DocumentAIResult."""
        full_text = doc.text or ""
        pages:     list[PageResult] = []

        for page_proto in doc.pages:
            page = self._parse_page(page_proto, full_text)
            pages.append(page)

        all_form_fields = [ff for p in pages for ff in p.form_fields]
        all_tables      = [t  for p in pages for t  in p.tables]

        # Per-page confidence
        page_confs    = [p.confidence for p in pages] or [0.85]
        avg_conf      = sum(page_confs) / len(page_confs)
        min_conf      = min(page_confs)

        return DocumentAIResult(
            full_text            = full_text,
            pages                = pages,
            avg_confidence       = round(avg_conf, 4),
            min_page_confidence  = round(min_conf, 4),
            page_count           = len(pages),
            processor_type       = self.processor_type,
            all_form_fields      = all_form_fields,
            all_tables           = all_tables,
        )

    def _parse_page(self, page: Any, full_text: str) -> PageResult:
        """Parse one Document AI page proto."""
        blocks: list[BlockResult] = []
        confidences: list[float]  = []

        for block in page.blocks:
            block_result = self._parse_block(block, full_text)
            blocks.append(block_result)
            # Collect word-level confidences from lines
            for line in block_result.lines:
                for word in line.words:
                    confidences.append(word.confidence)

        form_fields = self._parse_form_fields(page, full_text)
        tables      = self._parse_tables(page, full_text)

        page_conf = (
            sum(confidences) / len(confidences) if confidences else 0.85
        )

        # Build page text in reading order from blocks
        page_text = "\n".join(b.text for b in blocks if b.text.strip())

        # Detect orientation
        rotation = 0.0
        if hasattr(page, "transforms") and page.transforms:
            rotation = getattr(page.transforms[0], "rotation", 0.0)

        return PageResult(
            page_number   = page.page_number,
            width_px      = page.dimension.width  if page.dimension else 0,
            height_px     = page.dimension.height if page.dimension else 0,
            text          = page_text,
            confidence    = round(page_conf, 4),
            blocks        = blocks,
            form_fields   = form_fields,
            tables        = tables,
            detected_lang = self._extract_lang(page),
            rotation_deg  = rotation,
        )

    def _parse_block(self, block: Any, full_text: str) -> BlockResult:
        lines: list[LineResult] = []
        block_confs: list[float] = []

        for para in block.paragraphs:
            for line in para.lines:
                line_result = self._parse_line(line, full_text)
                lines.append(line_result)
                for w in line_result.words:
                    block_confs.append(w.confidence)

        block_conf = sum(block_confs) / len(block_confs) if block_confs else 0.85
        block_text = "\n".join(ln.text for ln in lines)

        return BlockResult(
            text       = block_text,
            confidence = round(block_conf, 4),
            lines      = lines,
            bbox       = self._layout_bbox(block),
        )

    def _parse_line(self, line: Any, full_text: str) -> LineResult:
        words: list[WordResult] = []

        for word in line.words:
            word_text = self._extract_text(word.layout, full_text)
            word_conf = getattr(word.layout, "confidence", 0.85)
            words.append(WordResult(
                text       = word_text,
                confidence = round(float(word_conf), 4),
                bbox       = self._layout_bbox(word),
            ))

        line_text = " ".join(w.text for w in words)
        line_conf = (
            sum(w.confidence for w in words) / len(words) if words else 0.85
        )
        return LineResult(
            text       = line_text,
            confidence = round(line_conf, 4),
            words      = words,
            bbox       = self._layout_bbox(line),
        )

    def _parse_form_fields(self, page: Any, full_text: str) -> list[FormField]:
        fields = []
        for ff in getattr(page, "form_fields", []):
            key_text   = self._extract_text(ff.field_name,  full_text)
            val_text   = self._extract_text(ff.field_value, full_text)
            key_conf   = getattr(ff.field_name,  "confidence", 0.85)
            val_conf   = getattr(ff.field_value, "confidence", 0.85)
            fields.append(FormField(
                key              = key_text.strip(),
                value            = val_text.strip(),
                key_confidence   = round(float(key_conf), 4),
                value_confidence = round(float(val_conf), 4),
                bbox             = self._layout_bbox(ff),
            ))
        return fields

    def _parse_tables(self, page: Any, full_text: str) -> list[TableResult]:
        tables = []
        for tbl in getattr(page, "tables", []):
            cells: list[TableCell] = []
            all_rows = list(getattr(tbl, "header_rows", [])) + list(getattr(tbl, "body_rows", []))
            is_header_row = [True] * len(list(getattr(tbl, "header_rows", [])))
            is_header_row += [False] * len(list(getattr(tbl, "body_rows", [])))

            for r_idx, row in enumerate(all_rows):
                for c_idx, cell in enumerate(row.cells):
                    cell_text = self._extract_text(cell.layout, full_text)
                    cells.append(TableCell(
                        text      = cell_text.strip(),
                        row       = r_idx,
                        col       = c_idx,
                        row_span  = getattr(cell, "row_span", 1),
                        col_span  = getattr(cell, "col_span", 1),
                        confidence = getattr(cell.layout, "confidence", 0.85),
                        is_header = is_header_row[r_idx] if r_idx < len(is_header_row) else False,
                    ))

            row_count = len(all_rows)
            col_count = max((c.col + 1 for c in cells), default=0)
            tables.append(TableResult(
                cells     = cells,
                row_count = row_count,
                col_count = col_count,
                bbox      = self._layout_bbox(tbl),
            ))
        return tables

    # ── Utility helpers ────────────────────────────────────────────────────

    def _extract_text(self, layout: Any, full_text: str) -> str:
        """Extract text segment using Document AI text anchors."""
        if not layout or not full_text:
            return ""
        segments = []
        for anchor in getattr(layout, "text_anchor", [layout.text_anchor]) \
                if hasattr(layout, "text_anchor") else []:
            for seg in getattr(anchor, "text_segments", []):
                start = int(getattr(seg, "start_index", 0))
                end   = int(getattr(seg, "end_index", len(full_text)))
                segments.append(full_text[start:end])
        return "".join(segments)

    def _layout_bbox(self, element: Any) -> BoundingBox:
        """Extract normalised bounding box from a layout element."""
        try:
            vertices = element.layout.bounding_poly.normalized_vertices
            if not vertices:
                return BoundingBox()
            xs = [v.x for v in vertices]
            ys = [v.y for v in vertices]
            x = min(xs)
            y = min(ys)
            return BoundingBox(
                x=round(x, 4), y=round(y, 4),
                width=round(max(xs) - x, 4),
                height=round(max(ys) - y, 4),
            )
        except Exception:
            return BoundingBox()

    def _extract_lang(self, page: Any) -> str | None:
        try:
            langs = page.detected_languages
            if langs:
                return langs[0].language_code
        except Exception:
            pass
        return None

    # ── Mock client (for tests / dev without GCP) ─────────────────────────

    def _mock_result(
        self,
        file_bytes: bytes,
        mime_type:  str,
        page_hint:  int,
    ) -> DocumentAIResult:
        """
        Real OCR extraction used when DOCUMENT_AI_PROCESSOR_ID is not set.

        Extraction order:
          1. pdfplumber  — instant, perfect for digital PDFs
          2. Tesseract   — handles scanned PDFs and all image types
          3. Empty text  — only when the file itself contains no readable content
                           (caller will surface this as a low-quality result and
                           the cascade will mark the attempt as failed)

        _MOCK_BILL_TEXT is NEVER returned as bill content — it exists only as a
        reference example in tests that explicitly construct a known-text bill.
        """
        real_text  = ""
        confidence = 0.0
        engine_tag = "ocr_fallback"

        # ── Stage 1: pdfplumber (digital PDFs only) ───────────────────────
        if mime_type == "application/pdf":
            try:
                import pdfplumber
                pages_text: list[str] = []
                with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                    page_hint  = max(page_hint, len(pdf.pages))
                    for page in pdf.pages:
                        t = page.extract_text()
                        if t and t.strip():
                            pages_text.append(t.strip())
                real_text  = "\n\n".join(pages_text)
                confidence = 0.99
                engine_tag = "pdfplumber"
                log.debug("docai_client.mock.pdfplumber_ok",
                          chars=len(real_text), pages=len(pages_text))
            except ImportError:
                log.warning("docai_client.mock.pdfplumber_missing")
            except Exception as e:
                log.warning("docai_client.mock.pdfplumber_failed", error=str(e))

        # ── Stage 2: Tesseract (scanned PDFs + all images) ────────────────
        if not real_text.strip():
            real_text, confidence = _tesseract_ocr_real(file_bytes, mime_type)
            engine_tag = "tesseract"

        # ── Build result structure ─────────────────────────────────────────
        # confidence stays 0.0 if both engines returned nothing (blank / corrupt file)
        page_count  = max(1, page_hint)
        page_conf   = max(confidence, 0.0)

        mock_pages: list[PageResult] = []
        for i in range(page_count):
            mock_pages.append(PageResult(
                page_number   = i + 1,
                width_px      = 2480,
                height_px     = 3508,
                text          = real_text if i == 0 else "",
                confidence    = page_conf,
                detected_lang = "en",
                form_fields   = [],
                tables        = [],
            ))

        avg_conf = page_conf

        return DocumentAIResult(
            full_text           = real_text,
            pages               = mock_pages,
            avg_confidence      = round(avg_conf, 4),
            min_page_confidence = round(avg_conf, 4),
            page_count          = page_count,
            processor_type      = self.processor_type,
            all_form_fields     = [],
            all_tables          = [],
            engine              = engine_tag,
        )


# ── Mock data ──────────────────────────────────────────────────────────────

_MOCK_BILL_TEXT = """\
K-ELECTRIC
CONSUMER BILL

Consumer No: 123456789012
Consumer Name: MOCK INDUSTRIES PVT LTD
Address: Plot 15, SITE Industrial Area, Karachi
Tariff Category: B3

Billing Month: April 2025
Issue Date: 02/05/2025
Due Date: 15/05/2025

Previous Reading: 487,230
Current Reading: 489,644
Units Consumed: 2,414
No. of Days: 30
Peak Units: 1,520
Off Peak Units: 894

MDI: 45.3 KW
Contracted Load: 50 KW
Power Factor: 0.78

Energy Charges:       Rs. 28,968
Demand Charges:       Rs. 7,245
Fuel Price Adjustment: Rs. 3,862
P.F. Surcharge:       Rs. 2,028
TV Fee:               Rs. 35
GST @ 18%:            Rs. 7,578
Income Tax:           Rs. 1,448
Meter Rent:           Rs. 50
Arrears:              Rs. 0

Total Amount Payable: Rs. 51,214
Amount After Due Date: Rs. 53,775
"""


def _tesseract_ocr_real(file_bytes: bytes, mime_type: str) -> tuple[str, float]:
    """
    Run Tesseract OCR on actual file bytes.
    Used by _mock_result as the real extraction engine when pdfplumber finds no text.
    Returns (extracted_text, avg_confidence_0_to_1).

    Handles:
      - Images  (JPEG, PNG, WebP, TIFF) — fed directly to Tesseract
      - PDFs    — rasterised via pdf2image at 300 DPI then fed to Tesseract
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        log.warning("docai_client.tesseract_missing")
        return "", 0.0

    images: list[Any] = []

    if mime_type == "application/pdf":
        try:
            import pdf2image
            images = pdf2image.convert_from_bytes(file_bytes, dpi=300)
            images = [img.convert("L") for img in images]
            log.debug("docai_client.pdf_rasterised", pages=len(images))
        except ImportError:
            log.warning("docai_client.pdf2image_missing")
            return "", 0.0
        except Exception as e:
            log.warning("docai_client.pdf_rasterise_failed", error=str(e))
            return "", 0.0
    else:
        try:
            images = [Image.open(io.BytesIO(file_bytes)).convert("L")]
        except Exception as e:
            log.warning("docai_client.image_open_failed", error=str(e))
            return "", 0.0

    if not images:
        return "", 0.0

    texts: list[str] = []
    all_confs: list[float] = []

    # PSM 6 = uniform text block — best default for utility bills
    # PSM 4 = single column — fallback tried if PSM 6 gives nothing
    configs = ["--oem 3 --psm 6 -l eng", "--oem 3 --psm 4 -l eng"]

    for img in images:
        page_text  = ""
        page_confs: list[float] = []

        for config in configs:
            try:
                data = pytesseract.image_to_data(
                    img, config=config,
                    output_type=pytesseract.Output.DICT,
                )
                words      = []
                word_confs = []
                for i, word in enumerate(data["text"]):
                    conf = data["conf"][i]
                    if isinstance(conf, (int, float)) and conf >= 0 and word.strip():
                        words.append(word)
                        word_confs.append(float(conf) / 100.0)

                candidate = " ".join(words).strip()
                if len(candidate) > len(page_text):
                    page_text  = candidate
                    page_confs = word_confs
            except Exception as e:
                log.debug("docai_client.tesseract_config_failed",
                          config=config, error=str(e))
                continue

        texts.append(page_text)
        all_confs.extend(page_confs)

    full_text = "\n\n".join(t for t in texts if t)
    avg_conf  = sum(all_confs) / len(all_confs) if all_confs else 0.0

    log.info(
        "docai_client.tesseract_done",
        chars=len(full_text),
        pages=len(images),
        confidence=round(avg_conf, 3),
    )
    return full_text, avg_conf


def _mock_form_fields() -> list[FormField]:
    return [
        FormField("Consumer No",        "123456789012", 0.97, 0.97),
        FormField("Billing Month",      "April 2025",   0.95, 0.95),
        FormField("Units Consumed",     "2,414",        0.96, 0.95),
        FormField("Power Factor",       "0.78",         0.94, 0.94),
        FormField("MDI",                "45.3 KW",      0.92, 0.92),
        FormField("Total Amount Payable","Rs. 51,214",  0.98, 0.97),
    ]


def _mock_tariff_table() -> TableResult:
    cells = [
        TableCell("Slab",         0, 0, is_header=True),
        TableCell("Units",        0, 1, is_header=True),
        TableCell("Rate (Rs/kWh)",0, 2, is_header=True),
        TableCell("Amount",       0, 3, is_header=True),
        TableCell("1–100",        1, 0), TableCell("100",  1, 1),
        TableCell("12.00",        1, 2), TableCell("1,200",1, 3),
        TableCell("101–300",      2, 0), TableCell("200",  2, 1),
        TableCell("14.50",        2, 2), TableCell("2,900",2, 3),
        TableCell("301+",         3, 0), TableCell("2,114",3, 1),
        TableCell("11.70",        3, 2), TableCell("24,734",3,3),
    ]
    return TableResult(cells=cells, row_count=4, col_count=4, confidence=0.93)
