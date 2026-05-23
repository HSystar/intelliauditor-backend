"""
app/ocr/ocr_service.py
Quality-aware OCR orchestration service — IntelliAuditor v3.

Cascade strategy
────────────────
Every engine attempt is scored by OCRQualityScorer.
If quality is insufficient the next engine is tried automatically.

Cascade order for PDFs:
  1. pdfplumber   — free, perfect for digital PDFs
     • Inspect PDF first: if scanned → skip straight to stage 3
     • Quality gate: >= QUALITY_THRESHOLD? → done
  2. Tesseract    — local, free, handles most scanned bills after preprocessing
     • Preprocess first (deskew, CLAHE, denoise, adaptive threshold)
     • Quality gate: >= QUALITY_THRESHOLD? → done
  3. Document AI  — GCP, paid, highest accuracy for complex layouts
     • Used when both free engines failed to meet quality threshold
     • Also used when DOCUMENT_AI_PROCESSOR_ID is set and quality demand is high

Cascade order for images:
  1. Tesseract (with preprocessing)
  2. Document AI / Cloud Vision

Every step emits structured log lines with:
  - selected engine, fallback reason, quality scores, char counts

The public interface is identical to v2: OCRResult + OCRService.process()
so all callers remain unchanged.
"""
from __future__ import annotations

import asyncio
import io
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.core.redis import set_bill_status
from app.ocr.document_ai_client import DocumentAIClient, DocumentAIResult, ProcessorType
from app.ocr.preprocessor import preprocess_file
from app.ocr.quality import OCRQualityReport, score_ocr_text, QUALITY_THRESHOLD
from app.ocr.pdf_inspector import PDFInspectionResult, inspect_pdf

log = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ocr-svc")

# Minimum chars from pdfplumber to be considered "has text layer at all"
_PLUMBER_MIN_CHARS = 80


# ── OCRAttempt: records one engine try ────────────────────────────────────────

@dataclass
class OCRAttempt:
    """Records one engine attempt in the cascade."""
    engine:        str
    text:          str         = ""
    quality:       OCRQualityReport = field(default_factory=OCRQualityReport)
    succeeded:     bool        = False
    skipped:       bool        = False
    skip_reason:   str         = ""
    error:         str         = ""
    duration_ms:   int         = 0

    def to_dict(self) -> dict:
        return {
            "engine":      self.engine,
            "succeeded":   self.succeeded,
            "skipped":     self.skipped,
            "skip_reason": self.skip_reason,
            "error":       self.error,
            "duration_ms": self.duration_ms,
            "quality":     self.quality.to_dict() if not self.skipped else {},
        }


# ── OCRResult: unified result ─────────────────────────────────────────────────

class OCRResult:
    """
    Unified result returned by OCRService.process().

    Extended fields vs v2:
      - quality_score    : composite OCR quality (0.0-1.0)
      - quality_report   : full per-dimension quality breakdown
      - fallback_chain   : list of all engines tried and their outcomes
      - pdf_profile      : PDF type classification (digital/scanned/mixed)
    """

    def __init__(
        self,
        text:             str,
        confidence:       float,
        engine:           str,
        pages:            int              = 1,
        processing_ms:    int              = 0,
        docai_result:     DocumentAIResult | None = None,
        form_fields:      list[dict] | None = None,
        tables:           list[dict] | None = None,
        quality_report:   OCRQualityReport | None = None,
        fallback_chain:   list[OCRAttempt] | None = None,
        pdf_profile:      PDFInspectionResult | None = None,
    ):
        self.text           = text
        self.confidence     = confidence
        self.engine         = engine
        self.pages          = pages
        self.processing_ms  = processing_ms
        self.docai_result   = docai_result
        self.form_fields    = form_fields or []
        self.tables         = tables or []
        self.quality_report = quality_report or score_ocr_text(text, confidence)
        self.quality_score  = self.quality_report.quality_score
        self.fallback_chain = fallback_chain or []
        self.pdf_profile    = pdf_profile

    def to_dict(self) -> dict:
        return {
            "text":            self.text,
            "confidence":      self.confidence,
            "engine":          self.engine,
            "pages":           self.pages,
            "processing_ms":   self.processing_ms,
            "form_fields":     self.form_fields,
            "tables":          self.tables,
            "char_count":      len(self.text),
            "quality_score":   round(self.quality_score, 4),
            "quality_report":  self.quality_report.to_dict(),
            "fallback_chain":  [a.to_dict() for a in self.fallback_chain],
        }


# ── OCRService ────────────────────────────────────────────────────────────────

class OCRService:
    """
    Quality-aware OCR pipeline.

    Parameters
    ----------
    use_form_parser : bool
        Use Document AI Form Parser (key-value + tables).
    mock : bool
        Force mock Document AI mode (no real GCP calls).
    quality_threshold : float
        Override the default quality gate (default QUALITY_THRESHOLD = 0.55).
    """

    def __init__(
        self,
        use_form_parser:   bool  = False,
        mock:              bool  = False,
        quality_threshold: float = QUALITY_THRESHOLD,
    ) -> None:
        processor_type = ProcessorType.FORM if use_form_parser else ProcessorType.OCR
        self._docai     = DocumentAIClient(processor_type=processor_type, mock_mode=mock)
        self._threshold = quality_threshold

    async def process(
        self,
        file_bytes:  bytes,
        mime_type:   str,
        bill_id:     str              = "",
        db:          AsyncSession | None = None,
        save_to_gcs: bool             = True,
    ) -> OCRResult:
        """
        Run full quality-aware OCR cascade for one file.
        Returns the best OCRResult achieved across all attempted engines.
        """
        start          = time.monotonic()
        fallback_chain: list[OCRAttempt] = []
        pdf_profile:    PDFInspectionResult | None = None

        log.info(
            "ocr_service.start",
            bill_id  = bill_id,
            mime     = mime_type,
            size_kb  = len(file_bytes) // 1024,
            threshold = self._threshold,
        )

        # ── PDF path ──────────────────────────────────────────────────────
        if mime_type == "application/pdf":
            result, fallback_chain, pdf_profile = await self._pdf_cascade(
                file_bytes, bill_id, fallback_chain,
            )

        # ── Image path ────────────────────────────────────────────────────
        else:
            result, fallback_chain = await self._image_cascade(
                file_bytes, mime_type, bill_id, fallback_chain,
            )

        result.processing_ms  = int((time.monotonic() - start) * 1000)
        result.fallback_chain = fallback_chain
        result.pdf_profile    = pdf_profile

        log.info(
            "ocr_service.done",
            bill_id      = bill_id,
            engine       = result.engine,
            quality      = round(result.quality_score, 3),
            confidence   = round(result.confidence, 3),
            chars        = len(result.text),
            engines_tried = [a.engine for a in fallback_chain if not a.skipped],
            ms           = result.processing_ms,
        )

        await self._post_process(result, bill_id, db, save_to_gcs)
        return result

    # ── PDF cascade ───────────────────────────────────────────────────────

    async def _pdf_cascade(
        self,
        file_bytes:     bytes,
        bill_id:        str,
        chain:          list[OCRAttempt],
    ) -> tuple[OCRResult, list[OCRAttempt], PDFInspectionResult | None]:
        """
        Three-stage PDF cascade: pdfplumber → Tesseract → Document AI.
        Inspects the PDF first to decide whether to skip pdfplumber.
        """

        # ── Inspect PDF type (sync, fast) ─────────────────────────────────
        pdf_profile: PDFInspectionResult | None = None
        try:
            pdf_profile = await asyncio.get_event_loop().run_in_executor(
                _POOL, inspect_pdf, file_bytes
            )
            log.info(
                "ocr_service.pdf_inspected",
                bill_id          = bill_id,
                is_digital       = pdf_profile.is_digital,
                is_scanned       = pdf_profile.is_scanned,
                chars_per_page   = round(pdf_profile.chars_per_page, 1),
                images_per_page  = round(pdf_profile.images_per_page, 2),
                recommended      = pdf_profile.recommended_engine,
            )
        except Exception as e:
            log.warning("ocr_service.pdf_inspect_failed", bill_id=bill_id, error=str(e))

        # ── Stage 1: pdfplumber ────────────────────────────────────────────
        plumber_attempt = OCRAttempt(engine="pdfplumber")

        # Skip pdfplumber if PDF is confidently identified as scanned
        if pdf_profile and pdf_profile.is_scanned and not pdf_profile.is_mixed:
            plumber_attempt.skipped    = True
            plumber_attempt.skip_reason = (
                f"PDF classified as scanned "
                f"(chars/page={pdf_profile.chars_per_page:.0f}, "
                f"images/page={pdf_profile.images_per_page:.1f})"
            )
            log.info("ocr_service.pdfplumber_skipped", bill_id=bill_id,
                     reason=plumber_attempt.skip_reason)
            chain.append(plumber_attempt)
        else:
            t0 = time.monotonic()
            try:
                text, n_pages = await asyncio.get_event_loop().run_in_executor(
                    _POOL, _pdfplumber_extract, file_bytes
                )
                plumber_attempt.duration_ms = int((time.monotonic() - t0) * 1000)
                plumber_attempt.text = text

                quality = score_ocr_text(text, engine_confidence=0.99)
                plumber_attempt.quality   = quality
                plumber_attempt.succeeded = quality.is_sufficient

                log.info(
                    "ocr_service.pdfplumber_result",
                    bill_id  = bill_id,
                    chars    = quality.char_count,
                    quality  = round(quality.quality_score, 3),
                    fields   = quality.fields_found,
                    ok       = quality.is_sufficient,
                )

                if quality.is_sufficient:
                    chain.append(plumber_attempt)
                    return (
                        OCRResult(text=text, confidence=0.99, engine="pdfplumber",
                                  pages=n_pages, quality_report=quality),
                        chain,
                        pdf_profile,
                    )

                # Not sufficient — log reason and fall through
                log.info(
                    "ocr_service.pdfplumber_fallback",
                    bill_id  = bill_id,
                    reasons  = quality.failure_reasons,
                    quality  = round(quality.quality_score, 3),
                )

            except ImportError:
                plumber_attempt.error   = "pdfplumber not installed"
                plumber_attempt.skipped = True
            except Exception as e:
                plumber_attempt.error = str(e)
                log.warning("ocr_service.pdfplumber_failed", bill_id=bill_id, error=str(e))

            chain.append(plumber_attempt)

        # ── Stage 2: Tesseract (with preprocessing) ───────────────────────
        best_result, chain = await self._tesseract_stage(
            file_bytes, "application/pdf", bill_id, chain
        )
        if best_result:
            return best_result, chain, pdf_profile

        # ── Stage 3: Document AI ──────────────────────────────────────────
        docai_result, chain = await self._docai_stage(
            file_bytes, "application/pdf", bill_id, chain
        )
        if docai_result:
            return docai_result, chain, pdf_profile

        # All failed — return best attempt from chain (most chars)
        return self._best_from_chain(chain, bill_id), chain, pdf_profile

    # ── Image cascade ─────────────────────────────────────────────────────

    async def _image_cascade(
        self,
        file_bytes: bytes,
        mime_type:  str,
        bill_id:    str,
        chain:      list[OCRAttempt],
    ) -> tuple[OCRResult, list[OCRAttempt]]:
        """Image path: Tesseract first (with preprocessing), then Document AI."""

        result, chain = await self._tesseract_stage(file_bytes, mime_type, bill_id, chain)
        if result:
            return result, chain

        result, chain = await self._docai_stage(file_bytes, mime_type, bill_id, chain)
        if result:
            return result, chain

        return self._best_from_chain(chain, bill_id), chain

    # ── Tesseract stage ────────────────────────────────────────────────────

    async def _tesseract_stage(
        self,
        file_bytes: bytes,
        mime_type:  str,
        bill_id:    str,
        chain:      list[OCRAttempt],
    ) -> tuple[OCRResult | None, list[OCRAttempt]]:
        """
        Run preprocessing + Tesseract with per-page quality scoring.
        Returns (OCRResult, chain) if quality sufficient, else (None, chain).
        """
        attempt = OCRAttempt(engine="tesseract")
        t0      = time.monotonic()

        try:
            # Preprocess
            try:
                pre = await preprocess_file(file_bytes, mime_type, bill_id)
                log.debug("ocr_service.preprocessed", bill_id=bill_id,
                          pages=pre.page_count, ms=pre.total_ms)
            except Exception as e:
                log.warning("ocr_service.preprocess_failed", bill_id=bill_id, error=str(e))
                pre = None

            # Extract text with Tesseract + quality scoring
            text, conf, n_pages = await asyncio.get_event_loop().run_in_executor(
                _POOL, _tesseract_extract,
                file_bytes, mime_type, pre,
            )

            attempt.duration_ms = int((time.monotonic() - t0) * 1000)
            attempt.text        = text

            quality           = score_ocr_text(text, engine_confidence=conf)
            attempt.quality   = quality
            attempt.succeeded = quality.is_sufficient

            log.info(
                "ocr_service.tesseract_result",
                bill_id   = bill_id,
                chars     = quality.char_count,
                quality   = round(quality.quality_score, 3),
                confidence = round(conf, 3),
                fields    = quality.fields_found,
                ok        = quality.is_sufficient,
            )

            chain.append(attempt)

            if quality.is_sufficient:
                return (
                    OCRResult(text=text, confidence=conf, engine="tesseract",
                              pages=n_pages, quality_report=quality),
                    chain,
                )

            # Not sufficient
            log.info(
                "ocr_service.tesseract_fallback",
                bill_id  = bill_id,
                reasons  = quality.failure_reasons,
                quality  = round(quality.quality_score, 3),
            )
            return None, chain

        except ImportError:
            attempt.skipped    = True
            attempt.skip_reason = "pytesseract not installed"
            chain.append(attempt)
            log.warning("ocr_service.tesseract_missing", bill_id=bill_id)
            return None, chain
        except Exception as e:
            attempt.error = str(e)
            chain.append(attempt)
            log.warning("ocr_service.tesseract_failed", bill_id=bill_id, error=str(e))
            return None, chain

    # ── Document AI stage ─────────────────────────────────────────────────

    async def _docai_stage(
        self,
        file_bytes: bytes,
        mime_type:  str,
        bill_id:    str,
        chain:      list[OCRAttempt],
    ) -> tuple[OCRResult | None, list[OCRAttempt]]:
        attempt = OCRAttempt(engine="document_ai")
        t0      = time.monotonic()

        try:
            docai = await self._docai.process(
                file_bytes, mime_type,
                bill_id=bill_id,
            )
            attempt.duration_ms = int((time.monotonic() - t0) * 1000)
            text  = docai.full_text
            attempt.text = text

            quality           = score_ocr_text(text, engine_confidence=docai.avg_confidence)
            attempt.quality   = quality
            attempt.succeeded = bool(text.strip())   # Document AI: trust the engine

            chain.append(attempt)

            if text.strip():
                result = self._from_docai(docai)
                result.quality_report = quality
                result.quality_score  = quality.quality_score

                log.info(
                    "ocr_service.docai_result",
                    bill_id    = bill_id,
                    chars      = quality.char_count,
                    quality    = round(quality.quality_score, 3),
                    confidence = round(docai.avg_confidence, 3),
                    fields     = quality.fields_found,
                )
                return result, chain

            return None, chain

        except Exception as e:
            attempt.error = str(e)
            chain.append(attempt)
            log.warning("ocr_service.docai_failed", bill_id=bill_id, error=str(e))
            return None, chain

    # ── Helpers ───────────────────────────────────────────────────────────

    def _from_docai(self, docai: DocumentAIResult) -> OCRResult:
        form_fields = [
            {"key": ff.key, "value": ff.value,
             "confidence": round((ff.key_confidence + ff.value_confidence) / 2, 4)}
            for ff in docai.all_form_fields
        ]
        tables = [
            {"rows": t.to_rows(), "confidence": t.confidence}
            for t in docai.all_tables
        ]
        return OCRResult(
            text=docai.full_text, confidence=docai.avg_confidence,
            engine=docai.engine or "document_ai",
            pages=docai.page_count,
            docai_result=docai, form_fields=form_fields, tables=tables,
        )

    def _best_from_chain(self, chain: list[OCRAttempt], bill_id: str) -> OCRResult:
        """Last resort: return the attempt with the most characters."""
        best = max(
            (a for a in chain if not a.skipped and not a.error),
            key=lambda a: len(a.text),
            default=None,
        )
        if best and best.text.strip():
            log.warning(
                "ocr_service.using_best_effort",
                bill_id = bill_id,
                engine  = best.engine,
                chars   = len(best.text),
                quality = round(best.quality.quality_score, 3),
            )
            return OCRResult(
                text=best.text,
                confidence=best.quality.confidence,
                engine=best.engine,
                quality_report=best.quality,
            )

        log.error("ocr_service.all_engines_failed", bill_id=bill_id)
        # Return empty result rather than raising — caller checks .text
        empty_q = score_ocr_text("", 0.0)
        return OCRResult(text="", confidence=0.0, engine="none", quality_report=empty_q)

    # ── Post-processing ───────────────────────────────────────────────────

    async def _post_process(
        self,
        result:      OCRResult,
        bill_id:     str,
        db:          AsyncSession | None,
        save_to_gcs: bool,
    ) -> None:
        tasks = []
        if db and bill_id:
            tasks.append(self._save_to_db(result, bill_id, db))
        if save_to_gcs and bill_id:
            tasks.append(self._save_text_to_gcs(result.text, bill_id))
        if bill_id:
            tasks.append(set_bill_status(bill_id, "ocr_done", {
                "ocr_engine":     result.engine,
                "ocr_confidence": result.confidence,
                "ocr_pages":      result.pages,
                "ocr_chars":      len(result.text),
                "ocr_quality":    round(result.quality_score, 3),
                "ocr_fields_found": result.quality_report.fields_found,
                "fallback_chain": [a.engine for a in result.fallback_chain
                                   if not a.skipped],
            }))
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for r in results:
                if isinstance(r, Exception):
                    log.warning("ocr_service.post_process_error", error=str(r))

    async def _save_to_db(self, result: OCRResult, bill_id: str, db: AsyncSession) -> None:
        try:
            from app.models.ocr import OCRJob
            from sqlalchemy import select
            import uuid

            existing = await db.execute(select(OCRJob).where(OCRJob.bill_id == uuid.UUID(bill_id)))
            job = existing.scalar_one_or_none()

            now = datetime.now(timezone.utc)
            if job:
                job.status           = "done"
                job.engine           = result.engine
                job.confidence       = result.confidence
                job.pages            = result.pages
                job.char_count       = len(result.text)
                job.extracted_text   = result.text
                job.form_fields_json = result.form_fields
                job.tables_json      = result.tables
                job.processing_ms    = result.processing_ms
                job.updated_at       = now
            else:
                job = OCRJob(
                    bill_id=uuid.UUID(bill_id), status="done",
                    engine=result.engine, confidence=result.confidence,
                    pages=result.pages, char_count=len(result.text),
                    extracted_text=result.text,
                    form_fields_json=result.form_fields,
                    tables_json=result.tables,
                    processing_ms=result.processing_ms,
                )
                db.add(job)
            await db.commit()
        except Exception as e:
            log.error("ocr_service.db_save_failed", bill_id=bill_id, error=str(e))
            raise

    async def _save_text_to_gcs(self, text: str, bill_id: str) -> None:
        try:
            from app.storage.gcs import upload_text
            await upload_text(f"ocr/{bill_id}/extracted_text.txt", text)
        except Exception as e:
            log.warning("ocr_service.gcs_save_failed", bill_id=bill_id, error=str(e))


# ── Blocking helper functions (run in thread pool) ────────────────────────────

def _pdfplumber_extract(pdf_bytes: bytes) -> tuple[str, int]:
    """Extract text from digital PDF — returns (text, page_count)."""
    import pdfplumber
    pages_text = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                pages_text.append(t)
    return "\n\n".join(pages_text), page_count


def _tesseract_extract(
    file_bytes: bytes,
    mime_type:  str,
    pre,                   # PreprocessResult | None
) -> tuple[str, float, int]:
    """
    Run Tesseract on preprocessed images, computing per-word confidence.
    Returns (text, avg_confidence, page_count).
    """
    import pytesseract
    from PIL import Image

    images: list[Any] = []

    if pre and pre.pages:
        # Use preprocessed PNG pages
        for pp in pre.pages:
            img = Image.open(io.BytesIO(pp.image_bytes)).convert("L")
            images.append(img)
    elif mime_type == "application/pdf":
        try:
            import pdf2image
            images = pdf2image.convert_from_bytes(file_bytes, dpi=300)
            images = [img.convert("L") for img in images]
        except ImportError:
            raise ImportError("pdf2image required for PDF→Tesseract path")
    else:
        images = [Image.open(io.BytesIO(file_bytes)).convert("L")]

    if not images:
        return "", 0.0, 0

    texts: list[str] = []
    all_confs: list[float] = []
    config = "--oem 3 --psm 6 -l eng"   # PSM 6 = assume uniform text block

    for img in images:
        # Use image_to_data to get per-word confidence
        data = pytesseract.image_to_data(img, config=config,
                                          output_type=pytesseract.Output.DICT)
        page_text  = []
        page_confs = []
        for i, word in enumerate(data["text"]):
            conf = data["conf"][i]
            if isinstance(conf, (int, float)) and conf >= 0 and word.strip():
                page_text.append(word)
                page_confs.append(float(conf) / 100.0)  # normalise 0-100 → 0-1

        texts.append(" ".join(page_text))
        if page_confs:
            all_confs.extend(page_confs)

    avg_conf = sum(all_confs) / len(all_confs) if all_confs else 0.70
    return "\n\n".join(texts), avg_conf, len(images)


from typing import Any  # noqa: E402 — needed by _tesseract_extract type hint
