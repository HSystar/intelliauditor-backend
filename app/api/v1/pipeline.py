"""
app/api/v1/pipeline.py
OCR → KE Parser → Audit Engine pipeline — IntelliAuditor v2.

Stage 1  OCR           pdfplumber (digital PDF) → Document AI → Cloud Vision → Tesseract
Stage 2  KE Parser     regex extraction of 28 fields + NEPRA field-level validation
Stage 3  Audit Engine  7 analysis modules → score, findings, recommendations, penalties

Endpoints
─────────
POST /pipeline/analyze          Inline (≤5 MB) — returns full result synchronously
POST /pipeline/analyze-async    Background Celery job — returns bill_id immediately
POST /pipeline/parse-text       Skip OCR — parse + audit raw text directly
GET  /pipeline/{bill_id}/status Redis-first status poll with progress_pct 0-100
GET  /pipeline/{bill_id}/result Retrieve completed async job result
GET  /pipeline/health           DB + Redis + OCR + Audit Engine health
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
import uuid
from typing import Annotated

from fastapi import (
    APIRouter, File, Form, HTTPException,
    Query, UploadFile, status,
)
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logging import get_logger
from app.core.redis import get_bill_status
from app.schemas.pipeline import (
    AsyncJobResponse, AuditFindingSchema, AuditResultSchema,
    AuditSummarySchema, BillSummarySchema, ChargesSchema,
    ConsumptionSchema, DebugInfoSchema, DemandSchema, DetectedPenaltySchema,
    EfficiencyInsightSchema, ExtractionQualitySchema, FormFieldSchema,
    HealthResponse, JobStatusResponse, OCRAttemptSchema, OCRDebugSchema,
    OCRDetailSchema, OCRQualityScoreSchema, ParsedBillSchema,
    ParserFieldDebugSchema, ParseTextRequest, PipelineResponse,
    RecommendationSchema, TableSchema, ValidationIssueSchema,
)

router = APIRouter(prefix="/pipeline", tags=["Pipeline — OCR + KE Parser + Audit"])
log    = get_logger(__name__)

SYNC_MAX_BYTES = 5 * 1024 * 1024   # 5 MB inline limit


# ═══════════════════════════════════════════════════════════════════════════════
#  POST /pipeline/analyze — synchronous inline
# ═══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/analyze",
    response_model=PipelineResponse,
    summary="Upload and fully analyze a KE utility bill (inline, ≤5 MB)",
    description="""
Upload a K-Electric bill (PDF or image) and receive a complete audit result in a single request.

**Pipeline stages:**
1. **OCR** — pdfplumber for digital PDFs; Tesseract for scanned images; Document AI when configured
2. **KE Parser** — 50+ regex patterns extract 28 fields including all 8 key fields
3. **Audit Engine** — 7 analysis modules: Power Factor, MDI, Fuel Adjustment, Consumption Anomaly, Tariff, Charge Verification, Billing Cycle

**Debug mode** (`include_debug=true`):
- `debug.ocr.raw_text_sample` — first 3000 chars of extracted OCR text
- `debug.ocr.engine_used` — which OCR engine succeeded (pdfplumber / tesseract / document_ai)
- `debug.ocr.pdf_type` — digital / scanned / mixed / unknown
- `debug.parser_fields` — per-field: raw regex match string, parsed value, matched (true/false)
- `debug.unmatched_fields` — list of fields where all patterns returned None
""",
    responses={
        200: {"description": "Analysis complete. Check `status`, `is_valid`, `audit.summary.audit_score`."},
        413: {"description": "File too large (>5 MB) — use POST /pipeline/analyze-async"},
        415: {"description": "Unsupported file type. Allowed: PDF, JPEG, PNG, WebP, TIFF"},
    },
)
async def analyze(
    file:               UploadFile = File(...,
        description="Utility bill file — PDF, JPEG, PNG, WebP, or TIFF"),
    include_ocr_detail: bool = Form(False,
        description="Include raw OCR metrics and Document AI form fields"),
    use_form_parser:    bool = Form(False,
        description="Use Document AI Form Parser for key-value extraction (40× more expensive per page)"),
    include_debug:      bool = Form(False,
        description="Include full debug payload: raw OCR text (3000 chars), "
                    "per-field regex match diagnostics, fallback chain reasons"),
):
    if file.content_type not in settings.ALLOWED_MIME_TYPES:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type '{file.content_type}'. "
            f"Allowed: {', '.join(settings.ALLOWED_MIME_TYPES)}",
        )

    file_bytes = await file.read()
    if len(file_bytes) > SYNC_MAX_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"File {len(file_bytes)//1024} KB exceeds inline limit "
            f"({SYNC_MAX_BYTES//1024//1024} MB). Use /analyze-async.",
        )

    bill_id = str(uuid.uuid4())
    t0      = time.monotonic()
    log.info("pipeline.analyze", bill_id=bill_id, mime=file.content_type,
             kb=len(file_bytes)//1024)

    return await _run_pipeline(
        bill_id=bill_id, file_bytes=file_bytes, mime_type=file.content_type,
        include_ocr=include_ocr_detail, use_form_parser=use_form_parser,
        include_debug=include_debug, t0=t0,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  POST /pipeline/analyze-async — background job
# ═══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/analyze-async",
    response_model=AsyncJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a bill and analyze it in the background",
    description="""
Returns a `bill_id` immediately. The full pipeline (OCR + parse + audit) runs in a Celery worker.

**Poll** `GET /pipeline/{bill_id}/status` until `status == "done"`.  
**Retrieve result** from `GET /pipeline/{bill_id}/result`.

Use this for:
- Files larger than 5 MB
- High-throughput uploads (non-blocking UI)
- Batch processing workflows

Progress stages: `queued(0%)` → `ocr_processing(25%)` → `ocr_done(50%)` → `parsing(75%)` → `done(100%)`
""",
)
async def analyze_async(
    file: UploadFile = File(..., description="Utility bill file"),
):
    if file.content_type not in settings.ALLOWED_MIME_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            f"Unsupported type: {file.content_type}")

    file_bytes = await file.read()
    if len(file_bytes) > settings.max_upload_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit")

    bill_id = str(uuid.uuid4())
    task_id = ""

    try:
        from app.workers.pipeline_worker import run_pipeline_task
        from app.storage.gcs import upload_bill_file
        gcs_path = await upload_bill_file(
            bill_id=bill_id, tenant_id="default",
            filename=file.filename or "bill",
            content=file_bytes, mime_type=file.content_type,
        )
        task    = run_pipeline_task.delay(
            bill_id=bill_id, gcs_path=str(gcs_path),
            mime_type=file.content_type,
        )
        task_id = task.id
        log.info("pipeline.async_dispatched", bill_id=bill_id, task_id=task_id)
    except Exception as exc:
        log.warning("pipeline.celery_unavailable", error=str(exc))
        asyncio.create_task(
            _run_pipeline_and_cache(bill_id, file_bytes, file.content_type)
        )

    return AsyncJobResponse(
        bill_id=bill_id, task_id=task_id, status="queued",
        poll_url=f"/api/v1/pipeline/{bill_id}/status",
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  POST /pipeline/parse-text — skip OCR, parse + audit text directly
# ═══════════════════════════════════════════════════════════════════════════════

@router.post(
    "/parse-text",
    response_model=PipelineResponse,
    summary="Parse and audit raw bill text (no OCR step)",
    description="""
Submit raw bill text directly — skip OCR and go straight to KE parsing + audit.

Use this for:
- Testing the parser and audit engine with known text
- Re-auditing a bill after updating regex patterns  
- Integrating with third-party OCR systems

Add `?include_debug=true` to get per-field regex diagnostics showing exactly which
patterns matched (or failed) for each of the 34 parser fields.
""",
)
async def parse_text(
    body:          ParseTextRequest,
    include_debug: bool = Query(False,
        description="Include full debug payload: per-field regex match results, "
                    "unmatched field list, raw text sample"),
):
    bill_id = str(uuid.uuid4())
    t0      = time.monotonic()
    log.info("pipeline.parse_text", bill_id=bill_id, chars=len(body.text))

    parse_result = _run_parser(body.text)
    audit_result = await _run_audit_async(parse_result.bill)

    return _build_response(
        bill_id=bill_id, parse_result=parse_result, audit_result=audit_result,
        ocr_confidence=1.0, ocr_engine="direct_text", ocr_pages=1, ocr_ms=0,
        include_ocr=False, include_debug=include_debug,
        ocr_text=body.text, form_fields=[], tables=[],
        total_ms=int((time.monotonic()-t0)*1000),
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  GET /pipeline/{bill_id}/status
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/{bill_id}/status",
    response_model=JobStatusResponse,
    summary="Poll background job status",
    description="""
Lightweight status check — Redis cache first, DB fallback.

`progress_pct` is suitable for a UI progress bar:

| Status | % |
|---|---|
| queued | 0 |
| ocr_processing | 25 |
| ocr_done | 50 |
| parsing | 75 |
| done | 100 |
| failed | 100 |

When `status == "done"`, `result_url` is populated — fetch the full audit result there.
""",
)
async def job_status(bill_id: str):
    cached = await get_bill_status(bill_id)
    if not cached:
        raise HTTPException(status.HTTP_404_NOT_FOUND,
            f"No job found for '{bill_id}'. Job TTL is 1 hour.")

    s        = cached.get("status", "processing")
    progress = {"queued":0,"ocr_processing":25,"ocr_done":50,
                "parsing":75,"done":100,"failed":100}.get(s, 10)
    messages = {
        "queued":         "Waiting in queue…",
        "ocr_processing": "Running OCR…",
        "ocr_done":       "OCR done, parsing bill…",
        "parsing":        "Running KE parser and audit…",
        "done": (
            f"Done — {cached.get('ocr_engine','?')} "
            f"({float(cached.get('ocr_confidence',0))*100:.0f}% confidence)  "
            f"Audit score: {cached.get('audit_score','?')}/100"
        ),
        "failed": f"Failed: {cached.get('error','unknown')}",
    }

    return JobStatusResponse(
        bill_id=bill_id, status=s,
        ocr_engine=cached.get("ocr_engine"),
        ocr_confidence=cached.get("ocr_confidence"),
        progress_pct=progress,
        message=messages.get(s, s),
        result_url=f"/api/v1/pipeline/{bill_id}/result" if s == "done" else None,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  GET /pipeline/{bill_id}/result
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/{bill_id}/result",
    response_model=PipelineResponse,
    summary="Retrieve completed async job result (includes full audit)",
)
async def job_result(bill_id: str):
    from app.core.redis import cache_get
    result = await cache_get(f"pipeline_result:{bill_id}")
    if not result:
        cached = await get_bill_status(bill_id)
        if not cached:
            raise HTTPException(status.HTTP_404_NOT_FOUND,
                                f"No result for '{bill_id}'")
        s = cached.get("status", "unknown")
        if s != "done":
            raise HTTPException(status.HTTP_400_BAD_REQUEST,
                f"Job is '{s}' — result not available yet. Poll /status.")
        raise HTTPException(status.HTTP_404_NOT_FOUND,
                            "Result expired from cache. Re-upload the file.")
    return JSONResponse(content=result)


# ═══════════════════════════════════════════════════════════════════════════════
#  GET /pipeline/health
# ═══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health: DB, Redis, OCR engine, Audit Engine",
    tags=["Health"],
)
async def health():
    from app.core.database import check_db_health
    from app.core.redis import check_redis_health

    db_ok    = await check_db_health()
    redis_ok = await check_redis_health()

    ocr = ("document_ai (configured)"
           if settings.DOCUMENT_AI_PROCESSOR_ID
           else "mock/tesseract (set DOCUMENT_AI_PROCESSOR_ID for GCP)")

    # Verify audit engine is importable
    audit_status = "ok"
    try:
        _import_audit_engine()
    except Exception as exc:
        audit_status = f"error: {exc}"

    return HealthResponse(
        version      = settings.APP_VERSION,
        database     = "ok" if db_ok   else "unavailable",
        redis        = "ok" if redis_ok else "unavailable",
        ocr_engine   = ocr,
        audit_engine = audit_status,
        mock_mode    = settings.mock_ocr,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  PIPELINE INTERNALS
# ═══════════════════════════════════════════════════════════════════════════════

async def _run_pipeline(
    bill_id:         str,
    file_bytes:      bytes,
    mime_type:       str,
    include_ocr:     bool,
    use_form_parser: bool,
    t0:              float,
    include_debug:   bool = False,
) -> PipelineResponse:
    """OCR → Parse → Audit → Response."""
    from app.ocr.ocr_service import OCRService

    # ── Stage 1: OCR ──────────────────────────────────────────────────────
    try:
        svc = OCRService(use_form_parser=use_form_parser)
        ocr = await svc.process(
            file_bytes, mime_type, bill_id=bill_id,
            db=None, save_to_gcs=False,
        )
    except Exception as exc:
        log.error("pipeline.ocr_failed", bill_id=bill_id, error=str(exc))
        return _failed(bill_id, f"OCR failed: {exc}",
                       int((time.monotonic()-t0)*1000))

    if not ocr.text.strip():
        return _failed(bill_id, "OCR returned no text — file may be blank or corrupt",
                       int((time.monotonic()-t0)*1000))

    log.info("pipeline.ocr_done", bill_id=bill_id, engine=ocr.engine,
             confidence=round(ocr.confidence, 3), chars=len(ocr.text))

    # ── Stage 2: KE Parse ─────────────────────────────────────────────────
    parse_result = _run_parser(ocr.text)

    # ── Stage 3: Audit Engine ─────────────────────────────────────────────
    audit_result = await _run_audit_async(parse_result.bill)

    total_ms = int((time.monotonic()-t0)*1000)
    log.info("pipeline.done", bill_id=bill_id,
             score=audit_result.audit_score if audit_result else "n/a",
             ms=total_ms)

    return _build_response(
        bill_id=bill_id, parse_result=parse_result, audit_result=audit_result,
        ocr_confidence=ocr.confidence, ocr_engine=ocr.engine,
        ocr_pages=ocr.pages, ocr_ms=ocr.processing_ms,
        include_ocr=include_ocr, include_debug=include_debug,
        ocr_text=ocr.text, form_fields=ocr.form_fields, tables=ocr.tables,
        total_ms=total_ms,
        ocr_result=ocr,
    )


async def _run_pipeline_and_cache(
    bill_id: str, file_bytes: bytes, mime_type: str,
) -> None:
    """Run full pipeline and cache result in Redis (for async job flow)."""
    from app.core.redis import cache_set, set_bill_status
    await set_bill_status(bill_id, "ocr_processing")
    try:
        response = await _run_pipeline(
            bill_id=bill_id, file_bytes=file_bytes, mime_type=mime_type,
            include_ocr=False, use_form_parser=False, t0=time.monotonic(),
        )
        await cache_set(f"pipeline_result:{bill_id}",
                        response.model_dump(mode="json"), ttl=3600)
        audit_score = None
        if response.audit:
            audit_score = response.audit.summary.audit_score
        await set_bill_status(bill_id, "done", {
            "ocr_engine":     response.extraction.ocr_engine,
            "ocr_confidence": response.extraction.ocr_confidence,
            "audit_score":    audit_score,
        })
    except Exception as exc:
        await set_bill_status(bill_id, "failed", {"error": str(exc)[:200]})
        raise


# ── Stage 2 helper: KE Parser ─────────────────────────────────────────────────

def _run_parser(text: str):
    """Import KEParser from app/parsers and parse the text."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "parsers"))
    from ke_parser import KEParser
    return KEParser().parse(text)


# ── Stage 3 helper: Audit Engine ─────────────────────────────────────────────

def _import_audit_engine():
    """Import AuditEngine — raises ImportError if module not found."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "parsers"))
    from audit_engine import AuditEngine
    return AuditEngine


async def _run_audit_async(bill) -> "AuditResult | None":
    """
    Run the audit engine in a thread pool so it never blocks the event loop.
    Returns None (with a warning) if the engine is unavailable.
    """
    import asyncio

    def _audit_sync(b):
        AuditEngine = _import_audit_engine()
        return AuditEngine(use_ml_anomaly=True).analyze(b)

    try:
        loop   = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, _audit_sync, bill)
        return result
    except Exception as exc:
        log.warning("pipeline.audit_failed", error=str(exc))
        return None


# ── Response builder ──────────────────────────────────────────────────────────

def _build_response(
    bill_id,
    parse_result,
    audit_result,        # AuditResult | None
    ocr_confidence,
    ocr_engine,
    ocr_pages,
    ocr_ms,
    include_ocr,
    ocr_text,
    form_fields,
    tables,
    total_ms,
    ocr_result   = None,   # OCRResult | None — carries quality_report, fallback_chain, pdf_profile
    include_debug = False,  # bool — include full debug payload
) -> PipelineResponse:
    """Map all pipeline stage outputs → single PipelineResponse."""

    b = parse_result.bill

    # ── Summary (8 key fields) ────────────────────────────────────────────
    summary = BillSummarySchema(
        consumer_no=b.consumer_no, billing_month=b.billing_month,
        tariff_category=b.tariff_category,
        units_consumed=b.consumption.units_consumed,
        power_factor=b.demand.power_factor,
        mdi_kw=b.demand.mdi_kw,
        fuel_adjustment=b.charges.fuel_adjustment,
        total_amount=b.total_amount,
    )

    # ── Extraction quality ────────────────────────────────────────────────
    _quality_detail = None
    _fallback_chain = []
    _pdf_type       = None
    if ocr_result is not None:
        qr = getattr(ocr_result, "quality_report", None)
        if qr:
            _quality_detail = OCRQualityScoreSchema(
                quality_score     = round(qr.quality_score, 4),
                is_sufficient     = qr.is_sufficient,
                text_length_score = round(qr.text_length_score, 4),
                field_coverage    = round(qr.field_coverage, 4),
                word_density      = round(qr.word_density, 4),
                confidence        = round(qr.confidence, 4),
                char_count        = qr.char_count,
                word_count        = qr.word_count,
                line_count        = qr.line_count,
                fields_found      = qr.fields_found,
                fields_checked    = qr.fields_checked,
                failure_reasons   = qr.failure_reasons,
            )
        if include_ocr:
            _fallback_chain = [
                OCRAttemptSchema(
                    engine      = a.engine,
                    succeeded   = a.succeeded,
                    skipped     = a.skipped,
                    skip_reason = a.skip_reason,
                    error       = a.error,
                    duration_ms = a.duration_ms,
                    quality     = a.quality.to_dict() if not a.skipped else {},
                )
                for a in (ocr_result.fallback_chain or [])
            ]
        prof = getattr(ocr_result, "pdf_profile", None)
        if prof:
            if prof.is_digital:   _pdf_type = "digital"
            elif prof.is_scanned: _pdf_type = "scanned"
            elif prof.is_mixed:   _pdf_type = "mixed"
            else:                 _pdf_type = "unknown"

    quality_score = getattr(ocr_result, "quality_score", 0.0) if ocr_result else 0.0

    extraction = ExtractionQualitySchema(
        fields_extracted   = b.fields_extracted,
        fields_total       = b.fields_total,
        extraction_rate    = b.extraction_rate,
        ocr_confidence     = ocr_confidence,
        ocr_engine         = ocr_engine,
        ocr_pages          = ocr_pages,
        ocr_quality_score  = round(quality_score, 4),
        ocr_quality_detail = _quality_detail if include_ocr else None,
        ocr_fallback_chain = _fallback_chain,
        pdf_type           = _pdf_type,
    )

    # ── Full parsed bill ──────────────────────────────────────────────────
    full_bill = ParsedBillSchema(
        provider_code=b.provider_code, provider_name=b.provider_name,
        consumer_no=b.consumer_no, reference_no=b.reference_no,
        consumer_name=b.consumer_name, address=b.address,
        tariff_category=b.tariff_category, connection_type=b.connection_type,
        billing_month=b.billing_month, billing_year=b.billing_year,
        issue_date=b.issue_date, due_date=b.due_date,
        due_date_parsed=b.due_date_parsed,
        consumption=ConsumptionSchema(
            units_consumed=b.consumption.units_consumed,
            peak_units=b.consumption.peak_units,
            off_peak_units=b.consumption.off_peak_units,
            previous_reading=b.consumption.previous_reading,
            current_reading=b.consumption.current_reading,
            num_days=b.consumption.num_days,
        ),
        demand=DemandSchema(
            mdi_kw=b.demand.mdi_kw, contracted_md_kw=b.demand.contracted_md_kw,
            power_factor=b.demand.power_factor, kvar_reading=b.demand.kvar_reading,
        ),
        charges=ChargesSchema(
            energy_charges=b.charges.energy_charges,
            demand_charges=b.charges.demand_charges,
            fuel_adjustment=b.charges.fuel_adjustment,
            pf_surcharge=b.charges.pf_surcharge,
            tv_fee=b.charges.tv_fee, gst_amount=b.charges.gst_amount,
            income_tax=b.charges.income_tax, meter_rent=b.charges.meter_rent,
            fixed_charges=b.charges.fixed_charges,
            late_payment_surcharge=b.charges.late_payment_surcharge,
            arrears=b.charges.arrears, subsidies=b.charges.subsidies,
        ),
        total_amount=b.total_amount, amount_after_due=b.amount_after_due,
        last_bill_amount=b.last_bill_amount, amount_paid=b.amount_paid,
    )

    # ── Parser-level validation issues ────────────────────────────────────
    issues = [
        ValidationIssueSchema(
            field=i.field, severity=i.severity.value,
            message=i.message, value=i.value,
        )
        for i in parse_result.issues
    ]

    # ── OCR detail (opt-in) ───────────────────────────────────────────────
    ocr_detail = None
    if include_ocr:
        ocr_detail = OCRDetailSchema(
            engine=ocr_engine, confidence=ocr_confidence, pages=ocr_pages,
            char_count=len(ocr_text), processing_ms=ocr_ms,
            form_fields=[
                FormFieldSchema(key=f["key"], value=f["value"],
                                confidence=f.get("confidence", 0))
                for f in form_fields
            ],
            tables=[TableSchema(rows=t["rows"])
                    for t in tables if t.get("rows")],
        )

    # ── Audit result mapping ──────────────────────────────────────────────
    audit_schema = _map_audit_result(audit_result) if audit_result else None

    # ── Debug info (opt-in) ───────────────────────────────────────────────
    debug_info = None
    if include_debug:
        debug_info = _build_debug_info(
            parse_result=parse_result,
            ocr_text=ocr_text,
            ocr_engine=ocr_engine,
            ocr_result=ocr_result,
        )

    return PipelineResponse(
        bill_id=bill_id, status="done",
        provider=b.provider_code, is_valid=parse_result.is_valid,
        summary=summary, bill=full_bill, extraction=extraction,
        warnings=parse_result.warnings, errors=parse_result.errors,
        issues=issues, audit=audit_schema, ocr_detail=ocr_detail,
        debug=debug_info,
        pipeline_ms=total_ms,
    )


def _map_audit_result(audit) -> AuditResultSchema:
    """
    Map an AuditResult dataclass (from audit_engine.py) → AuditResultSchema (Pydantic).

    This is the single place that translates between the two type systems.
    All field names are kept identical to AuditResult.to_dict() output
    so the mapping is trivially verifiable by inspection.
    """

    # ── Findings ──────────────────────────────────────────────────────────
    findings = [
        AuditFindingSchema(
            id=f.id,
            category=f.category.value,
            severity=f.severity.value,
            title=f.title,
            description=f.description,
            financial_impact_pkr=round(f.financial_impact, 2),
            evidence=f.evidence,
        )
        for f in audit.findings
    ]

    # ── Recommendations ───────────────────────────────────────────────────
    recommendations = [
        RecommendationSchema(
            id=r.id,
            priority=r.priority,
            title=r.title,
            description=r.description,
            monthly_saving_pkr=round(r.monthly_saving, 2),
            annual_saving_pkr=round(r.annual_saving, 2),
            effort=r.effort.value,
            payback_months=r.payback_months,
            capex_pkr=round(r.capex_pkr, 2),
            category=r.category.value,
        )
        for r in audit.recommendations
    ]

    # ── Detected penalties (active financial penalties, positive impact) ──
    # Penalty findings: positive financial_impact means money being lost
    _PENALTY_IDS = {
        "PF_BELOW_THRESHOLD":    "PF_SURCHARGE",
        "MDI_EXCEEDED_CONTRACT": "MDI_OVERRUN",
        "LATE_PAYMENT_SURCHARGE":"LATE_PAYMENT",
        "FAC_HIGH_RATE":         "HIGH_FAC",
        "HIGH_ARREARS":          "HIGH_ARREARS",
    }
    detected_penalties: list[DetectedPenaltySchema] = []
    for f in audit.findings:
        penalty_type = _PENALTY_IDS.get(f.id)
        if penalty_type and f.financial_impact > 0:
            avoidable = any(
                r.category.value in (
                    f.category.value, "power_factor", "maximum_demand",
                    "billing_verification"
                )
                for r in audit.recommendations
            )
            detected_penalties.append(DetectedPenaltySchema(
                penalty_type=penalty_type,
                monthly_pkr=round(f.financial_impact, 2),
                annual_pkr=round(f.financial_impact * 12, 2),
                description=f.title,
                avoidable=avoidable,
            ))

    # ── Efficiency insights (non-penalty opportunities, INFO severity) ────
    _INSIGHT_MAP = {
        "EZ_TARIFF_OPPORTUNITY":   "TARIFF_OPPORTUNITY",
        "TOU_SHIFT_OPPORTUNITY":   "TOU_SHIFT",
        "MDI_UNDER_UTILISED":      "OVER_CONTRACTED_MD",
        "PF_BONUS_EARNED":         "PF_BONUS",
        "TARIFF_RATE_ANOMALY":     "TARIFF_OPPORTUNITY",
    }
    efficiency_insights: list[EfficiencyInsightSchema] = []
    for f in audit.findings:
        insight_type = _INSIGHT_MAP.get(f.id)
        if insight_type:
            # Saving is negative financial_impact (credits) or from recommendations
            potential = abs(f.financial_impact) if f.financial_impact < 0 else 0.0
            if not potential:
                potential = next(
                    (r.monthly_saving for r in audit.recommendations
                     if r.category.value == f.category.value and r.monthly_saving > 0),
                    0.0,
                )
            efficiency_insights.append(EfficiencyInsightSchema(
                insight_type=insight_type,
                title=f.title,
                description=f.description,
                potential_saving_pkr=round(potential, 2),
            ))

    # ── Total active penalty ──────────────────────────────────────────────
    total_penalty = sum(p.monthly_pkr for p in detected_penalties)

    # ── Summary ───────────────────────────────────────────────────────────
    audit_summary = AuditSummarySchema(
        audit_score=audit.audit_score,
        risk_level=audit.risk_level,
        finding_counts=audit.finding_counts,
        estimated_monthly_saving_pkr=round(audit.estimated_monthly_saving, 2),
        estimated_annual_saving_pkr=round(audit.estimated_annual_saving, 2),
        saving_pct=round(audit.saving_pct, 1),
        total_penalty_pkr=round(total_penalty, 2),
        charges_breakdown=audit.charges_breakdown,
        score_breakdown=audit.score_breakdown,
        engine_ms=audit.engine_ms,
        analysis_version=audit.analysis_version,
    )

    return AuditResultSchema(
        summary=audit_summary,
        findings=findings,
        recommendations=recommendations,
        detected_penalties=detected_penalties,
        efficiency_insights=efficiency_insights,
    )


def _build_debug_info(
    parse_result,
    ocr_text:   str,
    ocr_engine: str,
    ocr_result,          # OCRResult | None
) -> DebugInfoSchema:
    """
    Build the full debug payload from parse_result + ocr_result.

    Reads:
      - parse_result.bill.raw_extracted   — raw regex match strings per field
      - ocr_result.fallback_chain         — which engines were tried and why each fell back
      - ocr_result.quality_report         — KE field detection count
      - ocr_result.pdf_profile            — digital / scanned / mixed
      - parse_result.issues               — validation outcome per field
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "parsers"))
    try:
        from ke_parser import _FIELD_PATTERNS
        pattern_counts: dict[str, int] = {}
        for name, _, _ in _FIELD_PATTERNS:
            pattern_counts[name] = pattern_counts.get(name, 0) + 1
    except Exception:
        pattern_counts = {}

    # ── OCR debug ─────────────────────────────────────────────────────────
    raw_text   = ocr_text or ""
    qr         = getattr(ocr_result, "quality_report", None)
    pdf_prof   = getattr(ocr_result, "pdf_profile", None)
    chain      = getattr(ocr_result, "fallback_chain", []) or []

    engines_tried: list[str] = [a.engine for a in chain if not a.skipped]
    fallback_reasons: list[str] = []
    for a in chain:
        if not a.succeeded and not a.skipped and a.quality.failure_reasons:
            fallback_reasons.extend(
                f"[{a.engine}] {r}" for r in a.quality.failure_reasons
            )

    pdf_type: str | None = None
    if pdf_prof:
        if pdf_prof.is_digital:   pdf_type = "digital"
        elif pdf_prof.is_scanned: pdf_type = "scanned"
        elif pdf_prof.is_mixed:   pdf_type = "mixed"
        else:                     pdf_type = "unknown"

    ocr_debug = OCRDebugSchema(
        engine_used      = ocr_engine,
        engines_tried    = engines_tried,
        raw_text_sample  = raw_text[:3000],
        raw_text_chars   = len(raw_text),
        raw_text_lines   = raw_text.count("\n"),
        quality_score    = round(getattr(qr, "quality_score", 0.0), 4),
        fields_detected  = getattr(qr, "fields_found", 0),
        pdf_type         = pdf_type,
        fallback_reasons = fallback_reasons,
    )

    # ── Parser field debug ────────────────────────────────────────────────
    raw_extracted = getattr(parse_result.bill, "raw_extracted", {}) or {}
    bill          = parse_result.bill

    # Typed parsed values from the assembled bill (post-cleaning)
    _parsed_values: dict[str, object] = {
        "consumer_no":     bill.consumer_no,
        "reference_no":    bill.reference_no,
        "consumer_name":   bill.consumer_name,
        "address":         bill.address,
        "tariff_category": bill.tariff_category,
        "billing_month":   bill.billing_month,
        "issue_date":      bill.issue_date,
        "due_date":        bill.due_date,
        "units_consumed":  bill.consumption.units_consumed or None,
        "peak_units":      bill.consumption.peak_units or None,
        "off_peak_units":  bill.consumption.off_peak_units or None,
        "previous_reading":bill.consumption.previous_reading or None,
        "current_reading": bill.consumption.current_reading or None,
        "num_days":        bill.consumption.num_days or None,
        "mdi":             bill.demand.mdi_kw or None,
        "contracted_md":   bill.demand.contracted_md_kw or None,
        "power_factor":    bill.demand.power_factor or None,
        "kvar_reading":    bill.demand.kvar_reading or None,
        "energy_charges":  bill.charges.energy_charges or None,
        "demand_charges":  bill.charges.demand_charges or None,
        "fuel_adjustment": bill.charges.fuel_adjustment or None,
        "pf_surcharge":    bill.charges.pf_surcharge or None,
        "tv_fee":          bill.charges.tv_fee or None,
        "gst":             bill.charges.gst_amount or None,
        "income_tax":      bill.charges.income_tax or None,
        "meter_rent":      bill.charges.meter_rent or None,
        "fixed_charges":   bill.charges.fixed_charges or None,
        "late_payment_surcharge": bill.charges.late_payment_surcharge or None,
        "arrears":         bill.charges.arrears or None,
        "subsidy":         bill.charges.subsidies or None,
        "total_amount":    bill.total_amount or None,
        "amount_after_due":bill.amount_after_due or None,
        "amount_paid":     bill.amount_paid or None,
    }

    parser_fields: list[ParserFieldDebugSchema] = []
    unmatched: list[str] = []

    for field_name, raw_val in sorted(raw_extracted.items()):
        matched = raw_val is not None
        if not matched:
            unmatched.append(field_name)
        parsed_val = _parsed_values.get(field_name)
        parser_fields.append(ParserFieldDebugSchema(
            field         = field_name,
            raw_match     = raw_val,
            parsed_value  = parsed_val,
            matched       = matched,
            pattern_count = pattern_counts.get(field_name, 0),
        ))

    # ── Validation summary ────────────────────────────────────────────────
    val_counts: dict[str, int] = {"ok": 0, "warning": 0, "error": 0}
    for issue in parse_result.issues:
        key = getattr(issue.severity, "value", str(issue.severity))
        val_counts[key] = val_counts.get(key, 0) + 1

    return DebugInfoSchema(
        ocr                 = ocr_debug,
        parser_fields       = parser_fields,
        fields_matched      = len(raw_extracted) - len(unmatched),
        fields_not_matched  = len(unmatched),
        unmatched_fields    = unmatched,
        validation_summary  = val_counts,
    )


# ── Failed response ───────────────────────────────────────────────────────────

def _failed(bill_id: str, error: str, total_ms: int) -> PipelineResponse:
    return PipelineResponse(
        bill_id=bill_id, status="failed", is_valid=False,
        summary=BillSummarySchema(),
        extraction=ExtractionQualitySchema(
            fields_extracted=0, fields_total=8, extraction_rate=0.0,
            ocr_confidence=0.0, ocr_engine="none", ocr_pages=0,
        ),
        errors=[error], pipeline_ms=total_ms, error_message=error,
    )
