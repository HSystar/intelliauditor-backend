"""
app/schemas/pipeline.py — IntelliAuditor v2 pipeline schemas.
OCR + KE Parser + Audit Engine all in one response.
"""
from __future__ import annotations
from datetime import date
from typing import Any, Literal
from pydantic import BaseModel, Field


# ── Parse-level schemas ────────────────────────────────────────────────────

class ValidationIssueSchema(BaseModel):
    field:    str = Field(description="Bill field this issue relates to")
    severity: str = Field(description="ok | warning | error")
    message:  str = Field(description="Human-readable description")
    value:    Any = Field(default=None, description="Extracted value that triggered the issue")

class OCRQualityScoreSchema(BaseModel):
    """Per-dimension OCR quality breakdown — matches OCRQualityReport.to_dict()."""
    quality_score:     float = Field(description="Composite quality 0.0-1.0. >= 0.55 is sufficient.")
    is_sufficient:     bool  = Field(description="True when quality_score >= threshold (0.55)")
    text_length_score: float = Field(default=0.0, description="Normalised char-count score")
    field_coverage:    float = Field(default=0.0, description="Fraction of KE key fields detected")
    word_density:      float = Field(default=0.0, description="Words-per-line score")
    confidence:        float = Field(default=0.0, description="Engine-reported confidence")
    char_count:        int   = Field(default=0)
    word_count:        int   = Field(default=0)
    line_count:        int   = Field(default=0)
    fields_found:      int   = Field(default=0)
    fields_checked:    int   = Field(default=8)
    failure_reasons:   list[str] = Field(default_factory=list,
        description="Why quality was insufficient (empty when is_sufficient=True)")


class OCRAttemptSchema(BaseModel):
    """One engine attempt in the fallback cascade."""
    engine:       str  = Field(description="Engine name")
    succeeded:    bool = Field(description="True when quality threshold was met")
    skipped:      bool = Field(default=False, description="Skipped based on PDF type detection")
    skip_reason:  str  = Field(default="", description="Why the engine was skipped")
    error:        str  = Field(default="", description="Error message if the engine failed")
    duration_ms:  int  = Field(default=0)
    quality:      dict = Field(default_factory=dict,
        description="Quality report for this attempt (empty when skipped)")


class ExtractionQualitySchema(BaseModel):
    fields_extracted: int   = Field(description="Key fields successfully extracted")
    fields_total:     int   = Field(description="Total key fields attempted (always 8)")
    extraction_rate:  float = Field(description="0.0-1.0 fraction of key fields extracted")
    ocr_confidence:   float = Field(description="OCR engine confidence (0.0-1.0)")
    ocr_engine:       str   = Field(description="pdfplumber|document_ai|cloud_vision|tesseract|direct_text")
    ocr_pages:        int   = Field(default=1, description="Pages processed by OCR")
    # ── New quality fields ──────────────────────────────────────────
    ocr_quality_score:  float = Field(default=0.0,
        description="Composite OCR quality 0.0-1.0 (field coverage + text length + word density + confidence)")
    ocr_quality_detail: OCRQualityScoreSchema | None = Field(default=None,
        description="Per-dimension quality breakdown. Included when include_ocr_detail=true.")
    ocr_fallback_chain: list[OCRAttemptSchema] = Field(default_factory=list,
        description="All engine attempts in cascade order. Populated when include_ocr_detail=true.")
    pdf_type:           str | None = Field(default=None,
        description="PDF classification: digital | scanned | mixed | unknown")

class ConsumptionSchema(BaseModel):
    units_consumed:   float = Field(default=0.0, description="Total kWh consumed")
    peak_units:       float = Field(default=0.0, description="Peak-hour kWh (ToU tariff)")
    off_peak_units:   float = Field(default=0.0, description="Off-peak kWh (ToU tariff)")
    previous_reading: float = Field(default=0.0, description="Previous meter reading")
    current_reading:  float = Field(default=0.0, description="Current meter reading")
    num_days:         int   = Field(default=0,   description="Days in billing cycle")

class DemandSchema(BaseModel):
    mdi_kw:           float = Field(default=0.0, description="Recorded MDI (kW)")
    contracted_md_kw: float = Field(default=0.0, description="Contracted maximum demand (kW)")
    power_factor:     float = Field(default=0.0, description="Average power factor (0.0-1.0). NEPRA minimum: 0.85")
    kvar_reading:     float = Field(default=0.0, description="Reactive power reading (kVAR)")

class ChargesSchema(BaseModel):
    energy_charges:         float = Field(default=0.0, description="Energy charges (PKR)")
    demand_charges:         float = Field(default=0.0, description="Demand charges (PKR)")
    fuel_adjustment:        float = Field(default=0.0, description="Fuel adjustment / FAC (PKR, negative=credit)")
    pf_surcharge:           float = Field(default=0.0, description="Power factor surcharge (PKR)")
    tv_fee:                 float = Field(default=0.0, description="TV license fee (PKR)")
    gst_amount:             float = Field(default=0.0, description="General Sales Tax (PKR)")
    income_tax:             float = Field(default=0.0, description="Withholding tax (PKR)")
    meter_rent:             float = Field(default=0.0, description="Meter rental (PKR)")
    fixed_charges:          float = Field(default=0.0, description="Fixed monthly charges (PKR)")
    late_payment_surcharge: float = Field(default=0.0, description="Late payment surcharge (PKR)")
    arrears:                float = Field(default=0.0, description="Outstanding arrears (PKR)")
    subsidies:              float = Field(default=0.0, description="Subsidy credits (PKR)")

class BillSummarySchema(BaseModel):
    """The 8 primary bill fields -- always returned even on partial extraction."""
    consumer_no:     str | None = Field(default=None, description="KE consumer account number (10-12 digits)")
    billing_month:   str | None = Field(default=None, description="e.g. April 2025")
    tariff_category: str | None = Field(default=None, description="e.g. B1 B3 C1 D EZ")
    units_consumed:  float      = Field(default=0.0,  description="Total kWh consumed")
    power_factor:    float      = Field(default=0.0,  description="Power factor 0.0-1.0")
    mdi_kw:          float      = Field(default=0.0,  description="Recorded MDI in kW")
    fuel_adjustment: float      = Field(default=0.0,  description="Fuel Price Adjustment in PKR")
    total_amount:    float      = Field(default=0.0,  description="Total payable in PKR")

class ParsedBillSchema(BaseModel):
    provider_code:   str      = Field(default="KE")
    provider_name:   str      = Field(default="K-Electric")
    consumer_no:     str | None = None
    reference_no:    str | None = None
    consumer_name:   str | None = None
    address:         str | None = None
    tariff_category: str | None = None
    connection_type: str | None = Field(default=None, description="RESIDENTIAL | COMMERCIAL | INDUSTRIAL")
    billing_month:   str | None = None
    billing_year:    int | None = None
    issue_date:      str | None = None
    due_date:        str | None = None
    due_date_parsed: date | None = None
    consumption: ConsumptionSchema = Field(default_factory=ConsumptionSchema)
    demand:      DemandSchema      = Field(default_factory=DemandSchema)
    charges:     ChargesSchema     = Field(default_factory=ChargesSchema)
    total_amount:     float = 0.0
    amount_after_due: float = 0.0
    last_bill_amount: float = 0.0
    amount_paid:      float = 0.0
    model_config = {"from_attributes": True}

class FormFieldSchema(BaseModel):
    key: str; value: str
    confidence: float = Field(default=0.0, description="OCR confidence for this field")

class TableSchema(BaseModel):
    rows: list[list[str]] = Field(description="2-D array of table cells")

class OCRDetailSchema(BaseModel):
    engine: str; confidence: float; pages: int; char_count: int; processing_ms: int
    form_fields: list[FormFieldSchema] = Field(default_factory=list)
    tables:      list[TableSchema]     = Field(default_factory=list)


# ── Audit schemas (new in v2) ──────────────────────────────────────────────

class AuditFindingSchema(BaseModel):
    """A single finding from the audit engine.

    Severity score impact: critical=-30  high=-18  medium=-8  low=-3  info=0
    """
    id:               str  = Field(description="Finding ID e.g. PF_BELOW_THRESHOLD, MDI_EXCEEDED_CONTRACT")
    category:         str  = Field(description="power_factor | maximum_demand | fuel_adjustment | consumption_anomaly | tariff | billing_verification | billing_cycle")
    severity:         str  = Field(description="critical | high | medium | low | info")
    title:            str  = Field(description="One-line finding summary")
    description:      str  = Field(description="Full explanation with NEPRA regulation context")
    financial_impact_pkr: float = Field(default=0.0,
        description="PKR/month. Positive=cost, negative=saving/credit.")
    evidence:         dict = Field(default_factory=dict,
        description="Raw numbers supporting the finding (power_factor, threshold, penalty_pkr, etc.)")

class RecommendationSchema(BaseModel):
    """An actionable recommendation with full financial quantification.

    Effort: low=days/free  medium=weeks/moderate-capex  high=months/major-capex
    """
    id:             str  = Field(description="Recommendation ID e.g. INSTALL_CAPACITOR_BANK")
    priority:       int  = Field(description="1=highest. Sorted by priority then monthly_saving.")
    title:          str  = Field(description="Short action title")
    description:    str  = Field(description="Detailed steps with cost estimates")
    monthly_saving_pkr: float = Field(description="PKR saved per month if implemented")
    annual_saving_pkr:  float = Field(description="PKR saved per year (monthly x 12)")
    effort:         str  = Field(description="low | medium | high")
    payback_months: int | None = Field(default=None,
        description="Months to recover capex. Null when no upfront cost.")
    capex_pkr:      float = Field(default=0.0, description="Estimated upfront capital cost (PKR)")
    category:       str  = Field(description="Analysis module that generated this recommendation")

class DetectedPenaltySchema(BaseModel):
    """Active financial penalties on the bill -- the ones costing money right now."""
    penalty_type:  str   = Field(description="PF_SURCHARGE | MDI_OVERRUN | LATE_PAYMENT | HIGH_FAC | HIGH_ARREARS")
    monthly_pkr:   float = Field(description="Monthly cost of this penalty (PKR)")
    annual_pkr:    float = Field(description="Annualised penalty (monthly x 12)")
    description:   str   = Field(description="Plain-English penalty summary")
    avoidable:     bool  = Field(default=True,
        description="True when a recommendation exists to eliminate this penalty")

class EfficiencyInsightSchema(BaseModel):
    """Strategic efficiency observations beyond immediate penalties."""
    insight_type:  str   = Field(description="TARIFF_OPPORTUNITY | TOU_SHIFT | EZ_ZONE | OVER_CONTRACTED_MD")
    title:         str   = Field(description="One-line insight title")
    description:   str   = Field(description="Strategic recommendation detail")
    potential_saving_pkr: float = Field(default=0.0,
        description="Indicative monthly saving if acted upon")

class AuditSummarySchema(BaseModel):
    """Executive dashboard view of the audit."""
    audit_score:     float = Field(description="0-100. 100=perfect bill, no issues. Deductions by severity.")
    risk_level:      str   = Field(description="low(>=85) | medium(>=65) | high(>=40) | critical(<40)")
    finding_counts:  dict  = Field(description="Count per severity: {critical,high,medium,low,info}")
    estimated_monthly_saving_pkr: float = Field(
        description="Total PKR/month recoverable if all recommendations implemented")
    estimated_annual_saving_pkr:  float = Field(
        description="Annualised saving (monthly x 12)")
    saving_pct:      float = Field(description="Saving as percentage of this month total bill")
    total_penalty_pkr: float = Field(default=0.0,
        description="Sum of all active financial penalties (PKR/month)")
    charges_breakdown: dict = Field(default_factory=dict,
        description="Each charge as {pkr:N, pct:N} for pie/bar charts")
    score_breakdown:   dict = Field(default_factory=dict,
        description="Score deductions by category for radar chart")
    engine_ms:          int = Field(default=0, description="Audit engine runtime (ms)")
    analysis_version:   str = Field(default="2.0")

class AuditResultSchema(BaseModel):
    """Complete audit attached to every successful pipeline response."""
    summary:             AuditSummarySchema
    findings:            list[AuditFindingSchema]        = Field(default_factory=list)
    recommendations:     list[RecommendationSchema]      = Field(default_factory=list)
    detected_penalties:  list[DetectedPenaltySchema]     = Field(default_factory=list)
    efficiency_insights: list[EfficiencyInsightSchema]   = Field(default_factory=list)


# ── Debug schemas (include_debug=true) ────────────────────────────────────

class ParserFieldDebugSchema(BaseModel):
    """Debug view of one parser field: what raw string was matched and whether it parsed."""
    field:        str            = Field(description="Field name (e.g. consumer_no, power_factor)")
    raw_match:    str | None     = Field(default=None,
        description="Raw string captured by regex (None = no pattern matched)")
    parsed_value: Any            = Field(default=None,
        description="Typed value after cleaning (0/0.0/None if raw_match was None)")
    matched:      bool           = Field(description="True when at least one pattern found a value")
    pattern_count: int           = Field(default=0,
        description="Number of regex patterns tried for this field")


class OCRDebugSchema(BaseModel):
    """OCR layer debug information."""
    engine_used:     str          = Field(description="Final engine whose text was accepted")
    engines_tried:   list[str]    = Field(default_factory=list,
        description="All engines attempted in cascade order (excluding skipped)")
    raw_text_sample: str          = Field(default="",
        description="First 3000 characters of extracted OCR text")
    raw_text_chars:  int          = Field(default=0,
        description="Total character count of extracted text")
    raw_text_lines:  int          = Field(default=0,
        description="Total line count of extracted text")
    quality_score:   float        = Field(default=0.0,
        description="Composite quality score 0.0-1.0 (>= 0.55 = sufficient)")
    fields_detected: int          = Field(default=0,
        description="KE key fields found during quality scoring (max 8)")
    pdf_type:        str | None   = Field(default=None,
        description="digital | scanned | mixed | unknown — from PDF inspector")
    fallback_reasons: list[str]   = Field(default_factory=list,
        description="Why each engine fell back to the next (empty when first engine succeeded)")


class DebugInfoSchema(BaseModel):
    """
    Full debug payload — only included when `include_debug=true`.

    Designed for:
    - Diagnosing OCR quality problems (wrong engine, noisy text)
    - Understanding why a field wasn't extracted (no regex match vs parse failure)
    - Tracing the exact regex match string before type conversion
    - Identifying bill layouts that need new patterns
    """
    # ── OCR layer ────────────────────────────────────────────────────────
    ocr: OCRDebugSchema = Field(description="OCR engine selection and raw text sample")

    # ── Parser layer ─────────────────────────────────────────────────────
    parser_fields:      list[ParserFieldDebugSchema] = Field(
        default_factory=list,
        description="Per-field regex match results — every field the parser attempted")
    fields_matched:     int   = Field(default=0,
        description="Fields where at least one regex pattern found a value")
    fields_not_matched: int   = Field(default=0,
        description="Fields where all patterns returned None (text absent or noisy)")
    unmatched_fields:   list[str] = Field(default_factory=list,
        description="Names of fields that failed to match (useful for adding new patterns)")

    # ── Parser validation layer ───────────────────────────────────────────
    validation_summary: dict  = Field(default_factory=dict,
        description="Count of validation issues by severity: {ok, warning, error}")


# ── Main pipeline response ─────────────────────────────────────────────────

class PipelineResponse(BaseModel):
    """
    Complete response from POST /pipeline/analyze and POST /pipeline/parse-text.

    **Always present**: bill_id, status, provider, is_valid, summary, extraction,
    warnings, errors, issues, pipeline_ms

    **When status==done**: bill (full 28-field detail), audit (score + findings + recommendations)

    **When include_ocr_detail=true**: ocr_detail (raw OCR metrics)

    **When include_debug=true**: debug (full OCR text sample + per-field regex diagnostics)
    """
    bill_id:    str     = Field(description="Unique job identifier (UUID)")
    status:     Literal["done","failed","processing"]
    provider:   str     = Field(default="KE")
    is_valid:   bool    = Field(default=False,
        description="True when parsing found no hard errors. Warnings may still be present.")
    summary:    BillSummarySchema  = Field(description="The 8 key bill fields")
    bill:       ParsedBillSchema | None = Field(default=None,
        description="Full 28-field parsed bill. Null only on catastrophic parse failure.")
    extraction: ExtractionQualitySchema
    warnings:   list[str] = Field(default_factory=list,
        description="Non-fatal issues from KE parser validation")
    errors:     list[str] = Field(default_factory=list,
        description="Fatal parse errors")
    issues:     list[ValidationIssueSchema] = Field(default_factory=list,
        description="Per-field validation detail")
    audit:      AuditResultSchema | None = Field(default=None,
        description="Audit engine result: score, findings, recommendations, penalties, insights. Null only on parse failure.")
    ocr_detail: OCRDetailSchema | None = Field(default=None,
        description="Raw OCR output. Set include_ocr_detail=true to include.")
    debug:      DebugInfoSchema | None = Field(default=None,
        description="Full debug info: raw OCR text (3000 chars), per-field regex match results, "
                    "fallback chain reasons. Set include_debug=true to include. "
                    "Never enabled in production by default.")
    pipeline_ms:   int        = Field(default=0, description="Total pipeline time (ms)")
    error_message: str | None = Field(default=None)
    model_config = {"from_attributes": True}


# ── Job / async schemas ────────────────────────────────────────────────────

class AsyncJobResponse(BaseModel):
    bill_id:  str  = Field(description="Job ID for polling and result retrieval")
    task_id:  str  = Field(default="")
    status:   str  = Field(default="queued")
    poll_url: str  = Field(description="GET this URL to check job status")
    message:  str  = Field(default="Bill queued. Poll /status until done, then fetch /result.")

class JobStatusResponse(BaseModel):
    bill_id:        str
    status:         str
    ocr_engine:     str | None   = None
    ocr_confidence: float | None = None
    progress_pct:   int          = Field(default=0, description="0-100 for UI progress bars")
    message:        str          = Field(default="")
    result_url:     str | None   = Field(default=None,
        description="Fetch result here when status==done")

class ParseTextRequest(BaseModel):
    text:     str = Field(description="Raw bill text to parse and audit (already OCR-extracted)")
    provider: str = Field(default="auto", description="auto | KE | LESCO | MEPCO")

class HealthResponse(BaseModel):
    status:        str   = "ok"
    version:       str   = "1.0.0"
    database:      str   = "unknown"
    redis:         str   = "unknown"
    ocr_engine:    str   = "unknown"
    audit_engine:  str   = "ok"
    mock_mode:     bool  = True
    uptime_s:      float = 0.0
