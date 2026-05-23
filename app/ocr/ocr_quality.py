"""
app/ocr/quality.py
OCR Quality Scoring — measures how good an OCR extraction is.

Quality is assessed across four independent dimensions:
  1. text_length_score   — raw character count, normalised 0-1
  2. field_coverage      — how many KE key fields the parser can find
  3. word_density        — words-per-line ratio (scanned noise = low density)
  4. confidence          — engine-reported confidence (0-1)

These are combined into a single quality_score (0.0–1.0).

A quality_score below QUALITY_THRESHOLD triggers fallback to the next OCR engine.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ── Thresholds ────────────────────────────────────────────────────────────────
QUALITY_THRESHOLD       = 0.55   # below this → try next engine
MIN_CHARS_FOR_QUALITY   = 80     # fewer chars → quality=0 regardless of other scores
GOOD_CHARS              = 800    # this many chars → text_length_score = 1.0

# KE bill key-field patterns (lightweight subset — full parser not imported here)
_KE_FIELD_PATTERNS = {
    "consumer_no":    r"Consumer\s*No",
    "billing_month":  r"Billing\s*Month|Bill\s*Month|For\s*the\s*month",
    "tariff":         r"Tariff\s*(Category|Cat|:)",
    "units":          r"Units?\s*Consumed|Net\s*Units",
    "power_factor":   r"Power\s*Factor|P\.?\s*F\.?",
    "mdi":            r"M\.?D\.?I\.?|Max(?:imum)?\s*Demand",
    "fuel_adj":       r"Fuel\s*(Price\s*)?Adj|F\.?P\.?A",
    "total":          r"Total\s*(Amount\s*)?Payable|Net\s*(Amount\s*)?Payable|Total\s*Bill",
}


@dataclass
class OCRQualityReport:
    """Full quality assessment for one OCR attempt."""

    # Dimension scores (0.0–1.0)
    text_length_score: float = 0.0
    field_coverage:    float = 0.0   # fraction of KE key fields found
    word_density:      float = 0.0   # words / max(lines, 1)
    confidence:        float = 0.0   # engine-reported

    # Composite
    quality_score:     float = 0.0   # weighted combination

    # Counts
    char_count:        int   = 0
    line_count:        int   = 0
    word_count:        int   = 0
    fields_found:      int   = 0
    fields_checked:    int   = len(_KE_FIELD_PATTERNS)

    # Diagnosis
    is_sufficient:     bool  = False   # quality_score >= QUALITY_THRESHOLD
    failure_reasons:   list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "quality_score":     round(self.quality_score, 4),
            "is_sufficient":     self.is_sufficient,
            "text_length_score": round(self.text_length_score, 4),
            "field_coverage":    round(self.field_coverage, 4),
            "word_density":      round(self.word_density, 4),
            "confidence":        round(self.confidence, 4),
            "char_count":        self.char_count,
            "word_count":        self.word_count,
            "line_count":        self.line_count,
            "fields_found":      self.fields_found,
            "fields_checked":    self.fields_checked,
            "failure_reasons":   self.failure_reasons,
        }


def score_ocr_text(text: str, engine_confidence: float = 0.0) -> OCRQualityReport:
    """
    Score the quality of extracted OCR text.

    Parameters
    ----------
    text               : Raw OCR-extracted text
    engine_confidence  : Confidence score reported by the OCR engine (0.0–1.0)

    Returns
    -------
    OCRQualityReport with quality_score and per-dimension breakdown.
    """
    report = OCRQualityReport(confidence=engine_confidence)

    if not text or not text.strip():
        report.failure_reasons.append("Empty text returned by engine")
        return report

    stripped = text.strip()
    lines    = [ln for ln in stripped.splitlines() if ln.strip()]
    words    = stripped.split()

    report.char_count  = len(stripped)
    report.line_count  = len(lines)
    report.word_count  = len(words)

    # ── Dimension 1: text length ──────────────────────────────────────────
    if report.char_count < MIN_CHARS_FOR_QUALITY:
        report.failure_reasons.append(
            f"Too few characters ({report.char_count} < {MIN_CHARS_FOR_QUALITY})"
        )
        return report   # short-circuit: nothing useful to measure

    report.text_length_score = min(1.0, report.char_count / GOOD_CHARS)

    # ── Dimension 2: KE field coverage ───────────────────────────────────
    found = sum(
        1 for pat in _KE_FIELD_PATTERNS.values()
        if re.search(pat, stripped, re.IGNORECASE)
    )
    report.fields_found   = found
    report.field_coverage = found / len(_KE_FIELD_PATTERNS)

    if found == 0:
        report.failure_reasons.append("No KE bill key fields detected in text")

    # ── Dimension 3: word density (guards against noise-heavy garbage text) ─
    avg_words_per_line = report.word_count / max(report.line_count, 1)
    # Typical KE bill line has 3-8 words; pure noise has <1 or >20
    if avg_words_per_line < 1.5:
        report.word_density = 0.2
        report.failure_reasons.append(
            f"Low word density ({avg_words_per_line:.1f} words/line) — likely noise"
        )
    elif avg_words_per_line > 25:
        report.word_density = 0.4   # wall-of-text from bad segmentation
    else:
        # Score peaks at 4-6 words/line
        peak    = 5.0
        spread  = 4.0
        report.word_density = max(0.0, 1.0 - abs(avg_words_per_line - peak) / spread)
        report.word_density = min(1.0, report.word_density + 0.2)  # generous floor

    # ── Composite weighted score ──────────────────────────────────────────
    # Weights: field coverage is most important (can't parse without fields),
    # followed by text length, then word density and engine confidence.
    report.quality_score = (
        0.40 * report.field_coverage  +
        0.25 * report.text_length_score +
        0.20 * report.word_density     +
        0.15 * max(report.confidence, 0.5)  # floor engine conf at 0.5 (don't penalise pdfplumber = 0)
    )

    report.is_sufficient = report.quality_score >= QUALITY_THRESHOLD

    if not report.is_sufficient and not report.failure_reasons:
        report.failure_reasons.append(
            f"Quality score {report.quality_score:.2f} below threshold {QUALITY_THRESHOLD}"
        )

    return report
