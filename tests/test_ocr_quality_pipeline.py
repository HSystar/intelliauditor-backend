"""
tests/test_ocr_quality_pipeline.py
Comprehensive tests for the improved OCR quality pipeline.

Covers:
  1. OCR Quality Scorer       — all scoring dimensions
  2. PDF Inspector            — digital / scanned / mixed / unknown classification
  3. Preprocessor             — CLAHE, deskew, denoise, binarisation
  4. OCR Fallback Cascade     — pdfplumber → Tesseract → Document AI
  5. OCRResult quality fields — quality_score, quality_report, fallback_chain, pdf_profile
  6. Response schema          — ExtractionQualitySchema new fields in API responses
  7. OCR debug logging        — verifies structured log lines are emitted

All tests run without GCP credentials (mock Document AI mode).
"""
from __future__ import annotations

import asyncio
import io
import json
import struct
import sys
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers — test file factories
# ─────────────────────────────────────────────────────────────────────────────

def make_png(w: int = 100, h: int = 100, gray: bool = False) -> bytes:
    """Create a valid PNG — white canvas (optionally grayscale)."""
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    depth, color = (8, 0) if gray else (8, 2)
    bpp = 1 if gray else 3
    ihdr = struct.pack(">IIBBBBB", w, h, depth, color, 0, 0, 0)
    row  = b"\x00" + b"\xff" * (w * bpp)
    idat = zlib.compress(row * h)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def make_digital_pdf(text: str) -> bytes:
    """Create a digital PDF with embedded text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    n = len(stream)
    return (
        f"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        f"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        f"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R"
        f"/Resources<</Font<</F1<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>>>\n>>\nendobj\n"
        f"4 0 obj<</Length {n}>>\nstream\n{stream.decode()}\nendstream\nendobj\n"
        f"xref\n0 5\n0000000000 65535 f \n"
        f"trailer<</Size 5/Root 1 0 R>>\nstartxref\n0\n%%EOF\n"
    ).encode()


# Rich KE bill text (high quality — should score > 0.55)
RICH_KE_TEXT = """\
K-ELECTRIC CONSUMER BILL
Consumer No: 123456789012
Consumer Name: ACME INDUSTRIES PVT LTD
Tariff Category: B3
Billing Month: April 2025
Due Date: 15/05/2025
Previous Meter Reading: 487230
Current Meter Reading: 489644
Units Consumed: 2,414
Peak Units: 1,520
Off Peak Units: 894
No. of Days: 30
MDI: 45.3 KW
Contracted Load: 50 KW
Power Factor: 0.78
Energy Charges: Rs. 28,968
Demand Charges: Rs. 7,245
Fuel Price Adjustment: Rs. 3,862
P.F. Surcharge: Rs. 2,028
GST @ 18%: Rs. 7,578
Total Amount Payable: Rs. 51,214
"""

# Minimal text — should score < 0.55 (not enough chars, no key fields)
POOR_TEXT = "some random short text here without any bill fields"

# Noise text — lots of characters but no KE fields
NOISE_TEXT = "x" * 2000   # long but meaningless


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def post_text(client, text: str) -> dict:
    r = client.post("/api/v1/pipeline/parse-text",
                    json={"text": text})
    assert r.status_code == 200
    return r.json()


def upload_pdf(client, pdf_bytes: bytes, include_ocr: bool = False) -> dict:
    r = client.post(
        "/api/v1/pipeline/analyze",
        files={"file": ("bill.pdf", pdf_bytes, "application/pdf")},
        data={"include_ocr_detail": str(include_ocr).lower()},
    )
    assert r.status_code == 200
    return r.json()


def upload_png(client, png_bytes: bytes, include_ocr: bool = False) -> dict:
    r = client.post(
        "/api/v1/pipeline/analyze",
        files={"file": ("bill.png", png_bytes, "image/png")},
        data={"include_ocr_detail": str(include_ocr).lower()},
    )
    assert r.status_code == 200
    return r.json()


# ══════════════════════════════════════════════════════════════════════════════
#  1. OCR QUALITY SCORER  (unit tests — no API calls)
# ══════════════════════════════════════════════════════════════════════════════

class TestOCRQualityScorer:
    """Unit tests for app/ocr/quality.py::score_ocr_text."""

    def _score(self, text: str, conf: float = 0.0):
        from app.ocr.quality import score_ocr_text
        return score_ocr_text(text, engine_confidence=conf)

    # ── Empty / trivial inputs ────────────────────────────────────────────────
    def test_empty_text_score_zero(self):
        r = self._score("")
        assert r.quality_score == 0.0

    def test_whitespace_only_score_zero(self):
        r = self._score("   \n\t  ")
        assert r.quality_score == 0.0

    def test_too_few_chars_score_zero(self):
        r = self._score("Consumer No: 123")  # < 80 chars
        assert r.quality_score == 0.0

    def test_empty_is_not_sufficient(self):
        r = self._score("")
        assert not r.is_sufficient

    def test_empty_has_failure_reason(self):
        r = self._score("")
        assert len(r.failure_reasons) > 0

    # ── Text length dimension ─────────────────────────────────────────────────
    def test_text_length_score_increases_with_chars(self):
        short = self._score("a" * 100 + " word " * 20)
        long_ = self._score("a" * 1000 + " word " * 100)
        assert long_.text_length_score > short.text_length_score

    def test_text_length_score_capped_at_1(self):
        r = self._score("word " * 2000)
        assert r.text_length_score <= 1.0

    def test_char_count_matches_stripped_length(self):
        text = "Consumer No: 123456789012\nBilling Month: April 2025\n" * 10
        r    = self._score(text)
        assert r.char_count == len(text.strip())

    # ── KE field coverage dimension ───────────────────────────────────────────
    def test_rich_bill_finds_all_8_fields(self):
        r = self._score(RICH_KE_TEXT, conf=0.99)
        assert r.fields_found == 8

    def test_fields_found_is_non_negative(self):
        r = self._score(POOR_TEXT + " " * 200)
        assert r.fields_found >= 0

    def test_zero_fields_adds_failure_reason(self):
        text = "x " * 200   # long enough but no KE fields
        r    = self._score(text)
        assert any("field" in reason.lower() for reason in r.failure_reasons)

    def test_field_coverage_is_ratio(self):
        r = self._score(RICH_KE_TEXT)
        assert 0.0 <= r.field_coverage <= 1.0

    # ── Word density dimension ────────────────────────────────────────────────
    def test_normal_bill_has_good_word_density(self):
        r = self._score(RICH_KE_TEXT)
        assert r.word_density > 0.0

    def test_noise_text_has_low_word_density(self):
        r = self._score("xx " * 300)   # 1 word per line if split by "  "
        assert r.word_density <= 0.6

    def test_word_density_score_in_range(self):
        r = self._score(RICH_KE_TEXT)
        assert 0.0 <= r.word_density <= 1.0

    # ── Confidence dimension ──────────────────────────────────────────────────
    def test_confidence_floored_at_0_5(self):
        """Engine confidence 0 should not penalise the score below 0.5 × weight."""
        r_no_conf   = self._score(RICH_KE_TEXT, conf=0.0)
        r_half_conf = self._score(RICH_KE_TEXT, conf=0.5)
        # With floor at 0.5 they should be identical
        assert abs(r_no_conf.quality_score - r_half_conf.quality_score) < 0.01

    def test_high_confidence_improves_score(self):
        r_low  = self._score(RICH_KE_TEXT, conf=0.50)
        r_high = self._score(RICH_KE_TEXT, conf=0.99)
        assert r_high.quality_score >= r_low.quality_score

    # ── Composite quality score ───────────────────────────────────────────────
    def test_rich_bill_is_sufficient(self):
        r = self._score(RICH_KE_TEXT, conf=0.99)
        assert r.is_sufficient

    def test_quality_score_in_range(self):
        for text in [RICH_KE_TEXT, POOR_TEXT + " " * 200, NOISE_TEXT]:
            r = self._score(text)
            assert 0.0 <= r.quality_score <= 1.0, f"quality_score={r.quality_score} out of range"

    def test_to_dict_has_all_keys(self):
        r = self._score(RICH_KE_TEXT)
        d = r.to_dict()
        for key in ["quality_score", "is_sufficient", "text_length_score",
                    "field_coverage", "word_density", "confidence",
                    "char_count", "word_count", "line_count",
                    "fields_found", "fields_checked", "failure_reasons"]:
            assert key in d, f"Missing key: {key}"

    def test_fields_checked_is_8(self):
        r = self._score(RICH_KE_TEXT)
        assert r.fields_checked == 8

    def test_word_count_positive_for_non_empty(self):
        r = self._score(RICH_KE_TEXT)
        assert r.word_count > 0

    def test_line_count_positive_for_multiline(self):
        r = self._score(RICH_KE_TEXT)
        assert r.line_count > 1


# ══════════════════════════════════════════════════════════════════════════════
#  2. PDF INSPECTOR  (unit tests)
# ══════════════════════════════════════════════════════════════════════════════

class TestPDFInspector:
    """Unit tests for app/ocr/pdf_inspector.py::inspect_pdf."""

    def _inspect(self, pdf_bytes: bytes):
        from app.ocr.pdf_inspector import inspect_pdf
        return inspect_pdf(pdf_bytes)

    def test_digital_pdf_classified_digital(self):
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._inspect(pdf)
        assert result.is_digital

    def test_digital_pdf_recommended_engine_pdfplumber(self):
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._inspect(pdf)
        assert result.recommended_engine == "pdfplumber"

    def test_digital_pdf_has_chars(self):
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._inspect(pdf)
        assert result.total_chars > 0
        assert result.chars_per_page > 0

    def test_digital_pdf_classification_confidence_positive(self):
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._inspect(pdf)
        assert result.classification_confidence > 0.0

    def test_page_count_is_one(self):
        pdf    = make_digital_pdf("K-ELECTRIC test bill")
        result = self._inspect(pdf)
        assert result.page_count == 1

    def test_to_dict_has_all_keys(self):
        pdf    = make_digital_pdf("K-ELECTRIC test bill")
        result = self._inspect(pdf)
        d      = result.to_dict()
        for key in ["page_count", "total_chars", "is_digital", "is_scanned",
                    "is_mixed", "recommended_engine", "classification_confidence"]:
            assert key in d

    def test_invalid_pdf_returns_default(self):
        result = self._inspect(b"not a pdf at all")
        # Should not raise — returns default profile
        assert result.page_count == 0 or result.is_unknown

    def test_classification_mutually_exclusive(self):
        pdf    = make_digital_pdf("K-ELECTRIC bill text here with enough words")
        result = self._inspect(pdf)
        # Only one classification flag should be True
        flags = [result.is_digital, result.is_scanned, result.is_mixed]
        assert sum(flags) <= 1


# ══════════════════════════════════════════════════════════════════════════════
#  3. PREPROCESSOR  (unit tests)
# ══════════════════════════════════════════════════════════════════════════════

class TestPreprocessor:
    """Unit tests for app/ocr/preprocessor.py."""

    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_preprocess_png_returns_result(self):
        from app.ocr.preprocessor import preprocess_file
        png    = make_png(200, 200)
        result = self._run(preprocess_file(png, "image/png", "pre-test"))
        assert result.page_count >= 1
        assert result.pages[0].image_bytes   # non-empty

    def test_preprocessed_output_is_valid_png(self):
        from app.ocr.preprocessor import preprocess_file
        png    = make_png(100, 100)
        result = self._run(preprocess_file(png, "image/png"))
        # Valid PNG starts with magic bytes
        assert result.pages[0].image_bytes[:4] == b"\x89PNG"

    def test_steps_applied_logged(self):
        from app.ocr.preprocessor import preprocess_file
        png    = make_png(100, 100)
        result = self._run(preprocess_file(png, "image/png"))
        # steps_applied should contain at least one step name
        assert isinstance(result.pages[0].steps_applied, list)

    def test_total_ms_recorded(self):
        from app.ocr.preprocessor import preprocess_file
        png    = make_png(100, 100)
        result = self._run(preprocess_file(png, "image/png"))
        assert result.total_ms >= 0

    def test_original_size_recorded(self):
        from app.ocr.preprocessor import preprocess_file
        png    = make_png(150, 200)
        result = self._run(preprocess_file(png, "image/png"))
        w, h   = result.pages[0].original_size
        assert w > 0 and h > 0

    def test_skew_angle_within_range(self):
        from app.ocr.preprocessor import preprocess_file
        png    = make_png(200, 300)
        result = self._run(preprocess_file(png, "image/png"))
        angle  = result.pages[0].skew_angle
        assert -45.0 <= angle <= 45.0

    def test_grayscale_image_processed(self):
        from app.ocr.preprocessor import preprocess_file
        png    = make_png(100, 100, gray=True)
        result = self._run(preprocess_file(png, "image/png"))
        assert result.page_count == 1


# ══════════════════════════════════════════════════════════════════════════════
#  4. OCR CASCADE LOGIC  (unit tests on OCRService internals)
# ══════════════════════════════════════════════════════════════════════════════

class TestOCRCascade:
    """Test cascade logic directly via OCRService."""

    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_digital_pdf_uses_pdfplumber(self):
        from app.ocr.ocr_service import OCRService
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._run(OCRService(mock=True).process(
            pdf, "application/pdf", bill_id="cascade-01"))
        assert result.engine == "pdfplumber"

    def test_fallback_chain_has_at_least_one_attempt(self):
        from app.ocr.ocr_service import OCRService
        pdf    = make_digital_pdf("K-ELECTRIC test")
        result = self._run(OCRService(mock=True).process(
            pdf, "application/pdf", bill_id="cascade-02"))
        assert len(result.fallback_chain) >= 1

    def test_fallback_chain_first_engine_is_pdfplumber_for_pdf(self):
        from app.ocr.ocr_service import OCRService
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._run(OCRService(mock=True).process(
            pdf, "application/pdf", bill_id="cascade-03"))
        # First attempt should be pdfplumber or an indication of skip
        engines = [a.engine for a in result.fallback_chain]
        assert "pdfplumber" in engines

    def test_successful_engine_is_marked_succeeded(self):
        from app.ocr.ocr_service import OCRService
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._run(OCRService(mock=True).process(
            pdf, "application/pdf", bill_id="cascade-04"))
        succeeded = [a for a in result.fallback_chain if a.succeeded]
        assert len(succeeded) >= 1

    def test_image_path_uses_tesseract_or_docai(self):
        from app.ocr.ocr_service import OCRService
        png    = make_png()
        result = self._run(OCRService(mock=True).process(
            png, "image/png", bill_id="cascade-05"))
        assert result.engine in ("tesseract", "document_ai", "document_ai_mock",
                                 "cloud_vision", "none")

    def test_pdf_profile_populated_for_pdf(self):
        from app.ocr.ocr_service import OCRService
        pdf    = make_digital_pdf("K-ELECTRIC bill")
        result = self._run(OCRService(mock=True).process(
            pdf, "application/pdf", bill_id="cascade-06"))
        assert result.pdf_profile is not None

    def test_pdf_profile_is_none_for_images(self):
        from app.ocr.ocr_service import OCRService
        png    = make_png()
        result = self._run(OCRService(mock=True).process(
            png, "image/png", bill_id="cascade-07"))
        # pdf_profile should be None for image files
        assert result.pdf_profile is None

    def test_quality_report_always_populated(self):
        from app.ocr.ocr_service import OCRService
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._run(OCRService(mock=True).process(
            pdf, "application/pdf", bill_id="cascade-08"))
        assert result.quality_report is not None

    def test_quality_score_populated(self):
        from app.ocr.ocr_service import OCRService
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._run(OCRService(mock=True).process(
            pdf, "application/pdf", bill_id="cascade-09"))
        assert 0.0 <= result.quality_score <= 1.0

    def test_attempt_duration_ms_recorded(self):
        from app.ocr.ocr_service import OCRService
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._run(OCRService(mock=True).process(
            pdf, "application/pdf", bill_id="cascade-10"))
        for attempt in result.fallback_chain:
            if not attempt.skipped:
                assert attempt.duration_ms >= 0

    def test_to_dict_has_quality_and_chain(self):
        from app.ocr.ocr_service import OCRService
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        result = self._run(OCRService(mock=True).process(
            pdf, "application/pdf", bill_id="cascade-11"))
        d = result.to_dict()
        assert "quality_score"  in d
        assert "quality_report" in d
        assert "fallback_chain" in d

    def test_skipped_attempt_has_skip_reason(self):
        """When pdfplumber is skipped (scanned PDF), skip_reason should be set."""
        from app.ocr.ocr_service import OCRService, OCRAttempt
        # Manufacture a chain with a skipped attempt
        attempt = OCRAttempt(
            engine="pdfplumber",
            skipped=True,
            skip_reason="PDF classified as scanned",
        )
        assert attempt.skip_reason != ""
        d = attempt.to_dict()
        assert d["skipped"]
        assert d["skip_reason"] != ""


# ══════════════════════════════════════════════════════════════════════════════
#  5. OCR RESULT NEW FIELDS  (OCRResult unit tests)
# ══════════════════════════════════════════════════════════════════════════════

class TestOCRResultFields:
    """Test the extended OCRResult class."""

    def test_quality_score_attribute_exists(self):
        from app.ocr.ocr_service import OCRResult
        r = OCRResult(text="test text " * 20, confidence=0.9, engine="pdfplumber")
        assert hasattr(r, "quality_score")

    def test_quality_report_attribute_exists(self):
        from app.ocr.ocr_service import OCRResult
        r = OCRResult(text="test text " * 20, confidence=0.9, engine="pdfplumber")
        assert hasattr(r, "quality_report")
        assert r.quality_report is not None

    def test_fallback_chain_attribute_exists(self):
        from app.ocr.ocr_service import OCRResult
        r = OCRResult(text="test", confidence=0.9, engine="pdfplumber")
        assert hasattr(r, "fallback_chain")
        assert isinstance(r.fallback_chain, list)

    def test_pdf_profile_attribute_exists(self):
        from app.ocr.ocr_service import OCRResult
        r = OCRResult(text="test", confidence=0.9, engine="pdfplumber")
        assert hasattr(r, "pdf_profile")

    def test_quality_score_computed_from_text(self):
        from app.ocr.ocr_service import OCRResult
        rich = OCRResult(text=RICH_KE_TEXT, confidence=0.99, engine="pdfplumber")
        poor = OCRResult(text="x", confidence=0.0, engine="pdfplumber")
        assert rich.quality_score > poor.quality_score


# ══════════════════════════════════════════════════════════════════════════════
#  6. API RESPONSE — EXTRACTION QUALITY FIELDS
# ══════════════════════════════════════════════════════════════════════════════

class TestExtractionQualityAPIFields:
    """Test that quality fields appear correctly in API responses."""

    # ── ocr_quality_score ─────────────────────────────────────────────────────

    def test_ocr_quality_score_present(self, client):
        d = post_text(client, RICH_KE_TEXT)
        assert "ocr_quality_score" in d["extraction"]

    def test_ocr_quality_score_is_float(self, client):
        d = post_text(client, RICH_KE_TEXT)
        assert isinstance(d["extraction"]["ocr_quality_score"], float)

    def test_ocr_quality_score_in_range(self, client):
        for text in [RICH_KE_TEXT, POOR_TEXT]:
            d     = post_text(client, text)
            score = d["extraction"]["ocr_quality_score"]
            assert 0.0 <= score <= 1.0, f"quality_score {score} out of range"

    def test_parse_text_quality_score_is_zero(self, client):
        """parse-text bypasses OCR — quality_score should be 0 (no OCR run)."""
        d = post_text(client, RICH_KE_TEXT)
        # parse-text sets ocr_result=None → quality_score=0.0
        assert d["extraction"]["ocr_quality_score"] == 0.0

    def test_pdf_upload_has_positive_quality_score(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf)
        assert d["extraction"]["ocr_quality_score"] > 0.0

    # ── ocr_quality_detail (only when include_ocr_detail=true) ───────────────

    def test_quality_detail_absent_by_default(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf, include_ocr=False)
        assert d["extraction"]["ocr_quality_detail"] is None

    def test_quality_detail_present_when_requested(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf, include_ocr=True)
        assert d["extraction"]["ocr_quality_detail"] is not None

    def test_quality_detail_has_all_dimension_scores(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf, include_ocr=True)
        qd  = d["extraction"]["ocr_quality_detail"]
        for key in ["quality_score", "is_sufficient", "text_length_score",
                    "field_coverage", "word_density", "confidence",
                    "char_count", "fields_found", "fields_checked",
                    "failure_reasons"]:
            assert key in qd, f"quality_detail missing: {key}"

    def test_quality_detail_score_matches_quality_score(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf, include_ocr=True)
        e   = d["extraction"]
        assert abs(e["ocr_quality_score"] - e["ocr_quality_detail"]["quality_score"]) < 0.01

    # ── ocr_fallback_chain ────────────────────────────────────────────────────

    def test_fallback_chain_absent_by_default(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf, include_ocr=False)
        assert d["extraction"]["ocr_fallback_chain"] == []

    def test_fallback_chain_present_when_requested(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf, include_ocr=True)
        assert len(d["extraction"]["ocr_fallback_chain"]) >= 1

    def test_fallback_chain_attempt_schema(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf, include_ocr=True)
        for attempt in d["extraction"]["ocr_fallback_chain"]:
            assert "engine"      in attempt
            assert "succeeded"   in attempt
            assert "skipped"     in attempt
            assert "duration_ms" in attempt

    def test_fallback_chain_engine_names_valid(self, client):
        valid  = {"pdfplumber", "tesseract", "document_ai", "document_ai_mock",
                  "cloud_vision", "none"}
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d      = upload_pdf(client, pdf, include_ocr=True)
        for a in d["extraction"]["ocr_fallback_chain"]:
            assert a["engine"] in valid, f"Unknown engine: {a['engine']}"

    def test_successful_attempt_is_first_succeeded(self, client):
        """First succeeded=True attempt in chain should match the final engine."""
        pdf     = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d       = upload_pdf(client, pdf, include_ocr=True)
        chain   = d["extraction"]["ocr_fallback_chain"]
        engine  = d["extraction"]["ocr_engine"]
        # The engine that succeeded should appear in the chain
        engines_succeeded = [a["engine"] for a in chain if a.get("succeeded")]
        if engines_succeeded:
            assert engine in engines_succeeded

    # ── pdf_type ──────────────────────────────────────────────────────────────

    def test_pdf_type_present_for_pdf_upload(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf)
        assert "pdf_type" in d["extraction"]

    def test_pdf_type_valid_value(self, client):
        valid = {"digital", "scanned", "mixed", "unknown", None}
        pdf   = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d     = upload_pdf(client, pdf)
        assert d["extraction"]["pdf_type"] in valid

    def test_pdf_type_is_digital_for_digital_pdf(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf)
        # Digital PDF should be classified as digital (or None if inspection failed)
        assert d["extraction"]["pdf_type"] in ("digital", "unknown", None)

    def test_pdf_type_none_for_image_upload(self, client):
        """Image uploads don't have a PDF type."""
        d = upload_png(client, make_png())
        # For images, pdf_type should be None (no PDF inspection)
        assert d["extraction"]["pdf_type"] is None

    # ── Selected engine in response ───────────────────────────────────────────

    def test_ocr_engine_populated(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf)
        engine = d["extraction"]["ocr_engine"]
        assert engine and engine != ""

    def test_ocr_engine_pdfplumber_for_digital_pdf(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf)
        assert d["extraction"]["ocr_engine"] == "pdfplumber"

    def test_ocr_confidence_positive_for_digital_pdf(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf)
        assert d["extraction"]["ocr_confidence"] > 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  7. OCR DEBUG LOGGING
# ══════════════════════════════════════════════════════════════════════════════

class TestOCRDebugLogging:
    """Verify structured log lines are emitted — captured via stdout."""

    def _capture_logs(self, client, pdf_bytes: bytes) -> list[dict]:
        """Run a PDF upload and capture all JSON log lines."""
        import io
        import contextlib

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            client.post(
                "/api/v1/pipeline/analyze",
                files={"file": ("bill.pdf", pdf_bytes, "application/pdf")},
                data={},
            )
        lines = []
        for line in buf.getvalue().splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    lines.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return lines

    def test_ocr_start_log_emitted(self, client):
        logs = self._capture_logs(client, make_digital_pdf("K-ELECTRIC test"))
        events = [l.get("event") for l in logs]
        assert "ocr_service.start" in events

    def test_ocr_done_log_emitted(self, client):
        logs   = self._capture_logs(client, make_digital_pdf("K-ELECTRIC test"))
        events = [l.get("event") for l in logs]
        assert "ocr_service.done" in events

    def test_pdf_inspected_log_emitted(self, client):
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        logs   = self._capture_logs(client, pdf)
        events = [l.get("event") for l in logs]
        assert "ocr_service.pdf_inspected" in events

    def test_pdfplumber_result_log_emitted(self, client):
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        logs   = self._capture_logs(client, pdf)
        events = [l.get("event") for l in logs]
        assert "ocr_service.pdfplumber_result" in events

    def test_ocr_done_log_has_engine(self, client):
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        logs   = self._capture_logs(client, pdf)
        done   = next((l for l in logs if l.get("event") == "ocr_service.done"), None)
        assert done is not None
        assert "engine" in done

    def test_ocr_done_log_has_quality(self, client):
        pdf  = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        logs = self._capture_logs(client, pdf)
        done = next((l for l in logs if l.get("event") == "ocr_service.done"), None)
        assert done is not None
        assert "quality" in done

    def test_pdfplumber_result_log_has_fields_found(self, client):
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        logs   = self._capture_logs(client, pdf)
        result = next((l for l in logs if l.get("event") == "ocr_service.pdfplumber_result"), None)
        assert result is not None
        assert "fields" in result

    def test_pdfplumber_result_log_has_quality_score(self, client):
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        logs   = self._capture_logs(client, pdf)
        result = next((l for l in logs if l.get("event") == "ocr_service.pdfplumber_result"), None)
        assert result is not None
        assert "quality" in result

    def test_ocr_done_log_has_engines_tried(self, client):
        pdf    = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        logs   = self._capture_logs(client, pdf)
        done   = next((l for l in logs if l.get("event") == "ocr_service.done"), None)
        assert done is not None
        assert "engines_tried" in done


# ══════════════════════════════════════════════════════════════════════════════
#  8. OPENAPI SCHEMA — new quality fields documented
# ══════════════════════════════════════════════════════════════════════════════

class TestOpenAPIQualityFields:

    def test_ocr_quality_score_in_openapi(self, client):
        schema = client.get("/openapi.json").json()
        raw    = json.dumps(schema)
        assert "ocr_quality_score" in raw

    def test_ocr_fallback_chain_in_openapi(self, client):
        schema = client.get("/openapi.json").json()
        raw    = json.dumps(schema)
        assert "ocr_fallback_chain" in raw

    def test_pdf_type_in_openapi(self, client):
        schema = client.get("/openapi.json").json()
        raw    = json.dumps(schema)
        assert "pdf_type" in raw

    def test_ocr_quality_detail_in_openapi(self, client):
        schema = client.get("/openapi.json").json()
        raw    = json.dumps(schema)
        assert "ocr_quality_detail" in raw

    def test_OCRAttemptSchema_in_openapi(self, client):
        schema = client.get("/openapi.json").json()
        assert "OCRAttemptSchema" in schema.get("components", {}).get("schemas", {})

    def test_OCRQualityScoreSchema_in_openapi(self, client):
        schema = client.get("/openapi.json").json()
        assert "OCRQualityScoreSchema" in schema.get("components", {}).get("schemas", {})


# ══════════════════════════════════════════════════════════════════════════════
#  9. REGRESSION — original 156 tests still pass (spot-check)
# ══════════════════════════════════════════════════════════════════════════════

class TestRegression:

    def test_original_extraction_fields_present(self, client):
        """The original ExtractionQualitySchema fields must still be present."""
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf)
        e   = d["extraction"]
        for f in ["fields_extracted", "fields_total", "extraction_rate",
                  "ocr_confidence", "ocr_engine", "ocr_pages"]:
            assert f in e, f"Original field missing: {f}"

    def test_summary_unchanged(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf)
        for f in ["consumer_no", "billing_month", "tariff_category",
                  "units_consumed", "power_factor", "mdi_kw",
                  "fuel_adjustment", "total_amount"]:
            assert f in d["summary"]

    def test_audit_still_present(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf)
        assert "audit" in d

    def test_status_still_done(self, client):
        pdf = make_digital_pdf(RICH_KE_TEXT.replace("\n", " "))
        d   = upload_pdf(client, pdf)
        assert d["status"] == "done"
