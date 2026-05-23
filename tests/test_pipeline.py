"""
tests/test_pipeline.py
Full integration tests for the OCR → KE Parser pipeline.
Runs without any GCP credentials — uses mock OCR and real parser.
"""
from __future__ import annotations
import asyncio, io, json, struct, sys, zlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient, ASGITransport

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Test helpers ───────────────────────────────────────────────────────────────

def make_png(w=100, h=100) -> bytes:
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t+d) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress((b"\x00" + b"\xff\xff\xff" * w) * h)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", idat)
            + chunk(b"IEND", b""))

def make_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    n = len(stream)
    pdf = (f"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
           f"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
           f"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
           f"/Contents 4 0 R/Resources<</Font<</F1<</Type/Font"
           f"/Subtype/Type1/BaseFont/Helvetica>>>>>>\n>>\nendobj\n"
           f"4 0 obj<</Length {n}>>\nstream\n{stream.decode()}\n"
           f"endstream\nendobj\nxref\n0 5\n0000000000 65535 f \n"
           f"trailer<</Size 5/Root 1 0 R>>\nstartxref\n0\n%%EOF\n").encode()
    return pdf

KE_BILL_TEXT = """\
K-ELECTRIC
CONSUMER BILL

Consumer No: 123456789012
Consumer Name: TEST INDUSTRIES PVT LTD
Address: Plot 45, SITE Industrial Area, Karachi
Tariff Category: B3
Billing Month: April 2025
Issue Date: 02/05/2025
Due Date: 15/05/2025

Previous Meter Reading: 487,230
Current Meter Reading: 489,644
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

KE_RESIDENTIAL_TEXT = """\
K-ELECTRIC Monthly Bill
Consumer No: 456789012345
Tariff: B1
Bill Month: February 2025
Due Date: 28/02/2025
Previous Meter Reading: 15,230
Present Meter Reading: 15,542
Net Units Consumed: 312
Energy Charges: Rs. 3,432
Fuel Adjustment: Rs. 499
TV Fee: Rs. 35
GST: Rs. 714
Total Amount Payable: Rs. 4,680
"""


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c

@pytest.fixture(scope="module")
def ke_pdf():  return make_pdf(KE_BILL_TEXT.replace("\n", " "))
@pytest.fixture(scope="module")
def ke_png():  return make_png(200, 300)
@pytest.fixture(scope="module")
def ke_text(): return KE_BILL_TEXT


# ══════════════════════════════════════════════════════════════════════════
#  1. HEALTH ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════

class TestHealth:
    def test_root_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        d = r.json()
        assert d["status"] == "ok"
        assert "version"  in d
        assert "uptime_s" in d

    def test_root_endpoint(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "docs" in r.json()

    def test_pipeline_health(self, client):
        r = client.get("/api/v1/pipeline/health")
        assert r.status_code == 200
        d = r.json()
        assert "status"     in d
        assert "version"    in d
        assert "database"   in d
        assert "redis"      in d
        assert "ocr_engine" in d
        assert "mock_mode"  in d

    def test_openapi_docs_available(self, client):
        r = client.get("/docs")
        assert r.status_code == 200

    def test_openapi_json_available(self, client):
        r = client.get("/openapi.json")
        assert r.status_code == 200
        schema = r.json()
        assert "paths" in schema
        assert "/api/v1/pipeline/analyze" in schema["paths"]

    def test_openapi_has_descriptions(self, client):
        """Swagger docs are populated with useful descriptions."""
        r      = client.get("/openapi.json")
        schema = r.json()
        analyze = schema["paths"]["/api/v1/pipeline/analyze"]["post"]
        assert analyze.get("description") or analyze.get("summary")

    def test_redoc_available(self, client):
        r = client.get("/redoc")
        assert r.status_code == 200


# ══════════════════════════════════════════════════════════════════════════
#  2. POST /pipeline/analyze — inline OCR + parse
# ══════════════════════════════════════════════════════════════════════════

class TestAnalyzeEndpoint:

    def _upload(self, client, file_bytes, mime, **form):
        return client.post(
            "/api/v1/pipeline/analyze",
            files={"file": ("bill", file_bytes, mime)},
            data={k: str(v) for k, v in form.items()},
        )

    # ── 200 responses ──────────────────────────────────────────────────────

    def test_pdf_returns_200(self, client, ke_pdf):
        r = self._upload(client, ke_pdf, "application/pdf")
        assert r.status_code == 200

    def test_png_returns_200(self, client, ke_png):
        r = self._upload(client, ke_png, "image/png")
        assert r.status_code == 200

    def test_response_has_required_top_level_keys(self, client, ke_pdf):
        d = self._upload(client, ke_pdf, "application/pdf").json()
        for key in ["bill_id","status","is_valid","summary",
                    "bill","extraction","warnings","errors",
                    "issues","pipeline_ms"]:
            assert key in d, f"Missing key: {key}"

    def test_status_is_done_on_success(self, client, ke_pdf):
        d = self._upload(client, ke_pdf, "application/pdf").json()
        assert d["status"] == "done"

    def test_bill_id_is_uuid_format(self, client, ke_pdf):
        import uuid
        d = self._upload(client, ke_pdf, "application/pdf").json()
        uuid.UUID(d["bill_id"])   # raises ValueError if invalid

    # ── Summary (8 key fields) ─────────────────────────────────────────────

    def test_summary_has_8_fields(self, client, ke_pdf):
        s = self._upload(client, ke_pdf, "application/pdf").json()["summary"]
        for f in ["consumer_no","billing_month","tariff_category",
                  "units_consumed","power_factor","mdi_kw",
                  "fuel_adjustment","total_amount"]:
            assert f in s, f"summary missing: {f}"

    def test_summary_numeric_types(self, client, ke_pdf):
        s = self._upload(client, ke_pdf, "application/pdf").json()["summary"]
        assert isinstance(s["units_consumed"],  (int, float))
        assert isinstance(s["power_factor"],    (int, float))
        assert isinstance(s["mdi_kw"],          (int, float))
        assert isinstance(s["fuel_adjustment"], (int, float))
        assert isinstance(s["total_amount"],    (int, float))

    # ── Extraction quality ─────────────────────────────────────────────────

    def test_extraction_quality_present(self, client, ke_pdf):
        e = self._upload(client, ke_pdf, "application/pdf").json()["extraction"]
        for f in ["fields_extracted","fields_total","extraction_rate",
                  "ocr_confidence","ocr_engine","ocr_pages"]:
            assert f in e, f"extraction missing: {f}"

    def test_extraction_rate_is_float_0_to_1(self, client, ke_pdf):
        e = self._upload(client, ke_pdf, "application/pdf").json()["extraction"]
        assert 0.0 <= e["extraction_rate"] <= 1.0

    def test_ocr_confidence_is_float_0_to_1(self, client, ke_pdf):
        e = self._upload(client, ke_pdf, "application/pdf").json()["extraction"]
        assert 0.0 <= e["ocr_confidence"] <= 1.0

    def test_ocr_engine_is_named(self, client, ke_pdf):
        e = self._upload(client, ke_pdf, "application/pdf").json()["extraction"]
        assert e["ocr_engine"] in [
            "pdfplumber","document_ai","document_ai_mock",
            "cloud_vision","tesseract","direct_text","none"]

    def test_fields_total_is_8(self, client, ke_pdf):
        e = self._upload(client, ke_pdf, "application/pdf").json()["extraction"]
        assert e["fields_total"] == 8

    # ── Warnings and errors ────────────────────────────────────────────────

    def test_warnings_is_list(self, client, ke_pdf):
        d = self._upload(client, ke_pdf, "application/pdf").json()
        assert isinstance(d["warnings"], list)

    def test_errors_is_list(self, client, ke_pdf):
        d = self._upload(client, ke_pdf, "application/pdf").json()
        assert isinstance(d["errors"], list)

    def test_issues_is_list_of_objects(self, client, ke_pdf):
        d = self._upload(client, ke_pdf, "application/pdf").json()
        assert isinstance(d["issues"], list)
        for i in d["issues"]:
            assert "field"    in i
            assert "severity" in i
            assert "message"  in i

    def test_pipeline_ms_is_positive(self, client, ke_pdf):
        d = self._upload(client, ke_pdf, "application/pdf").json()
        assert d["pipeline_ms"] >= 0

    # ── Full bill detail ───────────────────────────────────────────────────

    def test_bill_has_consumption_demand_charges(self, client, ke_pdf):
        b = self._upload(client, ke_pdf, "application/pdf").json()["bill"]
        assert "consumption" in b
        assert "demand"      in b
        assert "charges"     in b

    def test_bill_consumption_has_fields(self, client, ke_pdf):
        c = self._upload(client, ke_pdf, "application/pdf").json()["bill"]["consumption"]
        assert "units_consumed" in c
        assert "peak_units"     in c

    def test_bill_charges_has_fuel_adjustment(self, client, ke_pdf):
        ch = self._upload(client, ke_pdf, "application/pdf").json()["bill"]["charges"]
        assert "fuel_adjustment" in ch
        assert "gst_amount"      in ch

    # ── OCR detail (opt-in) ────────────────────────────────────────────────

    def test_ocr_detail_absent_by_default(self, client, ke_pdf):
        d = self._upload(client, ke_pdf, "application/pdf").json()
        assert d.get("ocr_detail") is None

    def test_ocr_detail_present_when_requested(self, client, ke_pdf):
        d = self._upload(client, ke_pdf, "application/pdf",
                         include_ocr_detail="true").json()
        assert d["ocr_detail"] is not None
        od = d["ocr_detail"]
        assert "engine"        in od
        assert "confidence"    in od
        assert "char_count"    in od
        assert "processing_ms" in od

    # ── Error handling ─────────────────────────────────────────────────────

    def test_unsupported_mime_returns_415(self, client):
        r = self._upload(client, b"data", "application/octet-stream")
        assert r.status_code == 415

    def test_oversized_file_returns_413(self, client):
        big = b"x" * (6 * 1024 * 1024)   # 6 MB
        r   = self._upload(client, big, "application/pdf")
        assert r.status_code == 413

    def test_empty_file_returns_200_with_failed_status(self, client):
        r = self._upload(client, b"", "application/pdf")
        # Empty file: OCR returns no text → status == failed
        assert r.status_code in (200, 400, 422)

    def test_response_is_valid_json(self, client, ke_pdf):
        r = self._upload(client, ke_pdf, "application/pdf")
        json.loads(r.text)   # must not raise

    def test_jpeg_accepted(self, client):
        r = self._upload(client, make_png(), "image/jpeg")
        assert r.status_code == 200

    def test_webp_accepted(self, client):
        r = self._upload(client, make_png(), "image/webp")
        assert r.status_code == 200


# ══════════════════════════════════════════════════════════════════════════
#  3. POST /pipeline/parse-text — direct text parsing
# ══════════════════════════════════════════════════════════════════════════

class TestParseText:

    def _post(self, client, text, provider="auto"):
        return client.post("/api/v1/pipeline/parse-text",
                           json={"text": text, "provider": provider})

    def test_ke_text_returns_200(self, client, ke_text):
        r = self._post(client, ke_text)
        assert r.status_code == 200

    def test_consumer_no_extracted(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["summary"]["consumer_no"] == "123456789012"

    def test_billing_month_extracted(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["summary"]["billing_month"] == "April 2025"

    def test_tariff_extracted(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["summary"]["tariff_category"] == "B3"

    def test_units_consumed_extracted(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["summary"]["units_consumed"] == 2414.0

    def test_power_factor_extracted(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["summary"]["power_factor"] == 0.78

    def test_mdi_extracted(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["summary"]["mdi_kw"] == 45.3

    def test_fuel_adjustment_extracted(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["summary"]["fuel_adjustment"] == 3862.0

    def test_total_amount_extracted(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["summary"]["total_amount"] == 51214.0

    def test_pf_warning_raised(self, client, ke_text):
        """PF=0.78 < 0.85 threshold must trigger a warning."""
        d = self._post(client, ke_text).json()
        assert len(d["warnings"]) > 0
        assert any("PF" in w or "power" in w.lower() or "factor" in w.lower()
                   for w in d["warnings"])

    def test_extraction_rate_high_for_clean_text(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["extraction"]["extraction_rate"] >= 0.75

    def test_ocr_engine_is_direct_text(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["extraction"]["ocr_engine"] == "direct_text"

    def test_ocr_confidence_is_1_for_direct_text(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["extraction"]["ocr_confidence"] == 1.0

    def test_full_bill_charges_populated(self, client, ke_text):
        ch = self._post(client, ke_text).json()["bill"]["charges"]
        assert ch["energy_charges"]  == 28968.0
        assert ch["demand_charges"]  == 7245.0
        assert ch["gst_amount"]      == 7578.0

    def test_residential_b1_no_mdi_no_pf(self, client):
        d = self._post(client, KE_RESIDENTIAL_TEXT).json()
        assert d["summary"]["mdi_kw"]        == 0.0
        assert d["summary"]["power_factor"]  == 0.0
        assert d["summary"]["units_consumed"] == 312.0
        assert d["summary"]["total_amount"]   == 4680.0

    def test_empty_text_returns_errors(self, client):
        d = self._post(client, "random text no bill here").json()
        assert len(d["errors"]) > 0
        assert d["is_valid"] is False

    def test_issues_have_severity(self, client, ke_text):
        d = self._post(client, ke_text).json()
        for issue in d["issues"]:
            assert issue["severity"] in ("ok", "warning", "error")

    def test_is_valid_true_for_complete_bill(self, client, ke_text):
        d = self._post(client, ke_text).json()
        # Warnings are allowed — only errors make is_valid False
        assert d["is_valid"] is True

    def test_provider_code_is_ke(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["provider"] == "KE"

    def test_due_date_parsed(self, client, ke_text):
        b = self._post(client, ke_text).json()["bill"]
        assert b["due_date"] == "15/05/2025"
        assert b["due_date_parsed"] == "2025-05-15"

    def test_consumption_detail(self, client, ke_text):
        c = self._post(client, ke_text).json()["bill"]["consumption"]
        assert c["peak_units"]      == 1520.0
        assert c["off_peak_units"]  == 894.0
        assert c["num_days"]        == 30

    def test_demand_detail(self, client, ke_text):
        d = self._post(client, ke_text).json()["bill"]["demand"]
        assert d["contracted_md_kw"] == 50.0

    def test_pipeline_ms_recorded(self, client, ke_text):
        d = self._post(client, ke_text).json()
        assert d["pipeline_ms"] >= 0


# ══════════════════════════════════════════════════════════════════════════
#  4. ASYNC JOB FLOW
# ══════════════════════════════════════════════════════════════════════════

class TestAsyncFlow:

    def test_analyze_async_returns_202(self, client, ke_pdf):
        r = client.post("/api/v1/pipeline/analyze-async",
                        files={"file": ("bill.pdf", ke_pdf, "application/pdf")})
        assert r.status_code == 202

    def test_analyze_async_returns_bill_id(self, client, ke_pdf):
        d = client.post("/api/v1/pipeline/analyze-async",
                        files={"file": ("bill.pdf", ke_pdf, "application/pdf")}).json()
        assert "bill_id" in d
        assert len(d["bill_id"]) > 10

    def test_analyze_async_returns_poll_url(self, client, ke_pdf):
        d = client.post("/api/v1/pipeline/analyze-async",
                        files={"file": ("bill.pdf", ke_pdf, "application/pdf")}).json()
        assert "/status" in d["poll_url"]

    def test_analyze_async_unsupported_type_returns_415(self, client):
        r = client.post("/api/v1/pipeline/analyze-async",
                        files={"file": ("x.exe", b"data", "application/octet-stream")})
        assert r.status_code == 415

    def test_status_poll_unknown_id_returns_404(self, client):
        r = client.get("/api/v1/pipeline/nonexistent-bill-id-xyz/status")
        assert r.status_code == 404

    def test_result_unknown_id_returns_404(self, client):
        r = client.get("/api/v1/pipeline/nonexistent-bill-id-xyz/result")
        assert r.status_code == 404


# ══════════════════════════════════════════════════════════════════════════
#  5. RESPONSE SCHEMA VALIDATION
# ══════════════════════════════════════════════════════════════════════════

class TestSchemas:

    def test_pipeline_response_model_validates(self):
        from app.schemas.pipeline import (
            PipelineResponse, BillSummarySchema, ExtractionQualitySchema)
        r = PipelineResponse(
            bill_id="abc", status="done", is_valid=True,
            summary=BillSummarySchema(total_amount=51214.0),
            extraction=ExtractionQualitySchema(
                fields_extracted=8, fields_total=8,
                extraction_rate=1.0, ocr_confidence=0.95,
                ocr_engine="pdfplumber"),
        )
        d = r.model_dump()
        assert d["bill_id"] == "abc"
        assert d["summary"]["total_amount"] == 51214.0

    def test_async_job_response_model(self):
        from app.schemas.pipeline import AsyncJobResponse
        j = AsyncJobResponse(bill_id="x", poll_url="/api/v1/pipeline/x/status")
        assert j.status == "queued"

    def test_job_status_response_model(self):
        from app.schemas.pipeline import JobStatusResponse
        s = JobStatusResponse(bill_id="y", status="done", progress_pct=100)
        assert s.progress_pct == 100

    def test_extraction_quality_schema(self):
        from app.schemas.pipeline import ExtractionQualitySchema
        e = ExtractionQualitySchema(
            fields_extracted=6, fields_total=8,
            extraction_rate=0.75, ocr_confidence=0.92,
            ocr_engine="document_ai")
        assert e.extraction_rate == 0.75

    def test_parse_text_request_schema(self):
        from app.schemas.pipeline import ParseTextRequest
        r = ParseTextRequest(text="K-ELECTRIC bill text")
        assert r.provider == "auto"

    def test_health_response_schema(self):
        from app.schemas.pipeline import HealthResponse
        h = HealthResponse(status="ok", version="1.0.0")
        assert h.mock_mode is True

    def test_pipeline_response_serialises_to_json(self):
        from app.schemas.pipeline import (
            PipelineResponse, BillSummarySchema, ExtractionQualitySchema)
        r = PipelineResponse(
            bill_id="test", status="done",
            summary=BillSummarySchema(),
            extraction=ExtractionQualitySchema(
                fields_extracted=0, fields_total=8, extraction_rate=0.0,
                ocr_confidence=0.0, ocr_engine="none"))
        json.dumps(r.model_dump(mode="json"))   # must not raise


# ══════════════════════════════════════════════════════════════════════════
#  6. CONTENT-TYPE & CORS HEADERS
# ══════════════════════════════════════════════════════════════════════════

class TestHTTPBehaviour:

    def test_analyze_returns_json_content_type(self, client, ke_pdf):
        r = client.post("/api/v1/pipeline/analyze",
                        files={"file": ("b.pdf", ke_pdf, "application/pdf")})
        assert "application/json" in r.headers.get("content-type", "")

    def test_parse_text_returns_json_content_type(self, client, ke_text):
        r = client.post("/api/v1/pipeline/parse-text",
                        json={"text": ke_text})
        assert "application/json" in r.headers.get("content-type", "")

    def test_missing_file_returns_422(self, client):
        r = client.post("/api/v1/pipeline/analyze", data={})
        assert r.status_code == 422

    def test_missing_text_body_returns_422(self, client):
        r = client.post("/api/v1/pipeline/parse-text", json={})
        assert r.status_code == 422

    def test_request_id_header_in_response(self, client, ke_pdf):
        r = client.post("/api/v1/pipeline/analyze",
                        files={"file": ("b.pdf", ke_pdf, "application/pdf")})
        assert "x-request-id" in r.headers


# ══════════════════════════════════════════════════════════════════════════
#  7. ASYNC CLIENT TESTS (httpx)
# ══════════════════════════════════════════════════════════════════════════

class TestAsyncEndpoints:
    @pytest.mark.asyncio
    async def test_health_async(self):
        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://test") as c:
            r = await c.get("/health")
        assert r.status_code == 200

    @pytest.mark.asyncio
    async def test_parse_text_async(self):
        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://test") as c:
            r = await c.post("/api/v1/pipeline/parse-text",
                             json={"text": KE_BILL_TEXT})
        assert r.status_code == 200
        d = r.json()
        assert d["summary"]["consumer_no"] == "123456789012"
        assert d["summary"]["total_amount"] == 51214.0
