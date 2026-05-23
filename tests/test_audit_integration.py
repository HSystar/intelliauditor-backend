"""
tests/test_audit_integration.py
Integration tests: OCR + KE Parser + Audit Engine through the FastAPI pipeline.

All tests run without GCP credentials — OCR uses mock/pdfplumber mode.
Covers every new audit field in the response schema.
The existing test_pipeline.py (77 tests) must still pass unchanged.
"""
from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers — minimal test files
# ─────────────────────────────────────────────────────────────────────────────

def _png(w: int = 50, h: int = 50) -> bytes:
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress((b"\x00" + b"\xff\xff\xff" * w) * h)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    n = len(stream)
    return (
        f"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        f"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        f"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R"
        f"/Resources<</Font<</F1<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>>>\n"
        f">>\nendobj\n4 0 obj<</Length {n}>>\nstream\n{stream.decode()}\nendstream\nendobj\n"
        f"xref\n0 5\n0000000000 65535 f \ntrailer<</Size 5/Root 1 0 R>>\nstartxref\n0\n%%EOF\n"
    ).encode()


# ─── Bill text fixtures ───────────────────────────────────────────────────────

B4_TEXT = """\
K-ELECTRIC CONSUMER BILL
Consumer No: 741852963014
Consumer Name: STAR TEXTILES LIMITED
Tariff Category: B4
Billing Month: January 2025
Due Date: 14/02/2025
Previous Meter Reading: 400000
Current Meter Reading: 408450
Units Consumed: 8,450
Peak Units: 4,800
Off Peak Units: 3,650
No. of Days: 30
MDI: 185.7 KW
Contracted Load: 150 KW
Power Factor: 0.72
KVAR Reading: 98.4
Energy Charges: Rs. 101,400
Demand Charges: Rs. 18,570
Fuel Price Adjustment: Rs. 13,520
Power Factor Surcharge: Rs. 13,182
GST @ 18%: Rs. 26,489
Withholding Tax: Rs. 8,716
TV Fee: Rs. 35
Net Amount Payable: Rs. 182,112
Amount After Due Date: Rs. 191,218
"""

B3_TEXT = """\
K-ELECTRIC CONSUMER BILL
Consumer No: 123456789012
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
TV Fee: Rs. 35
GST @ 18%: Rs. 7,578
Income Tax: Rs. 1,448
Meter Rent: Rs. 50
Arrears: Rs. 0
Total Amount Payable: Rs. 51,214
Amount After Due Date: Rs. 53,775
"""

C1_TEXT = """\
KARACHI ELECTRIC SUPPLY COMPANY (K-Electric)
Consumer No: 987654321098
Tariff Category: C1
Billing Month: March-2025
Due Date: 20/04/2025
Units Consumed: 1,670
Number of Days: 31
MDI: 32.8 KW
Sanctioned Load: 40 KW
Power Factor: 0.91
Energy Charges: 21,710
Maximum Demand Charges: 5,248
Fuel Adjustment Charges (FAC): 2,672
GST: 5,267
WHT: 1,085
Arrears from previous bill: 1,250
Total Amount Due: 37,267
"""

B1_TEXT = """\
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

LATE_TEXT = """\
K-ELECTRIC CONSUMER BILL
Consumer No: 555444333222
Tariff Category: C1
Billing Month: March 2025
Due Date: 15/04/2025
Units Consumed: 3,200
No. of Days: 28
MDI: 65.0 KW
Contracted Load: 80 KW
Power Factor: 0.88
Energy Charges: Rs. 48,000
Demand Charges: Rs. 9,100
Fuel Price Adjustment: Rs. 18,560
TV Fee: Rs. 35
GST @ 18%: Rs. 13,642
Income Tax: Rs. 4,845
Late Payment Surcharge: Rs. 2,200
Arrears: Rs. 8,000
Total Amount Payable: Rs. 104,382
"""


# ─────────────────────────────────────────────────────────────────────────────
#  Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def post_text(client, text: str, provider: str = "auto") -> dict:
    r = client.post("/api/v1/pipeline/parse-text",
                    json={"text": text, "provider": provider})
    assert r.status_code == 200, f"Expected 200, got {r.status_code}: {r.text[:200]}"
    return r.json()


# ══════════════════════════════════════════════════════════════════════════════
#  1. AUDIT FIELD PRESENCE
# ══════════════════════════════════════════════════════════════════════════════

class TestAuditFieldPresence:
    """Every field required by spec must be present in the response."""

    def test_audit_key_exists(self, client):
        d = post_text(client, B3_TEXT)
        assert "audit" in d, "Top-level 'audit' key missing from response"

    def test_audit_is_not_null_on_success(self, client):
        d = post_text(client, B3_TEXT)
        assert d["audit"] is not None

    def test_audit_summary_exists(self, client):
        d = post_text(client, B3_TEXT)
        assert "summary" in d["audit"]

    def test_audit_score_present(self, client):
        d = post_text(client, B3_TEXT)
        assert "audit_score" in d["audit"]["summary"]

    def test_estimated_savings_pkr_present(self, client):
        d = post_text(client, B3_TEXT)
        assert "estimated_monthly_saving_pkr" in d["audit"]["summary"]
        assert "estimated_annual_saving_pkr"  in d["audit"]["summary"]

    def test_findings_key_present(self, client):
        d = post_text(client, B3_TEXT)
        assert "findings" in d["audit"]

    def test_recommendations_key_present(self, client):
        d = post_text(client, B3_TEXT)
        assert "recommendations" in d["audit"]

    def test_detected_penalties_key_present(self, client):
        d = post_text(client, B3_TEXT)
        assert "detected_penalties" in d["audit"]

    def test_efficiency_insights_key_present(self, client):
        d = post_text(client, B3_TEXT)
        assert "efficiency_insights" in d["audit"]

    def test_all_summary_fields_present(self, client):
        s = post_text(client, B3_TEXT)["audit"]["summary"]
        required = [
            "audit_score", "risk_level", "finding_counts",
            "estimated_monthly_saving_pkr", "estimated_annual_saving_pkr",
            "saving_pct", "total_penalty_pkr", "charges_breakdown",
            "score_breakdown", "engine_ms", "analysis_version",
        ]
        for field in required:
            assert field in s, f"summary.{field} missing"

    def test_finding_schema_fields(self, client):
        d = post_text(client, B4_TEXT)
        for f in d["audit"]["findings"]:
            assert "id"                  in f
            assert "category"            in f
            assert "severity"            in f
            assert "title"               in f
            assert "description"         in f
            assert "financial_impact_pkr" in f
            assert "evidence"            in f

    def test_recommendation_schema_fields(self, client):
        d = post_text(client, B4_TEXT)
        for r in d["audit"]["recommendations"]:
            assert "id"                in r
            assert "priority"          in r
            assert "title"             in r
            assert "description"       in r
            assert "monthly_saving_pkr" in r
            assert "annual_saving_pkr"  in r
            assert "effort"            in r
            assert "payback_months"    in r
            assert "capex_pkr"         in r
            assert "category"          in r

    def test_detected_penalty_schema_fields(self, client):
        d = post_text(client, B4_TEXT)
        for p in d["audit"]["detected_penalties"]:
            assert "penalty_type" in p
            assert "monthly_pkr"  in p
            assert "annual_pkr"   in p
            assert "description"  in p
            assert "avoidable"    in p

    def test_efficiency_insight_schema_fields(self, client):
        d = post_text(client, B4_TEXT)
        for i in d["audit"]["efficiency_insights"]:
            assert "insight_type"          in i
            assert "title"                 in i
            assert "description"           in i
            assert "potential_saving_pkr"  in i


# ══════════════════════════════════════════════════════════════════════════════
#  2. AUDIT SCORE VALUES
# ══════════════════════════════════════════════════════════════════════════════

class TestAuditScoreValues:

    def test_score_is_float(self, client):
        d = post_text(client, B3_TEXT)
        assert isinstance(d["audit"]["summary"]["audit_score"], float)

    def test_score_between_0_and_100(self, client):
        for text in [B4_TEXT, B3_TEXT, C1_TEXT, B1_TEXT]:
            d     = post_text(client, text)
            score = d["audit"]["summary"]["audit_score"]
            assert 0.0 <= score <= 100.0, f"Score {score} out of range"

    def test_b4_score_below_70(self, client):
        """B4 with PF=0.72 and MDI overrun must score below 70."""
        d = post_text(client, B4_TEXT)
        assert d["audit"]["summary"]["audit_score"] < 70.0

    def test_b1_residential_scores_100(self, client):
        """Clean residential bill with no MDI/PF issues should score 100."""
        d = post_text(client, B1_TEXT)
        assert d["audit"]["summary"]["audit_score"] == 100.0

    def test_b3_score_below_90(self, client):
        """B3 with PF=0.78 must deduct points."""
        d = post_text(client, B3_TEXT)
        assert d["audit"]["summary"]["audit_score"] < 90.0

    def test_risk_level_valid(self, client):
        valid = {"low", "medium", "high", "critical"}
        for text in [B4_TEXT, B3_TEXT, C1_TEXT, B1_TEXT]:
            d = post_text(client, text)
            assert d["audit"]["summary"]["risk_level"] in valid

    def test_b4_risk_high_or_critical(self, client):
        d = post_text(client, B4_TEXT)
        assert d["audit"]["summary"]["risk_level"] in ("high", "critical")

    def test_b1_risk_low(self, client):
        d = post_text(client, B1_TEXT)
        assert d["audit"]["summary"]["risk_level"] == "low"


# ══════════════════════════════════════════════════════════════════════════════
#  3. ESTIMATED SAVINGS
# ══════════════════════════════════════════════════════════════════════════════

class TestEstimatedSavings:

    def test_savings_are_floats(self, client):
        s = post_text(client, B4_TEXT)["audit"]["summary"]
        assert isinstance(s["estimated_monthly_saving_pkr"], float)
        assert isinstance(s["estimated_annual_saving_pkr"],  float)

    def test_annual_saving_is_12x_monthly(self, client):
        s = post_text(client, B4_TEXT)["audit"]["summary"]
        assert abs(s["estimated_annual_saving_pkr"] - s["estimated_monthly_saving_pkr"] * 12) < 1.0

    def test_b4_monthly_saving_exceeds_15k(self, client):
        """PF penalty + MDI overrun on B4 should yield > PKR 15,000/month saving."""
        s = post_text(client, B4_TEXT)["audit"]["summary"]
        assert s["estimated_monthly_saving_pkr"] > 15_000.0

    def test_b1_saving_is_zero(self, client):
        """Perfect residential bill has no savings to capture."""
        s = post_text(client, B1_TEXT)["audit"]["summary"]
        assert s["estimated_monthly_saving_pkr"] == 0.0

    def test_saving_pct_is_reasonable(self, client):
        """Saving percentage should be between 0 and 100."""
        for text in [B4_TEXT, B3_TEXT, C1_TEXT]:
            s = post_text(client, text)["audit"]["summary"]
            assert 0.0 <= s["saving_pct"] <= 100.0


# ══════════════════════════════════════════════════════════════════════════════
#  4. FINDINGS CONTENT
# ══════════════════════════════════════════════════════════════════════════════

class TestFindingsContent:

    def test_b3_has_pf_below_threshold(self, client):
        d = post_text(client, B3_TEXT)
        ids = [f["id"] for f in d["audit"]["findings"]]
        assert "PF_BELOW_THRESHOLD" in ids

    def test_b4_has_mdi_exceeded(self, client):
        d = post_text(client, B4_TEXT)
        ids = [f["id"] for f in d["audit"]["findings"]]
        assert "MDI_EXCEEDED_CONTRACT" in ids

    def test_severity_values_are_valid(self, client):
        valid = {"critical", "high", "medium", "low", "info"}
        d = post_text(client, B4_TEXT)
        for f in d["audit"]["findings"]:
            assert f["severity"] in valid

    def test_category_values_are_valid(self, client):
        valid = {
            "power_factor", "maximum_demand", "fuel_adjustment",
            "consumption_anomaly", "tariff", "billing_verification",
            "billing_cycle",
        }
        d = post_text(client, B4_TEXT)
        for f in d["audit"]["findings"]:
            assert f["category"] in valid

    def test_finding_impact_is_float(self, client):
        d = post_text(client, B4_TEXT)
        for f in d["audit"]["findings"]:
            assert isinstance(f["financial_impact_pkr"], (int, float))

    def test_pf_finding_has_evidence_keys(self, client):
        d = post_text(client, B3_TEXT)
        pf = next(f for f in d["audit"]["findings"] if f["id"] == "PF_BELOW_THRESHOLD")
        for key in ["power_factor", "threshold", "deficit", "monthly_penalty_pkr"]:
            assert key in pf["evidence"], f"evidence missing: {key}"

    def test_mdi_finding_has_evidence_keys(self, client):
        d = post_text(client, B4_TEXT)
        mdi = next(f for f in d["audit"]["findings"] if f["id"] == "MDI_EXCEEDED_CONTRACT")
        for key in ["mdi_kw", "contracted_kw", "excess_kw", "penalty_pkr"]:
            assert key in mdi["evidence"], f"evidence missing: {key}"

    def test_b1_no_high_or_critical_findings(self, client):
        d = post_text(client, B1_TEXT)
        bad = [f for f in d["audit"]["findings"]
               if f["severity"] in ("high", "critical")]
        assert len(bad) == 0

    def test_finding_count_dict_has_all_keys(self, client):
        fc = post_text(client, B4_TEXT)["audit"]["summary"]["finding_counts"]
        for key in ("critical", "high", "medium", "low", "info"):
            assert key in fc


# ══════════════════════════════════════════════════════════════════════════════
#  5. RECOMMENDATIONS CONTENT
# ══════════════════════════════════════════════════════════════════════════════

class TestRecommendationsContent:

    def test_b3_has_capacitor_recommendation(self, client):
        d = post_text(client, B3_TEXT)
        ids = [r["id"] for r in d["audit"]["recommendations"]]
        assert "INSTALL_CAPACITOR_BANK" in ids

    def test_b4_has_increase_md_recommendation(self, client):
        d = post_text(client, B4_TEXT)
        ids = [r["id"] for r in d["audit"]["recommendations"]]
        assert "INCREASE_CONTRACTED_MD" in ids

    def test_b1_has_no_recommendations(self, client):
        d = post_text(client, B1_TEXT)
        assert len(d["audit"]["recommendations"]) == 0

    def test_recommendations_sorted_by_priority(self, client):
        recs = post_text(client, B4_TEXT)["audit"]["recommendations"]
        priorities = [r["priority"] for r in recs]
        assert priorities == sorted(priorities)

    def test_annual_saving_is_12x_monthly(self, client):
        recs = post_text(client, B4_TEXT)["audit"]["recommendations"]
        for r in recs:
            assert abs(r["annual_saving_pkr"] - r["monthly_saving_pkr"] * 12) < 1.0

    def test_effort_values_are_valid(self, client):
        recs = post_text(client, B4_TEXT)["audit"]["recommendations"]
        for r in recs:
            assert r["effort"] in ("low", "medium", "high")

    def test_payback_months_positive_when_present(self, client):
        recs = post_text(client, B4_TEXT)["audit"]["recommendations"]
        for r in recs:
            if r["payback_months"] is not None:
                assert r["payback_months"] > 0

    def test_capex_non_negative(self, client):
        recs = post_text(client, B4_TEXT)["audit"]["recommendations"]
        for r in recs:
            assert r["capex_pkr"] >= 0


# ══════════════════════════════════════════════════════════════════════════════
#  6. DETECTED PENALTIES
# ══════════════════════════════════════════════════════════════════════════════

class TestDetectedPenalties:

    def test_b4_has_pf_penalty(self, client):
        d = post_text(client, B4_TEXT)
        types = [p["penalty_type"] for p in d["audit"]["detected_penalties"]]
        assert "PF_SURCHARGE" in types

    def test_b4_has_mdi_overrun_penalty(self, client):
        d = post_text(client, B4_TEXT)
        types = [p["penalty_type"] for p in d["audit"]["detected_penalties"]]
        assert "MDI_OVERRUN" in types

    def test_late_bill_has_late_payment_penalty(self, client):
        d = post_text(client, LATE_TEXT)
        types = [p["penalty_type"] for p in d["audit"]["detected_penalties"]]
        assert "LATE_PAYMENT" in types

    def test_b1_has_no_penalties(self, client):
        d = post_text(client, B1_TEXT)
        assert len(d["audit"]["detected_penalties"]) == 0

    def test_penalty_monthly_pkr_positive(self, client):
        for p in post_text(client, B4_TEXT)["audit"]["detected_penalties"]:
            assert p["monthly_pkr"] > 0

    def test_penalty_annual_is_12x_monthly(self, client):
        for p in post_text(client, B4_TEXT)["audit"]["detected_penalties"]:
            assert abs(p["annual_pkr"] - p["monthly_pkr"] * 12) < 1.0

    def test_avoidable_is_bool(self, client):
        for p in post_text(client, B4_TEXT)["audit"]["detected_penalties"]:
            assert isinstance(p["avoidable"], bool)

    def test_total_penalty_matches_sum(self, client):
        d    = post_text(client, B4_TEXT)
        s    = d["audit"]["summary"]["total_penalty_pkr"]
        pens = d["audit"]["detected_penalties"]
        computed = sum(p["monthly_pkr"] for p in pens)
        assert abs(s - computed) < 1.0, f"total_penalty_pkr {s} != sum {computed}"


# ══════════════════════════════════════════════════════════════════════════════
#  7. EFFICIENCY INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════

class TestEfficiencyInsights:

    def test_b4_has_ez_tariff_insight(self, client):
        """B4 with MDI >= 100 kW should flag the EZ tariff opportunity."""
        d      = post_text(client, B4_TEXT)
        types  = [i["insight_type"] for i in d["audit"]["efficiency_insights"]]
        assert "TARIFF_OPPORTUNITY" in types

    def test_c1_has_over_contracted_insight(self, client):
        """C1 with MDI=32.8 on 40 kW contract → over-contracted."""
        d     = post_text(client, C1_TEXT)
        types = [i["insight_type"] for i in d["audit"]["efficiency_insights"]]
        assert "OVER_CONTRACTED_MD" in types

    def test_b1_no_insights(self, client):
        """Residential B1 has no strategic efficiency insights."""
        d = post_text(client, B1_TEXT)
        assert len(d["audit"]["efficiency_insights"]) == 0

    def test_insight_type_values_are_valid(self, client):
        valid = {"TARIFF_OPPORTUNITY", "TOU_SHIFT", "EZ_ZONE",
                 "OVER_CONTRACTED_MD", "PF_BONUS"}
        for text in [B4_TEXT, B3_TEXT, C1_TEXT]:
            d = post_text(client, text)
            for i in d["audit"]["efficiency_insights"]:
                assert i["insight_type"] in valid

    def test_potential_saving_non_negative(self, client):
        d = post_text(client, B4_TEXT)
        for i in d["audit"]["efficiency_insights"]:
            assert i["potential_saving_pkr"] >= 0


# ══════════════════════════════════════════════════════════════════════════════
#  8. CHARGES BREAKDOWN
# ══════════════════════════════════════════════════════════════════════════════

class TestChargesBreakdown:

    def test_charges_breakdown_in_summary(self, client):
        s = post_text(client, B4_TEXT)["audit"]["summary"]
        assert "charges_breakdown" in s
        assert isinstance(s["charges_breakdown"], dict)

    def test_energy_charges_in_breakdown(self, client):
        cb = post_text(client, B4_TEXT)["audit"]["summary"]["charges_breakdown"]
        assert "energy_charges" in cb

    def test_breakdown_has_pkr_and_pct(self, client):
        cb = post_text(client, B4_TEXT)["audit"]["summary"]["charges_breakdown"]
        for name, vals in cb.items():
            assert "pkr" in vals, f"{name} missing pkr"
            assert "pct" in vals, f"{name} missing pct"

    def test_breakdown_pct_positive(self, client):
        """Charges above 0.1% of total should have pct > 0 (small charges may round to 0.0)."""
        d  = post_text(client, B4_TEXT)
        cb = d["audit"]["summary"]["charges_breakdown"]
        total = d["summary"]["total_amount"]
        for name, vals in cb.items():
            # Only assert pct > 0 for charges that represent at least 0.1% of total
            if total > 0 and vals["pkr"] / total > 0.001:
                assert vals["pct"] > 0, f"{name} pkr={vals['pkr']} is >0.1% of total but pct=0"


# ══════════════════════════════════════════════════════════════════════════════
#  9. FILE UPLOAD ENDPOINTS INCLUDE AUDIT
# ══════════════════════════════════════════════════════════════════════════════

class TestFileUploadAudit:

    def _upload(self, client, file_bytes, mime):
        return client.post(
            "/api/v1/pipeline/analyze",
            files={"file": ("bill", file_bytes, mime)},
            data={},
        )

    def test_pdf_upload_includes_audit(self, client):
        # Digital PDF with embedded KE text
        pdf  = _pdf(B3_TEXT.replace("\n", " "))
        r    = self._upload(client, pdf, "application/pdf")
        assert r.status_code == 200
        d    = r.json()
        assert "audit" in d
        assert d["audit"] is not None

    def test_png_upload_includes_audit(self, client):
        # PNG → mock OCR returns generic text → audit runs
        r = self._upload(client, _png(), "image/png")
        assert r.status_code == 200
        d = r.json()
        assert "audit" in d
        # audit may be None if OCR returns no useful text (blank PNG)
        # — that is correct behaviour, not a bug

    def test_pdf_audit_score_present(self, client):
        pdf = _pdf(B3_TEXT.replace("\n", " "))
        r   = self._upload(client, pdf, "application/pdf")
        d   = r.json()
        if d.get("audit"):
            assert "audit_score" in d["audit"]["summary"]

    def test_audit_null_on_failed_status(self, client):
        """When status==failed (blank file), audit should be None."""
        r = self._upload(client, b"", "application/pdf")
        d = r.json()
        if d.get("status") == "failed":
            assert d.get("audit") is None


# ══════════════════════════════════════════════════════════════════════════════
#  10. HEALTH ENDPOINT INCLUDES AUDIT ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class TestHealthEndpoint:

    def test_health_has_audit_engine_key(self, client):
        r = client.get("/api/v1/pipeline/health")
        assert r.status_code == 200
        assert "audit_engine" in r.json()

    def test_audit_engine_status_ok(self, client):
        r = client.get("/api/v1/pipeline/health")
        assert r.json()["audit_engine"] == "ok"


# ══════════════════════════════════════════════════════════════════════════════
#  11. JSON SERIALISATION & TYPES
# ══════════════════════════════════════════════════════════════════════════════

class TestJSONSerialisation:

    def test_full_response_is_valid_json(self, client):
        r = client.post("/api/v1/pipeline/parse-text",
                        json={"text": B4_TEXT})
        json.loads(r.text)   # must not raise

    def test_audit_score_is_float_not_int(self, client):
        d = post_text(client, B4_TEXT)
        score = d["audit"]["summary"]["audit_score"]
        assert isinstance(score, float)

    def test_financial_fields_rounded_to_2dp(self, client):
        s = post_text(client, B4_TEXT)["audit"]["summary"]
        for key in ["estimated_monthly_saving_pkr", "estimated_annual_saving_pkr",
                    "total_penalty_pkr"]:
            val = s[key]
            assert val == round(val, 2), f"{key} = {val} is not rounded to 2dp"

    def test_openapi_schema_includes_audit_field(self, client):
        r = client.get("/openapi.json")
        raw = r.text
        assert "audit_score"      in raw
        assert "detected_penalties" in raw
        assert "efficiency_insights" in raw
        assert "AuditResultSchema"  in raw

    def test_swagger_docs_mention_audit(self, client):
        r = client.get("/openapi.json")
        schema = r.json()
        analyze_desc = (
            schema["paths"]["/api/v1/pipeline/analyze"]["post"]
            .get("description", "")
        )
        assert "audit" in analyze_desc.lower() or "score" in analyze_desc.lower()


# ══════════════════════════════════════════════════════════════════════════════
#  12. ASYNC CLIENT
# ══════════════════════════════════════════════════════════════════════════════

class TestAsyncAudit:

    @pytest.mark.asyncio
    async def test_parse_text_audit_async(self):
        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://test") as c:
            r = await c.post("/api/v1/pipeline/parse-text",
                             json={"text": B4_TEXT})
        assert r.status_code == 200
        d = r.json()
        assert d["audit"] is not None
        assert d["audit"]["summary"]["audit_score"] < 70.0

    @pytest.mark.asyncio
    async def test_audit_does_not_block_event_loop(self):
        """Run two parse-text calls concurrently — both must succeed."""
        import asyncio
        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app),
                               base_url="http://test") as c:
            results = await asyncio.gather(
                c.post("/api/v1/pipeline/parse-text", json={"text": B3_TEXT}),
                c.post("/api/v1/pipeline/parse-text", json={"text": B4_TEXT}),
            )
        for r in results:
            assert r.status_code == 200
            assert r.json()["audit"] is not None


# ══════════════════════════════════════════════════════════════════════════════
#  13. REGRESSION — ALL ORIGINAL TESTS STILL PASS (smoke check)
# ══════════════════════════════════════════════════════════════════════════════

class TestRegressionSmoke:
    """Spot-check that the original pipeline fields are unchanged."""

    def test_summary_still_has_8_key_fields(self, client):
        d = post_text(client, B3_TEXT)
        for f in ["consumer_no","billing_month","tariff_category",
                  "units_consumed","power_factor","mdi_kw",
                  "fuel_adjustment","total_amount"]:
            assert f in d["summary"], f"summary.{f} missing"

    def test_extraction_quality_still_present(self, client):
        d = post_text(client, B3_TEXT)
        assert "extraction" in d
        assert d["extraction"]["fields_total"] == 8

    def test_warnings_and_errors_still_lists(self, client):
        d = post_text(client, B3_TEXT)
        assert isinstance(d["warnings"], list)
        assert isinstance(d["errors"],   list)

    def test_issues_still_list_of_objects(self, client):
        d = post_text(client, B3_TEXT)
        for i in d["issues"]:
            assert "field"    in i
            assert "severity" in i
            assert "message"  in i

    def test_bill_detail_still_has_consumption_demand_charges(self, client):
        b = post_text(client, B3_TEXT)["bill"]
        assert "consumption" in b
        assert "demand"      in b
        assert "charges"     in b
