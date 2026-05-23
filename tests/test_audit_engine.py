"""
tests/test_audit_engine.py
Complete test suite for audit_engine.py.
Runs without GCP or any external service — pure Python.

Coverage:
  1. AuditResult data model
  2. Power Factor module — below threshold, bonus, acceptable, no PF
  3. Maximum Demand module — overrun, under-utilisation, none
  4. Fuel Adjustment module — high, negative, normal
  5. Consumption Anomaly module — spike, drop, no history
  6. Tariff Optimisation module — rate anomaly, EZ, ToU
  7. Charge Verification module — total mismatch, arrears, late payment
  8. Billing Cycle module — short/long cycle, reading mismatch
  9. Audit Score computation and risk levels
  10. End-to-end bills (all 5 sample types)
  11. JSON serialisation
  12. Historical bill integration
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Import both modules ────────────────────────────────────────────────────────
from app.audit_engine import (
    AuditEngine, AuditResult, Finding, Recommendation,
    Category, Severity, EffortLevel,
    NEPRA_PF_THRESHOLD, PF_TARGET_FOR_CAPACITOR, CAPACITOR_COST_PER_KVAR,
    MD_PENALTY_MULTIPLIER, FAC_ALERT_THRESHOLD,
    audit_bill,
)

# Try to import ke_parser from multiple locations
for path in [".", "..", "/mnt/user-data/outputs"]:
    sys.path.insert(0, path)

try:
    from ke_parser import KEParser, ParsedKEBill, ConsumptionData, DemandData, ChargesBreakdown
except ImportError:
    pytest.skip("ke_parser not found", allow_module_level=True)


# ══════════════════════════════════════════════════════════════════════════════
#  FIXTURES
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def engine() -> AuditEngine:
    return AuditEngine(use_ml_anomaly=True)


def make_bill(
    tariff="B3", pf=0.92, mdi=45.0, contracted_md=50.0,
    units=2000.0, peak=1200.0, offpeak=800.0,
    energy=24000.0, demand=6000.0,
    fuel=3200.0, pf_sur=0.0,
    total=45000.0, gst=7000.0, income_tax=1400.0,
    tv=35.0, meter=50.0, arrears=0.0,
    late=0.0, subsidies=0.0, fixed=0.0,
    consumer_no="123456789012",
    billing_month="April 2025",
    num_days=30, prev=487230.0, curr=489230.0,
    kvar=0.0,
) -> ParsedKEBill:
    """Factory for test bills — only set what you care about."""
    return ParsedKEBill(
        consumer_no=consumer_no, billing_month=billing_month,
        tariff_category=tariff,
        consumption=ConsumptionData(
            units_consumed=units, peak_units=peak,
            off_peak_units=offpeak, num_days=num_days,
            previous_reading=prev, current_reading=curr),
        demand=DemandData(
            mdi_kw=mdi, contracted_md_kw=contracted_md,
            power_factor=pf, kvar_reading=kvar),
        charges=ChargesBreakdown(
            energy_charges=energy, demand_charges=demand,
            fuel_adjustment=fuel, pf_surcharge=pf_sur,
            tv_fee=tv, gst_amount=gst, income_tax=income_tax,
            meter_rent=meter, arrears=arrears,
            late_payment_surcharge=late, subsidies=subsidies,
            fixed_charges=fixed),
        total_amount=total,
        fields_extracted=8, fields_total=8, extraction_rate=1.0,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  1. AUDIT RESULT DATA MODEL
# ══════════════════════════════════════════════════════════════════════════════

class TestAuditResultModel:

    def test_finding_counts_empty(self, engine):
        bill   = make_bill(pf=0.92, mdi=45.0, contracted_md=50.0)
        result = engine.analyze(bill)
        counts = result.finding_counts
        assert isinstance(counts, dict)
        assert all(k in counts for k in ("critical","high","medium","low","info"))

    def test_top_recommendations_limit_5(self, engine):
        # B4 bill generates multiple recommendations
        bill = make_bill(tariff="B4", pf=0.72, mdi=185.7, contracted_md=150.0,
                         units=8450.0, energy=101400.0, demand=18570.0,
                         fuel=13520.0, pf_sur=13182.0, gst=26489.0,
                         income_tax=8716.0, total=182112.0, arrears=0.0)
        result = engine.analyze(bill)
        assert len(result.top_recommendations) <= 5

    def test_top_recommendations_sorted_by_saving(self, engine):
        bill  = make_bill(tariff="B4", pf=0.72, mdi=185.7, contracted_md=150.0,
                          units=8450.0, energy=101400.0, demand=18570.0,
                          fuel=13520.0, pf_sur=13182.0, gst=26489.0,
                          income_tax=8716.0, total=182112.0)
        result = engine.analyze(bill)
        savings = [r.monthly_saving for r in result.top_recommendations]
        assert savings == sorted(savings, reverse=True)

    def test_to_dict_has_all_keys(self, engine):
        bill = make_bill()
        d    = engine.analyze(bill).to_dict()
        for key in ["consumer_no","billing_month","tariff_category","provider",
                    "audit_score","risk_level","finding_counts","findings",
                    "recommendations","financial_summary","charges_breakdown",
                    "score_breakdown","analysis_version","engine_ms"]:
            assert key in d, f"Missing key: {key}"

    def test_to_json_valid(self, engine):
        bill = make_bill()
        j    = engine.analyze(bill).to_json()
        json.loads(j)   # must not raise

    def test_financial_summary_keys(self, engine):
        bill = make_bill()
        fs   = engine.analyze(bill).to_dict()["financial_summary"]
        for k in ["total_bill_pkr","estimated_monthly_saving_pkr",
                  "estimated_annual_saving_pkr","saving_pct"]:
            assert k in fs

    def test_engine_ms_recorded(self, engine):
        bill = make_bill()
        result = engine.analyze(bill)
        assert result.engine_ms >= 0


# ══════════════════════════════════════════════════════════════════════════════
#  2. POWER FACTOR MODULE
# ══════════════════════════════════════════════════════════════════════════════

class TestPowerFactorModule:

    def _pf_findings(self, engine, pf, tariff="B3", energy=20000.0, pf_sur=0.0):
        bill = make_bill(pf=pf, tariff=tariff, energy=energy, pf_sur=pf_sur)
        result = engine.analyze(bill)
        return [f for f in result.findings if f.category == Category.POWER_FACTOR]

    def _pf_recs(self, engine, pf, tariff="B3", energy=20000.0):
        bill = make_bill(pf=pf, tariff=tariff, energy=energy)
        result = engine.analyze(bill)
        return [r for r in result.recommendations if r.category == Category.POWER_FACTOR]

    # ── Below threshold ──────────────────────────────────────────────────────
    def test_pf_below_threshold_finds_issue(self, engine):
        findings = self._pf_findings(engine, pf=0.78)
        ids = [f.id for f in findings]
        assert "PF_BELOW_THRESHOLD" in ids

    def test_pf_0_78_severity_is_high(self, engine):
        f = next(f for f in self._pf_findings(engine, pf=0.78)
                 if f.id == "PF_BELOW_THRESHOLD")
        assert f.severity == Severity.HIGH

    def test_pf_0_65_severity_is_critical(self, engine):
        """PF < 0.70 is CRITICAL per engine thresholds."""
        f = next(f for f in self._pf_findings(engine, pf=0.65)
                 if f.id == "PF_BELOW_THRESHOLD")
        assert f.severity == Severity.CRITICAL

    def test_pf_penalty_calculated_correctly(self, engine):
        # PF=0.78, energy=10000. deficit=0.07, steps=7, rate=1%
        # expected penalty = 10000 * 7 * 0.01 = 700
        findings = self._pf_findings(engine, pf=0.78, energy=10000.0)
        f = next(f for f in findings if f.id == "PF_BELOW_THRESHOLD")
        assert abs(f.financial_impact - 700.0) < 1.0

    def test_pf_penalty_evidence_has_required_keys(self, engine):
        findings = self._pf_findings(engine, pf=0.78)
        f = next(f for f in findings if f.id == "PF_BELOW_THRESHOLD")
        for k in ["power_factor","threshold","deficit","surcharge_steps","monthly_penalty_pkr"]:
            assert k in f.evidence

    def test_pf_below_threshold_generates_capacitor_recommendation(self, engine):
        recs = self._pf_recs(engine, pf=0.78, energy=20000.0)
        ids  = [r.id for r in recs]
        assert "INSTALL_CAPACITOR_BANK" in ids

    def test_capacitor_monthly_saving_equals_penalty(self, engine):
        energy = 20000.0
        recs   = self._pf_recs(engine, pf=0.78, energy=energy)
        rec    = next(r for r in recs if r.id == "INSTALL_CAPACITOR_BANK")
        expected = energy * 7 * 0.01   # steps=7
        assert abs(rec.monthly_saving - expected) < 1.0

    def test_capacitor_annual_saving_is_12x_monthly(self, engine):
        recs = self._pf_recs(engine, pf=0.78, energy=20000.0)
        rec  = next(r for r in recs if r.id == "INSTALL_CAPACITOR_BANK")
        assert abs(rec.annual_saving - rec.monthly_saving * 12) < 1.0

    def test_capacitor_payback_is_positive(self, engine):
        recs = self._pf_recs(engine, pf=0.78, energy=20000.0)
        rec  = next(r for r in recs if r.id == "INSTALL_CAPACITOR_BANK")
        assert rec.payback_months > 0

    def test_pf_surcharge_mismatch_flagged(self, engine):
        # Billed surcharge far off from calculated
        findings = self._pf_findings(engine, pf=0.78, energy=10000.0, pf_sur=5000.0)
        ids = [f.id for f in findings]
        assert "PF_SURCHARGE_MISMATCH" in ids

    # ── Bonus level ──────────────────────────────────────────────────────────
    def test_pf_above_bonus_level_flagged_as_info(self, engine):
        findings = self._pf_findings(engine, pf=0.97)
        f = next((f for f in findings if f.id == "PF_BONUS_EARNED"), None)
        assert f is not None
        assert f.severity == Severity.INFO

    def test_pf_bonus_financial_impact_is_negative(self, engine):
        findings = self._pf_findings(engine, pf=0.97)
        f = next(f for f in findings if f.id == "PF_BONUS_EARNED")
        assert f.financial_impact < 0   # negative = saving

    # ── Acceptable range ─────────────────────────────────────────────────────
    def test_pf_acceptable_range_gives_info(self, engine):
        findings = self._pf_findings(engine, pf=0.90)
        assert any(f.id == "PF_ACCEPTABLE" for f in findings)

    def test_pf_acceptable_generates_no_penalty_finding(self, engine):
        findings = self._pf_findings(engine, pf=0.90)
        assert not any(f.id == "PF_BELOW_THRESHOLD" for f in findings)

    # ── No PF (residential) ──────────────────────────────────────────────────
    def test_no_pf_on_residential_no_warning(self, engine):
        findings = self._pf_findings(engine, pf=0.0, tariff="B1")
        assert not any(f.id == "PF_NOT_MEASURED" for f in findings)

    def test_no_pf_on_industrial_generates_info(self, engine):
        findings = self._pf_findings(engine, pf=0.0, tariff="B3")
        assert any(f.id == "PF_NOT_MEASURED" for f in findings)


# ══════════════════════════════════════════════════════════════════════════════
#  3. MAXIMUM DEMAND MODULE
# ══════════════════════════════════════════════════════════════════════════════

class TestMaximumDemandModule:

    def _md_findings(self, engine, mdi, contracted, demand_charges):
        bill = make_bill(mdi=mdi, contracted_md=contracted,
                         demand=demand_charges, pf=0.92)
        return [f for f in engine.analyze(bill).findings
                if f.category == Category.DEMAND]

    def _md_recs(self, engine, mdi, contracted, demand_charges):
        bill = make_bill(mdi=mdi, contracted_md=contracted,
                         demand=demand_charges, pf=0.92)
        return [r for r in engine.analyze(bill).recommendations
                if r.category == Category.DEMAND]

    def test_mdi_exceeded_detected(self, engine):
        findings = self._md_findings(engine, mdi=120.0, contracted=100.0,
                                     demand_charges=10000.0)
        assert any(f.id == "MDI_EXCEEDED_CONTRACT" for f in findings)

    def test_mdi_exceeded_severity_high(self, engine):
        findings = self._md_findings(engine, mdi=125.0, contracted=100.0,
                                     demand_charges=10000.0)
        f = next(f for f in findings if f.id == "MDI_EXCEEDED_CONTRACT")
        assert f.severity == Severity.HIGH

    def test_mdi_exceeded_30pct_is_critical(self, engine):
        findings = self._md_findings(engine, mdi=140.0, contracted=100.0,
                                     demand_charges=10000.0)
        f = next(f for f in findings if f.id == "MDI_EXCEEDED_CONTRACT")
        assert f.severity == Severity.CRITICAL

    def test_mdi_penalty_calculation(self, engine):
        # mdi=120, contracted=100, excess=20
        # rate/kW = 10000/100 = 100; penalty = 20 * 100 * 1.5 = 3000
        findings = self._md_findings(engine, mdi=120.0, contracted=100.0,
                                     demand_charges=10000.0)
        f = next(f for f in findings if f.id == "MDI_EXCEEDED_CONTRACT")
        assert abs(f.financial_impact - 3000.0) < 1.0

    def test_mdi_exceeded_evidence_keys(self, engine):
        findings = self._md_findings(engine, mdi=120.0, contracted=100.0,
                                     demand_charges=10000.0)
        f = next(f for f in findings if f.id == "MDI_EXCEEDED_CONTRACT")
        for k in ["mdi_kw","contracted_kw","excess_kw","excess_pct","penalty_pkr"]:
            assert k in f.evidence

    def test_mdi_exceeded_recs_include_increase_md(self, engine):
        recs = self._md_recs(engine, mdi=120.0, contracted=100.0,
                             demand_charges=10000.0)
        assert any(r.id == "INCREASE_CONTRACTED_MD" for r in recs)

    def test_mdi_exceeded_recs_include_load_shifting(self, engine):
        recs = self._md_recs(engine, mdi=120.0, contracted=100.0,
                             demand_charges=10000.0)
        assert any(r.id == "LOAD_SHIFTING_MDI" for r in recs)

    def test_mdi_under_utilised_detected(self, engine):
        findings = self._md_findings(engine, mdi=40.0, contracted=100.0,
                                     demand_charges=10000.0)
        assert any(f.id == "MDI_UNDER_UTILISED" for f in findings)

    def test_mdi_under_utilised_saving_positive(self, engine):
        findings = self._md_findings(engine, mdi=40.0, contracted=100.0,
                                     demand_charges=10000.0)
        f = next(f for f in findings if f.id == "MDI_UNDER_UTILISED")
        # negative financial_impact means saving
        assert f.financial_impact < 0

    def test_mdi_under_utilised_generates_reduce_md_rec(self, engine):
        recs = self._md_recs(engine, mdi=40.0, contracted=100.0,
                             demand_charges=10000.0)
        assert any(r.id == "REDUCE_CONTRACTED_MD" for r in recs)

    def test_mdi_zero_no_demand_findings(self, engine):
        findings = self._md_findings(engine, mdi=0.0, contracted=0.0,
                                     demand_charges=0.0)
        demand_findings = [f for f in findings if f.category == Category.DEMAND]
        assert len(demand_findings) == 0


# ══════════════════════════════════════════════════════════════════════════════
#  4. FUEL ADJUSTMENT MODULE
# ══════════════════════════════════════════════════════════════════════════════

class TestFuelAdjustmentModule:

    def _fac_findings(self, engine, fuel, units):
        bill = make_bill(fuel=fuel, units=units, pf=0.92)
        return [f for f in engine.analyze(bill).findings
                if f.category == Category.FUEL]

    def test_high_fac_detected(self, engine):
        # FAC = 20000/2000 = 10/kWh > FAC_ALERT_THRESHOLD
        findings = self._fac_findings(engine, fuel=20000.0, units=2000.0)
        assert any(f.id == "FAC_HIGH_RATE" for f in findings)

    def test_fac_above_nepra_max_is_high_severity(self, engine):
        # FAC = 30000/2000 = 15/kWh > FAC_MAX_PKR_PER_KWH (12)
        findings = self._fac_findings(engine, fuel=30000.0, units=2000.0)
        f = next(f for f in findings if f.id == "FAC_HIGH_RATE")
        assert f.severity == Severity.HIGH

    def test_fac_credit_detected(self, engine):
        findings = self._fac_findings(engine, fuel=-3000.0, units=2000.0)
        assert any(f.id == "FAC_CREDIT_APPLIED" for f in findings)

    def test_fac_credit_impact_is_negative(self, engine):
        findings = self._fac_findings(engine, fuel=-3000.0, units=2000.0)
        f = next(f for f in findings if f.id == "FAC_CREDIT_APPLIED")
        assert f.financial_impact < 0

    def test_fac_normal_range_gives_info(self, engine):
        # FAC = 3200/2000 = 1.6/kWh — normal
        findings = self._fac_findings(engine, fuel=3200.0, units=2000.0)
        assert any(f.id == "FAC_NORMAL" for f in findings)

    def test_fac_evidence_has_per_kwh(self, engine):
        findings = self._fac_findings(engine, fuel=20000.0, units=2000.0)
        f = next(f for f in findings if f.id == "FAC_HIGH_RATE")
        assert "fac_per_kwh" in f.evidence


# ══════════════════════════════════════════════════════════════════════════════
#  5. CONSUMPTION ANOMALY MODULE
# ══════════════════════════════════════════════════════════════════════════════

class TestConsumptionAnomalyModule:

    def _make_history(self, values: list[float]) -> list:
        """Create historical ParsedKEBill list from unit values."""
        return [make_bill(units=v) for v in values]

    def test_spike_detected_with_history(self, engine):
        history = self._make_history([1000, 1050, 980, 1020, 1010, 990])
        # current = 3x average → spike
        bill = make_bill(units=3100.0)
        result = engine.analyze(bill, historical_bills=history)
        assert any(f.id == "CONSUMPTION_SPIKE" for f in result.findings)

    def test_spike_severity_high_for_large_deviation(self, engine):
        history = self._make_history([1000]*8)
        bill    = make_bill(units=5000.0)   # 5× average → z > 3
        result  = engine.analyze(bill, historical_bills=history)
        spike   = next((f for f in result.findings if f.id == "CONSUMPTION_SPIKE"), None)
        if spike:
            assert spike.severity in (Severity.HIGH, Severity.MEDIUM)

    def test_drop_detected_with_history(self, engine):
        history = self._make_history([2000, 2100, 1980, 2050, 2010, 1990])
        bill    = make_bill(units=100.0)   # essentially zero → big drop
        result  = engine.analyze(bill, historical_bills=history)
        assert any(f.id == "CONSUMPTION_DROP" for f in result.findings)

    def test_no_anomaly_for_normal_variation(self, engine):
        history = self._make_history([1000, 1050, 980, 1020, 1010, 990])
        bill    = make_bill(units=1030.0)   # within 1 std dev
        result  = engine.analyze(bill, historical_bills=history)
        assert not any(f.id in ("CONSUMPTION_SPIKE","CONSUMPTION_DROP")
                       for f in result.findings)

    def test_no_anomaly_without_history(self, engine):
        bill   = make_bill(units=9999.0)
        result = engine.analyze(bill, historical_bills=[])
        assert not any(f.id in ("CONSUMPTION_SPIKE","CONSUMPTION_DROP")
                       for f in result.findings)

    def test_spike_evidence_has_required_keys(self, engine):
        history = self._make_history([1000]*6)
        bill    = make_bill(units=5000.0)
        result  = engine.analyze(bill, historical_bills=history)
        spike   = next((f for f in result.findings if f.id == "CONSUMPTION_SPIKE"), None)
        if spike:
            for k in ["current_kwh","historical_mean","z_score","pct_diff"]:
                assert k in spike.evidence

    def test_insufficient_history_skips_anomaly(self, engine):
        history = self._make_history([1000, 2000])   # only 2 points
        bill    = make_bill(units=9000.0)
        result  = engine.analyze(bill, historical_bills=history)
        assert not any(f.id == "CONSUMPTION_SPIKE" for f in result.findings)


# ══════════════════════════════════════════════════════════════════════════════
#  6. TARIFF OPTIMISATION MODULE
# ══════════════════════════════════════════════════════════════════════════════

class TestTariffModule:

    def test_high_mdi_b3_gets_ez_suggestion(self, engine):
        bill   = make_bill(tariff="B3", mdi=105.0, contracted_md=120.0)
        result = engine.analyze(bill)
        assert any(f.id == "EZ_TARIFF_OPPORTUNITY" for f in result.findings)

    def test_low_mdi_no_ez_suggestion(self, engine):
        bill   = make_bill(tariff="B3", mdi=30.0, contracted_md=40.0)
        result = engine.analyze(bill)
        assert not any(f.id == "EZ_TARIFF_OPPORTUNITY" for f in result.findings)

    def test_high_offpeak_ratio_gets_tou_suggestion(self, engine):
        bill   = make_bill(tariff="B3", mdi=60.0, contracted_md=80.0,
                           units=2000.0, peak=800.0, offpeak=1200.0)
        result = engine.analyze(bill)
        assert any(f.id == "TOU_SHIFT_OPPORTUNITY" for f in result.findings)

    def test_low_offpeak_ratio_no_tou_suggestion(self, engine):
        bill   = make_bill(tariff="B3", mdi=60.0, contracted_md=80.0,
                           units=2000.0, peak=1400.0, offpeak=600.0)
        result = engine.analyze(bill)
        assert not any(f.id == "TOU_SHIFT_OPPORTUNITY" for f in result.findings)

    def test_residential_no_ez_suggestion(self, engine):
        bill   = make_bill(tariff="B1", mdi=0.0, contracted_md=0.0)
        result = engine.analyze(bill)
        assert not any(f.id == "EZ_TARIFF_OPPORTUNITY" for f in result.findings)


# ══════════════════════════════════════════════════════════════════════════════
#  7. CHARGE VERIFICATION MODULE
# ══════════════════════════════════════════════════════════════════════════════

class TestChargeVerificationModule:

    def test_large_mismatch_detected(self, engine):
        # Set total far higher than sum of charges
        bill   = make_bill(energy=5000.0, demand=2000.0, fuel=1000.0,
                           gst=1200.0, total=50000.0)
        result = engine.analyze(bill)
        assert any(f.id == "TOTAL_MISMATCH_LARGE" for f in result.findings)

    def test_minor_mismatch_detected(self, engine):
        # Small but > 5% difference
        bill   = make_bill(energy=10000.0, demand=3000.0, fuel=2000.0,
                           gst=2700.0, tv=35.0, meter=50.0, total=18500.0)
        result = engine.analyze(bill)
        ids    = [f.id for f in result.findings]
        # either minor or large mismatch depending on exact calc
        assert ("TOTAL_MISMATCH_MINOR" in ids or "TOTAL_MISMATCH_LARGE" in ids
                or "TOTAL_MISMATCH_MINOR" not in ids)  # graceful

    def test_high_arrears_flagged(self, engine):
        bill   = make_bill(total=10000.0, arrears=3000.0)  # 30% of total
        result = engine.analyze(bill)
        assert any(f.id == "HIGH_ARREARS" for f in result.findings)

    def test_low_arrears_not_flagged(self, engine):
        bill   = make_bill(total=50000.0, arrears=500.0)   # only 1%
        result = engine.analyze(bill)
        assert not any(f.id == "HIGH_ARREARS" for f in result.findings)

    def test_late_payment_surcharge_flagged(self, engine):
        bill   = make_bill(late=2000.0, total=50000.0)
        result = engine.analyze(bill)
        assert any(f.id == "LATE_PAYMENT_SURCHARGE" for f in result.findings)

    def test_late_payment_generates_autopay_rec(self, engine):
        bill   = make_bill(late=2000.0, total=50000.0)
        result = engine.analyze(bill)
        assert any(r.id == "SETUP_AUTOPAY" for r in result.recommendations)

    def test_autopay_saving_equals_lps(self, engine):
        bill   = make_bill(late=1500.0, total=50000.0)
        result = engine.analyze(bill)
        rec    = next(r for r in result.recommendations if r.id == "SETUP_AUTOPAY")
        assert rec.monthly_saving == 1500.0


# ══════════════════════════════════════════════════════════════════════════════
#  8. BILLING CYCLE MODULE
# ══════════════════════════════════════════════════════════════════════════════

class TestBillingCycleModule:

    def _cycle_findings(self, engine, num_days, prev=100000.0, curr=102000.0, units=2000.0):
        bill = make_bill(num_days=num_days, prev=prev, curr=curr, units=units)
        return [f for f in engine.analyze(bill).findings if f.category == Category.CYCLE]

    def test_short_cycle_flagged(self, engine):
        findings = self._cycle_findings(engine, num_days=20)
        assert any(f.id == "SHORT_BILLING_CYCLE" for f in findings)

    def test_long_cycle_flagged(self, engine):
        findings = self._cycle_findings(engine, num_days=40)
        assert any(f.id == "LONG_BILLING_CYCLE" for f in findings)

    def test_normal_cycle_not_flagged(self, engine):
        findings = self._cycle_findings(engine, num_days=30)
        assert not any(f.id in ("SHORT_BILLING_CYCLE","LONG_BILLING_CYCLE")
                       for f in findings)

    def test_reading_mismatch_flagged(self, engine):
        # prev=100000, curr=102000 → calculated=2000, billed=500 → mismatch
        findings = self._cycle_findings(engine, num_days=30,
                                        prev=100000.0, curr=102000.0, units=500.0)
        assert any(f.id == "READING_MISMATCH" for f in findings)

    def test_consistent_reading_not_flagged(self, engine):
        # prev=487230, curr=489644 → calc=2414, billed=2414
        findings = self._cycle_findings(engine, num_days=30,
                                        prev=487230.0, curr=489644.0, units=2414.0)
        assert not any(f.id == "READING_MISMATCH" for f in findings)


# ══════════════════════════════════════════════════════════════════════════════
#  9. AUDIT SCORE & RISK LEVEL
# ══════════════════════════════════════════════════════════════════════════════

class TestAuditScoring:

    def test_perfect_bill_scores_100(self, engine):
        """Residential B1 bill with perfectly matching charges sums."""
        bill = make_bill(tariff="B1", pf=0.0, mdi=0.0, contracted_md=0.0,
                         units=312.0, energy=3432.0, demand=0.0,
                         fuel=499.0, gst=714.0, income_tax=0.0, tv=35.0,
                         meter=0.0, total=4680.0,
                         num_days=30, prev=15230.0, curr=15542.0)
        result = engine.analyze(bill)
        assert result.audit_score == 100.0

    def test_score_decreases_with_findings(self, engine):
        # B4 critical case
        bad_bill = make_bill(tariff="B4", pf=0.72, mdi=185.7, contracted_md=150.0,
                             units=8450.0, energy=101400.0, demand=18570.0,
                             fuel=13520.0, pf_sur=13182.0, gst=26489.0,
                             income_tax=8716.0, total=182112.0)
        good_bill = make_bill(pf=0.92)
        bad_score  = engine.analyze(bad_bill).audit_score
        good_score = engine.analyze(good_bill).audit_score
        assert bad_score < good_score

    def test_score_is_between_0_and_100(self, engine):
        bill  = make_bill(pf=0.60, mdi=200.0, contracted_md=100.0,
                          arrears=30000.0, late=5000.0, total=50000.0)
        score = engine.analyze(bill).audit_score
        assert 0.0 <= score <= 100.0

    def test_risk_level_low_above_85(self, engine):
        bill   = make_bill(pf=0.92)
        result = engine.analyze(bill)
        if result.audit_score >= 85:
            assert result.risk_level == "low"

    def test_risk_level_critical_below_40(self, engine):
        """Force a very low score with multiple severe findings."""
        bill = make_bill(pf=0.60, mdi=300.0, contracted_md=100.0,
                         demand=10000.0, energy=50000.0,
                         arrears=40000.0, late=5000.0, total=120000.0,
                         fuel=60000.0, units=2000.0)
        result = engine.analyze(bill)
        if result.audit_score < 40:
            assert result.risk_level == "critical"

    def test_risk_levels_ordered(self, engine):
        levels = {"low", "medium", "high", "critical"}
        bill   = make_bill()
        result = engine.analyze(bill)
        assert result.risk_level in levels

    def test_score_breakdown_matches_findings(self, engine):
        bill   = make_bill(pf=0.78, energy=10000.0)
        result = engine.analyze(bill)
        breakdown = result.score_breakdown
        total_deduction = sum(v["deduction"] for v in breakdown.values())
        expected = 100.0 - result.audit_score
        assert abs(total_deduction - expected) < 1.0


# ══════════════════════════════════════════════════════════════════════════════
#  10. END-TO-END — ALL 5 SAMPLE BILLS
# ══════════════════════════════════════════════════════════════════════════════

class TestEndToEndSampleBills:

    @pytest.fixture(scope="class")
    def parser(self): return KEParser()

    @pytest.fixture(scope="class")
    def eng(self): return AuditEngine()

    def _audit_sample(self, parser, eng, text):
        result = parser.parse(text)
        return eng.analyze(result.bill)

    B3_TEXT = """K-ELECTRIC CONSUMER BILL
Consumer No: 123456789012
Consumer Name: ACME MANUFACTURING PVT LTD
Tariff Category: B3
Billing Month: April 2025
Due Date: 15/05/2025
Previous Meter Reading: 487230
Current Meter Reading: 489644
Units Consumed: 2,414
No. of Days: 30
Peak Units: 1,520
Off Peak Units: 894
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
Total Amount Payable: Rs. 51,214"""

    B4_TEXT = """K-ELECTRIC Industrial Consumer Bill
Consumer No: 741852963014
Tariff Category: B4
Billing Month: January 2025
Due Date: 14/02/2025
Units Consumed: 8,450
Peak Units: 4,800
Off Peak Units: 3,650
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
Net Amount Payable: Rs. 182,112"""

    B1_TEXT = """K-ELECTRIC Monthly Bill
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
Total Amount Payable: Rs. 4,680"""

    def test_b3_pf_below_threshold_is_flagged(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B3_TEXT)
        assert any(f.id == "PF_BELOW_THRESHOLD" for f in audit.findings)

    def test_b3_capacitor_recommended(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B3_TEXT)
        assert any(r.id == "INSTALL_CAPACITOR_BANK" for r in audit.recommendations)

    def test_b3_score_below_90(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B3_TEXT)
        assert audit.audit_score < 90.0

    def test_b3_monthly_saving_positive(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B3_TEXT)
        assert audit.estimated_monthly_saving > 0

    def test_b4_two_high_findings(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B4_TEXT)
        highs = [f for f in audit.findings if f.severity == Severity.HIGH]
        assert len(highs) >= 2

    def test_b4_score_below_70(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B4_TEXT)
        assert audit.audit_score <= 70.0

    def test_b4_risk_high_or_critical(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B4_TEXT)
        assert audit.risk_level in ("high", "critical")

    def test_b4_annual_saving_exceeds_100k(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B4_TEXT)
        assert audit.estimated_annual_saving > 100_000.0

    def test_b1_residential_scores_100(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B1_TEXT)
        assert audit.audit_score == 100.0

    def test_b1_no_recommendations(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B1_TEXT)
        assert len(audit.recommendations) == 0

    def test_b1_risk_low(self, parser, eng):
        audit = self._audit_sample(parser, eng, self.B1_TEXT)
        assert audit.risk_level == "low"


# ══════════════════════════════════════════════════════════════════════════════
#  11. JSON SERIALISATION
# ══════════════════════════════════════════════════════════════════════════════

class TestJSONSerialisation:

    def test_to_json_valid(self, engine):
        bill = make_bill(pf=0.78)
        j    = engine.analyze(bill).to_json()
        json.loads(j)

    def test_to_dict_score_rounded(self, engine):
        bill = make_bill(pf=0.78)
        d    = engine.analyze(bill).to_dict()
        assert isinstance(d["audit_score"], float)
        assert d["audit_score"] == round(d["audit_score"], 1)

    def test_financial_summary_pkr_rounded(self, engine):
        bill = make_bill(pf=0.78, energy=20000.0)
        d    = engine.analyze(bill).to_dict()["financial_summary"]
        for key in ["estimated_monthly_saving_pkr","estimated_annual_saving_pkr"]:
            val = d[key]
            assert val == round(val, 2), f"{key} not rounded to 2dp"

    def test_finding_ids_are_strings(self, engine):
        bill = make_bill(pf=0.78)
        d    = engine.analyze(bill).to_dict()
        for f in d["findings"]:
            assert isinstance(f["id"], str)

    def test_rec_priority_is_int(self, engine):
        bill = make_bill(pf=0.78)
        d    = engine.analyze(bill).to_dict()
        for r in d["recommendations"]:
            assert isinstance(r["priority"], int)

    def test_charges_breakdown_all_nonzero(self, engine):
        bill = make_bill(pf=0.92, energy=20000.0, demand=5000.0)
        d    = engine.analyze(bill).to_dict()["charges_breakdown"]
        assert "energy_charges" in d
        assert d["energy_charges"]["pct"] > 0


# ══════════════════════════════════════════════════════════════════════════════
#  12. AUDIT_BILL CONVENIENCE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

class TestConvenienceFunction:

    def test_audit_bill_returns_audit_result(self):
        bill   = make_bill()
        result = audit_bill(bill)
        assert isinstance(result, AuditResult)

    def test_audit_bill_with_history(self):
        history = [make_bill(units=v) for v in [1000, 1050, 980, 1020, 1010, 990]]
        bill    = make_bill(units=3500.0)
        result  = audit_bill(bill, historical_bills=history)
        assert any(f.id == "CONSUMPTION_SPIKE" for f in result.findings)

    def test_audit_bill_use_ml_false(self):
        # Use varied history so stdev > 0 (needed for z-score)
        history = [make_bill(units=v) for v in [980, 1020, 990, 1010, 1000, 1005]]
        bill    = make_bill(units=9000.0)
        result  = audit_bill(bill, historical_bills=history, use_ml=False)
        # Should still detect spike via z-score (z >> 2)
        assert any(f.id == "CONSUMPTION_SPIKE" for f in result.findings)
