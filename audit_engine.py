"""
audit_engine.py — IntelliAuditor Audit Engine v2.0
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Standalone, zero external dependencies beyond numpy/scikit-learn (optional).
Accepts a ParsedKEBill from ke_parser.py and returns a complete AuditResult.

Analysis modules (run in sequence):
  1. Power Factor          — NEPRA 0.85 threshold, penalty calc, kVAR sizing
  2. Maximum Demand (MDI)  — KE 1.5× overrun penalty, under-utilisation
  3. Fuel Adjustment       — per-kWh rate vs NEPRA quarterly range
  4. Consumption Anomaly   — z-score + IsolationForest vs historical baseline
  5. Tariff Optimisation   — wrong category, ToU opportunities, EZ zone
  6. Charge Verification   — cross-check line items vs stated total
  7. Billing Cycle         — abnormal day-count, reading consistency

Scoring:
  100 = perfect bill, no issues
  Each finding deducts points by severity:
    critical  −30   high  −18   medium  −8   low  −3

Usage:
    from ke_parser import KEParser
    from audit_engine import AuditEngine

    result = parser.parse(raw_text)
    audit  = AuditEngine().analyze(result.bill)
    print(audit.to_json())

    # With 12-month history for anomaly detection:
    audit = AuditEngine().analyze(result.bill, historical_bills=[b1, b2, ...])

CLI:
    python audit_engine.py                    # run 5 sample bills
    python audit_engine.py --demo B4          # show full output for B4 case
    python audit_engine.py --json path/bill   # parse + audit a .json file
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS  (NEPRA regulations + KE tariff schedule — update quarterly)
# ══════════════════════════════════════════════════════════════════════════════

# Power factor
NEPRA_PF_THRESHOLD      = 0.85    # below this → surcharge
NEPRA_PF_BONUS_LEVEL    = 0.95    # above this → bonus discount
PF_SURCHARGE_RATE       = 0.01    # 1% per 0.01 deficit × energy charges
PF_BONUS_RATE           = 0.01    # 1% per 0.01 surplus × energy charges
PF_TARGET_FOR_CAPACITOR = 0.97    # aim for this after capacitor installation
CAPACITOR_COST_PER_KVAR = 4_000   # PKR per kVAR (installed, approx)

# MDI / maximum demand
MD_PENALTY_MULTIPLIER   = 1.5     # KE bills excess MD at 1.5× demand rate
MD_UNDERUSE_THRESHOLD   = 0.85    # if MDI < 85% of contract → flag

# Fuel adjustment
FAC_MIN_PKR_PER_KWH     = 0.0
FAC_MAX_PKR_PER_KWH     = 12.0    # NEPRA quarterly max (approximate)
FAC_ALERT_THRESHOLD     = 1.60    # PKR/kWh — flag if above this

# Consumption anomaly (statistical)
Z_SCORE_WARN_THRESHOLD  = 2.0     # |z| > 2 → warning
Z_SCORE_CRIT_THRESHOLD  = 3.0     # |z| > 3 → critical

# Tariff categories that are MDI-billed (industrial/commercial)
MDI_TARIFF_CATEGORIES   = {"B2", "B3", "B4", "C1", "C2", "C3", "D", "EZ"}
RESIDENTIAL_CATEGORIES  = {"B1", "A1"}

# KE B3 indicative energy rate (PKR/kWh) — used for tariff cross-check
KE_TARIFF_RATES = {
    "B1": {"energy_rate": 11.00, "demand_rate":    0},
    "B2": {"energy_rate": 14.50, "demand_rate":  500},
    "B3": {"energy_rate": 12.00, "demand_rate":  600},
    "B4": {"energy_rate": 12.00, "demand_rate":  600},
    "C1": {"energy_rate": 15.00, "demand_rate":  700},
    "C2": {"energy_rate": 15.00, "demand_rate":  700},
    "C3": {"energy_rate": 15.00, "demand_rate":  700},
    "D":  {"energy_rate": 12.00, "demand_rate":  600},
    "EZ": {"energy_rate":  9.00, "demand_rate":  400},
}

# Audit score deductions per severity level
SEVERITY_DEDUCTIONS     = {"critical": 30, "high": 18, "medium": 8, "low": 3, "info": 0}


# ══════════════════════════════════════════════════════════════════════════════
#  DATA CLASSES
# ══════════════════════════════════════════════════════════════════════════════

class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH     = "high"
    MEDIUM   = "medium"
    LOW      = "low"
    INFO     = "info"


class Category(str, Enum):
    POWER_FACTOR   = "power_factor"
    DEMAND         = "maximum_demand"
    FUEL           = "fuel_adjustment"
    CONSUMPTION    = "consumption_anomaly"
    TARIFF         = "tariff"
    BILLING        = "billing_verification"
    CYCLE          = "billing_cycle"


class EffortLevel(str, Enum):
    LOW    = "low"     # < 1 week, no capital cost
    MEDIUM = "medium"  # weeks, moderate investment
    HIGH   = "high"    # months, significant capital


@dataclass
class Finding:
    """A single identified issue or observation on the bill."""
    id:               str               # unique identifier, e.g. "PF_BELOW_THRESHOLD"
    category:         Category
    severity:         Severity
    title:            str
    description:      str
    financial_impact: float = 0.0      # PKR/month — negative means saving
    evidence:         dict  = field(default_factory=dict)  # raw numbers behind the finding


@dataclass
class Recommendation:
    """An actionable recommendation tied to one or more findings."""
    id:              str
    title:           str
    description:     str
    monthly_saving:  float              # PKR/month
    annual_saving:   float              # PKR/year
    effort:          EffortLevel = EffortLevel.MEDIUM
    payback_months:  int | None  = None
    capex_pkr:       float       = 0.0  # estimated upfront cost
    category:        Category    = Category.POWER_FACTOR
    priority:        int         = 5    # 1 = highest

    @property
    def roi_months(self) -> int | None:
        """Simple ROI: months until capex is recovered from savings."""
        if self.capex_pkr > 0 and self.monthly_saving > 0:
            return math.ceil(self.capex_pkr / self.monthly_saving)
        return None


@dataclass
class AuditResult:
    """
    Complete audit output returned by AuditEngine.analyze().
    """
    # ── Identity ──────────────────────────────────────────────────────────
    consumer_no:     str | None
    billing_month:   str | None
    tariff_category: str | None
    provider:        str = "KE"

    # ── Scores ────────────────────────────────────────────────────────────
    audit_score:     float = 100.0   # 0–100
    risk_level:      str   = "low"   # low | medium | high | critical

    # ── Findings ──────────────────────────────────────────────────────────
    findings:        list[Finding]        = field(default_factory=list)
    recommendations: list[Recommendation] = field(default_factory=list)

    # ── Financial summary ─────────────────────────────────────────────────
    total_bill_pkr:          float = 0.0
    estimated_monthly_saving: float = 0.0   # PKR/month if all recs implemented
    estimated_annual_saving:  float = 0.0   # PKR/year
    saving_pct:               float = 0.0   # saving as % of total bill

    # ── Breakdowns ────────────────────────────────────────────────────────
    charges_breakdown: dict = field(default_factory=dict)   # each charge as % of total
    score_breakdown:   dict = field(default_factory=dict)   # deductions by category

    # ── Metadata ──────────────────────────────────────────────────────────
    analysis_version: str = "2.0"
    engine_ms:        int = 0

    @property
    def finding_counts(self) -> dict[str, int]:
        counts = {"critical": 0, "high": 0, "medium": 0, "low": 0, "info": 0}
        for f in self.findings:
            counts[f.severity.value] += 1
        return counts

    @property
    def top_recommendations(self) -> list[Recommendation]:
        """Top 5 recommendations sorted by monthly saving descending."""
        return sorted(self.recommendations,
                      key=lambda r: r.monthly_saving, reverse=True)[:5]

    def to_dict(self) -> dict:
        return {
            "consumer_no":              self.consumer_no,
            "billing_month":            self.billing_month,
            "tariff_category":          self.tariff_category,
            "provider":                 self.provider,
            "audit_score":              round(self.audit_score, 1),
            "risk_level":               self.risk_level,
            "finding_counts":           self.finding_counts,
            "findings": [
                {
                    "id":               f.id,
                    "category":         f.category.value,
                    "severity":         f.severity.value,
                    "title":            f.title,
                    "description":      f.description,
                    "financial_impact_pkr": round(f.financial_impact, 2),
                    "evidence":         f.evidence,
                }
                for f in self.findings
            ],
            "recommendations": [
                {
                    "id":               r.id,
                    "priority":         r.priority,
                    "title":            r.title,
                    "description":      r.description,
                    "monthly_saving_pkr": round(r.monthly_saving, 2),
                    "annual_saving_pkr":  round(r.annual_saving, 2),
                    "effort":           r.effort.value,
                    "payback_months":   r.payback_months,
                    "capex_pkr":        round(r.capex_pkr, 2),
                    "category":         r.category.value,
                }
                for r in self.recommendations
            ],
            "financial_summary": {
                "total_bill_pkr":              round(self.total_bill_pkr, 2),
                "estimated_monthly_saving_pkr": round(self.estimated_monthly_saving, 2),
                "estimated_annual_saving_pkr":  round(self.estimated_annual_saving, 2),
                "saving_pct":                   round(self.saving_pct, 1),
            },
            "charges_breakdown":  self.charges_breakdown,
            "score_breakdown":    self.score_breakdown,
            "analysis_version":   self.analysis_version,
            "engine_ms":          self.engine_ms,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


# ══════════════════════════════════════════════════════════════════════════════
#  AUDIT ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class AuditEngine:
    """
    Core analysis engine — orchestrates all 7 analysis modules.

    Usage:
        engine = AuditEngine()
        result = engine.analyze(parsed_bill)
        result = engine.analyze(parsed_bill, historical_bills=[b1, b2, ...])
    """

    def __init__(self, use_ml_anomaly: bool = True):
        """
        Parameters
        ----------
        use_ml_anomaly : bool
            Use scikit-learn IsolationForest for anomaly detection when
            enough historical data is available. Falls back to z-score
            if sklearn is not installed.
        """
        self.use_ml_anomaly = use_ml_anomaly

    # ── Public interface ───────────────────────────────────────────────────

    def analyze(
        self,
        bill,                               # ParsedKEBill from ke_parser
        historical_bills: list | None = None,  # list of ParsedKEBill
    ) -> AuditResult:
        """
        Run all analysis modules and return a complete AuditResult.

        Parameters
        ----------
        bill : ParsedKEBill
            Parsed bill from ke_parser.KEParser.parse(text).bill
        historical_bills : list[ParsedKEBill], optional
            Up to 24 months of previous bills for the same consumer.
            Required for statistical anomaly detection.
        """
        t0      = time.monotonic()
        history = historical_bills or []

        all_findings:        list[Finding]        = []
        all_recommendations: list[Recommendation] = []

        # ── Run all modules ──────────────────────────────────────────────
        modules = [
            self._module_power_factor,
            self._module_maximum_demand,
            self._module_fuel_adjustment,
            self._module_charge_verification,
            self._module_tariff_optimisation,
            self._module_billing_cycle,
        ]

        for module in modules:
            try:
                findings, recs = module(bill)
                all_findings.extend(findings)
                all_recommendations.extend(recs)
            except Exception as e:
                # Never let one module crash the whole audit
                all_findings.append(Finding(
                    id=f"ENGINE_ERROR_{module.__name__}",
                    category=Category.BILLING,
                    severity=Severity.INFO,
                    title="Analysis module error",
                    description=f"Module {module.__name__} encountered an error: {e}",
                ))

        # Statistical anomaly detection (needs history)
        if len(history) >= 3:
            try:
                stat_findings, stat_recs = self._module_consumption_anomaly(bill, history)
                all_findings.extend(stat_findings)
                all_recommendations.extend(stat_recs)
            except Exception:
                pass

        # ── Score & risk ─────────────────────────────────────────────────
        audit_score    = self._compute_score(all_findings)
        risk_level     = self._risk_level(audit_score)
        score_breakdown = self._score_breakdown(all_findings)

        # ── Financial summary ────────────────────────────────────────────
        monthly_saving = sum(r.monthly_saving for r in all_recommendations)
        annual_saving  = sum(r.annual_saving  for r in all_recommendations)
        saving_pct     = (
            monthly_saving / bill.total_amount * 100
            if bill.total_amount > 0 else 0.0
        )

        # ── Charges breakdown ────────────────────────────────────────────
        charges_breakdown = self._charges_breakdown(bill)

        # ── Sort recommendations by priority then saving ──────────────────
        all_recommendations.sort(key=lambda r: (r.priority, -r.monthly_saving))

        elapsed_ms = int((time.monotonic() - t0) * 1000)

        return AuditResult(
            consumer_no              = bill.consumer_no,
            billing_month            = bill.billing_month,
            tariff_category          = bill.tariff_category,
            audit_score              = round(audit_score, 1),
            risk_level               = risk_level,
            findings                 = all_findings,
            recommendations          = all_recommendations,
            total_bill_pkr           = bill.total_amount,
            estimated_monthly_saving = round(monthly_saving, 2),
            estimated_annual_saving  = round(annual_saving, 2),
            saving_pct               = round(saving_pct, 1),
            charges_breakdown        = charges_breakdown,
            score_breakdown          = score_breakdown,
            engine_ms                = elapsed_ms,
        )

    # ══════════════════════════════════════════════════════════════════════
    #  MODULE 1 — Power Factor
    # ══════════════════════════════════════════════════════════════════════

    def _module_power_factor(
        self, bill
    ) -> tuple[list[Finding], list[Recommendation]]:
        findings: list[Finding]        = []
        recs:     list[Recommendation] = []

        pf = bill.demand.power_factor
        if pf <= 0:
            # Residential tariffs legitimately have no PF measurement
            if bill.tariff_category not in RESIDENTIAL_CATEGORIES:
                findings.append(Finding(
                    id       = "PF_NOT_MEASURED",
                    category = Category.POWER_FACTOR,
                    severity = Severity.INFO,
                    title    = "Power factor not recorded",
                    description = (
                        "Power factor was not found on this bill. "
                        "For industrial/commercial consumers, PF should appear on every bill. "
                        "Verify with KE customer service."
                    ),
                ))
            return findings, recs

        energy = bill.charges.energy_charges

        # ── Below threshold: penalty ──────────────────────────────────────
        if pf < NEPRA_PF_THRESHOLD:
            deficit     = NEPRA_PF_THRESHOLD - pf
            steps_below = round(deficit / 0.01)        # number of 0.01 steps
            monthly_pen = energy * steps_below * PF_SURCHARGE_RATE

            severity = (
                Severity.CRITICAL if pf < 0.70 else
                Severity.HIGH     if pf < 0.80 else
                Severity.MEDIUM
            )

            findings.append(Finding(
                id       = "PF_BELOW_THRESHOLD",
                category = Category.POWER_FACTOR,
                severity = severity,
                title    = f"Power factor {pf:.3f} is below NEPRA minimum {NEPRA_PF_THRESHOLD}",
                description = (
                    f"KE applies a {steps_below}% surcharge on energy charges "
                    f"for each 0.01 below {NEPRA_PF_THRESHOLD}. "
                    f"Current PF = {pf:.3f} → surcharge = "
                    f"PKR {monthly_pen:,.0f}/month. "
                    f"Sustained low PF also causes transformer overload and "
                    f"increased distribution losses."
                ),
                financial_impact = monthly_pen,
                evidence = {
                    "power_factor":     pf,
                    "threshold":        NEPRA_PF_THRESHOLD,
                    "deficit":          round(deficit, 3),
                    "surcharge_steps":  steps_below,
                    "energy_charges_pkr": energy,
                    "monthly_penalty_pkr": round(monthly_pen, 2),
                },
            ))

            # PF surcharge cross-check
            actual_surcharge = bill.charges.pf_surcharge
            if actual_surcharge > 0:
                delta = abs(actual_surcharge - monthly_pen)
                if delta / max(monthly_pen, 1) > 0.15:
                    findings.append(Finding(
                        id       = "PF_SURCHARGE_MISMATCH",
                        category = Category.POWER_FACTOR,
                        severity = Severity.MEDIUM,
                        title    = "PF surcharge on bill differs from calculated amount",
                        description = (
                            f"Billed PF surcharge PKR {actual_surcharge:,.0f} differs "
                            f"from calculated PKR {monthly_pen:,.0f} by "
                            f"{delta/monthly_pen*100:.0f}%. "
                            "Request a billing breakdown from KE."
                        ),
                        financial_impact = 0,
                        evidence = {
                            "billed_pkr":     actual_surcharge,
                            "calculated_pkr": round(monthly_pen, 2),
                            "difference_pkr": round(delta, 2),
                        },
                    ))

            # Recommendation: capacitor bank
            kvar_needed = self._estimate_kvar(bill)
            capex       = kvar_needed * CAPACITOR_COST_PER_KVAR
            payback     = math.ceil(capex / monthly_pen) if monthly_pen > 0 else None

            recs.append(Recommendation(
                id      = "INSTALL_CAPACITOR_BANK",
                title   = f"Install {kvar_needed:.0f} kVAR automatic power factor correction bank",
                description = (
                    f"A {kvar_needed:.0f} kVAR APFC panel will raise PF to "
                    f"≥{PF_TARGET_FOR_CAPACITOR} and eliminate the "
                    f"PKR {monthly_pen:,.0f}/month surcharge. "
                    f"Estimated capex PKR {capex:,.0f} (varies by supplier). "
                    f"Also reduces kVA demand, potentially lowering demand charges."
                ),
                monthly_saving  = round(monthly_pen, 2),
                annual_saving   = round(monthly_pen * 12, 2),
                effort          = EffortLevel.MEDIUM,
                payback_months  = payback,
                capex_pkr       = capex,
                category        = Category.POWER_FACTOR,
                priority        = 1,
            ))

        # ── Above PF bonus level ──────────────────────────────────────────
        elif pf > NEPRA_PF_BONUS_LEVEL:
            steps_above = round((pf - NEPRA_PF_BONUS_LEVEL) / 0.01)
            monthly_bon = energy * steps_above * PF_BONUS_RATE
            findings.append(Finding(
                id       = "PF_BONUS_EARNED",
                category = Category.POWER_FACTOR,
                severity = Severity.INFO,
                title    = f"Excellent power factor {pf:.3f} — bonus earned",
                description = (
                    f"PF {pf:.3f} is above {NEPRA_PF_BONUS_LEVEL} bonus threshold. "
                    f"KE applies a {steps_above}% discount on energy charges "
                    f"≈ PKR {monthly_bon:,.0f}/month credit."
                ),
                financial_impact = -monthly_bon,
                evidence = {"power_factor": pf, "bonus_pkr": round(monthly_bon, 2)},
            ))

        # ── Good range but worth monitoring ──────────────────────────────
        else:
            findings.append(Finding(
                id       = "PF_ACCEPTABLE",
                category = Category.POWER_FACTOR,
                severity = Severity.INFO,
                title    = f"Power factor {pf:.3f} is within acceptable range",
                description = (
                    f"PF {pf:.3f} is above NEPRA minimum {NEPRA_PF_THRESHOLD}. "
                    "Continue monitoring monthly — a drop below 0.85 incurs surcharges."
                ),
                evidence = {"power_factor": pf},
            ))

        return findings, recs

    # ══════════════════════════════════════════════════════════════════════
    #  MODULE 2 — Maximum Demand / MDI
    # ══════════════════════════════════════════════════════════════════════

    def _module_maximum_demand(
        self, bill
    ) -> tuple[list[Finding], list[Recommendation]]:
        findings: list[Finding]        = []
        recs:     list[Recommendation] = []

        mdi = bill.demand.mdi_kw
        cmd = bill.demand.contracted_md_kw

        if mdi <= 0:
            return findings, recs

        demand_charges = bill.charges.demand_charges

        # ── MDI exceeded contracted MD ────────────────────────────────────
        if cmd > 0 and mdi > cmd:
            excess     = mdi - cmd
            excess_pct = excess / cmd * 100

            # KE charges the excess at 1.5× the per-kW demand rate
            rate_per_kw = demand_charges / cmd if cmd > 0 else 0
            penalty     = excess * rate_per_kw * MD_PENALTY_MULTIPLIER

            severity = (
                Severity.CRITICAL if excess_pct > 30 else
                Severity.HIGH     if excess_pct > 15 else
                Severity.MEDIUM
            )

            findings.append(Finding(
                id       = "MDI_EXCEEDED_CONTRACT",
                category = Category.DEMAND,
                severity = severity,
                title    = (
                    f"MDI {mdi:.1f} kW exceeds contracted {cmd:.1f} kW "
                    f"by {excess:.1f} kW ({excess_pct:.0f}%)"
                ),
                description = (
                    f"KE bills the excess {excess:.1f} kW at 1.5× the demand rate "
                    f"(PKR {rate_per_kw:,.0f}/kW × 1.5). "
                    f"Estimated overrun penalty: PKR {penalty:,.0f}/month. "
                    f"Chronic exceedance risks automatic reclassification to a higher tariff."
                ),
                financial_impact = penalty,
                evidence = {
                    "mdi_kw":           mdi,
                    "contracted_kw":    cmd,
                    "excess_kw":        round(excess, 1),
                    "excess_pct":       round(excess_pct, 1),
                    "rate_per_kw":      round(rate_per_kw, 2),
                    "penalty_pkr":      round(penalty, 2),
                },
            ))

            recs.append(Recommendation(
                id      = "INCREASE_CONTRACTED_MD",
                title   = f"Revise contracted MD from {cmd:.0f} kW to {mdi*1.10:.0f} kW",
                description = (
                    f"Apply to KE to increase contracted MD by ~10% buffer above peak MDI. "
                    f"This eliminates the 1.5× penalty on the {excess:.1f} kW overrun. "
                    f"Simultaneously implement MDI monitoring alerts to schedule "
                    f"high-load equipment outside peak demand windows."
                ),
                monthly_saving  = round(penalty, 2),
                annual_saving   = round(penalty * 12, 2),
                effort          = EffortLevel.LOW,
                payback_months  = 1,
                category        = Category.DEMAND,
                priority        = 1,
            ))

            recs.append(Recommendation(
                id      = "LOAD_SHIFTING_MDI",
                title   = "Implement demand management to reduce peak MDI",
                description = (
                    f"Stagger start-up of major motors/HVAC to avoid simultaneous "
                    f"peak demand. Install a demand controller (approx PKR 80,000–150,000) "
                    f"to automatically shed non-critical loads when MDI approaches {cmd:.0f} kW."
                ),
                monthly_saving  = round(penalty * 0.60, 2),   # conservative 60% reduction
                annual_saving   = round(penalty * 0.60 * 12, 2),
                effort          = EffortLevel.MEDIUM,
                payback_months  = 4,
                capex_pkr       = 100_000,
                category        = Category.DEMAND,
                priority        = 2,
            ))

        # ── MDI significantly below contract (over-paying for demand) ─────
        elif cmd > 0 and mdi < cmd * MD_UNDERUSE_THRESHOLD:
            utilisation = mdi / cmd * 100
            # Potential saving from reducing contracted MD
            reducible = cmd - mdi * 1.10   # leave 10% buffer
            rate_per_kw = demand_charges / cmd if cmd > 0 else 0
            saving = reducible * rate_per_kw

            findings.append(Finding(
                id       = "MDI_UNDER_UTILISED",
                category = Category.DEMAND,
                severity = Severity.MEDIUM,
                title    = (
                    f"MDI {mdi:.1f} kW is only {utilisation:.0f}% of "
                    f"contracted {cmd:.1f} kW — over-contracted"
                ),
                description = (
                    f"Consumer is paying for {cmd:.0f} kW but only using {mdi:.1f} kW. "
                    f"Reducing the contracted MD to ~{mdi*1.10:.0f} kW (10% safety buffer) "
                    f"would save approx PKR {saving:,.0f}/month in fixed demand charges."
                ),
                financial_impact = -saving,
                evidence = {
                    "mdi_kw":        mdi,
                    "contracted_kw": cmd,
                    "utilisation_pct": round(utilisation, 1),
                    "reducible_kw":  round(reducible, 1),
                    "saving_pkr":    round(saving, 2),
                },
            ))

            recs.append(Recommendation(
                id      = "REDUCE_CONTRACTED_MD",
                title   = f"Apply to KE to reduce contracted MD to {mdi*1.10:.0f} kW",
                description = (
                    f"Current contracted MD {cmd:.0f} kW is {100-utilisation:.0f}% "
                    f"higher than actual peak usage {mdi:.1f} kW. "
                    f"Submit a load reduction application (Form KE-LD2) to revise "
                    f"the contracted demand. Process takes 30–60 days."
                ),
                monthly_saving  = round(saving, 2),
                annual_saving   = round(saving * 12, 2),
                effort          = EffortLevel.LOW,
                payback_months  = 1,
                category        = Category.DEMAND,
                priority        = 3,
            ))

        return findings, recs

    # ══════════════════════════════════════════════════════════════════════
    #  MODULE 3 — Fuel Adjustment Charge
    # ══════════════════════════════════════════════════════════════════════

    def _module_fuel_adjustment(
        self, bill
    ) -> tuple[list[Finding], list[Recommendation]]:
        findings: list[Finding] = []
        recs:     list[Recommendation] = []

        fac   = bill.charges.fuel_adjustment
        units = bill.consumption.units_consumed

        if units <= 0:
            return findings, recs

        fac_per_unit = fac / units if units > 0 else 0

        # ── Abnormally high FAC ───────────────────────────────────────────
        if fac_per_unit > FAC_ALERT_THRESHOLD:
            severity = (
                Severity.HIGH   if fac_per_unit > FAC_MAX_PKR_PER_KWH else
                Severity.MEDIUM
            )
            findings.append(Finding(
                id       = "FAC_HIGH_RATE",
                category = Category.FUEL,
                severity = severity,
                title    = (
                    f"Fuel Adjustment Charge PKR {fac_per_unit:.2f}/kWh is "
                    f"{'above NEPRA maximum' if fac_per_unit > FAC_MAX_PKR_PER_KWH else 'unusually high'}"
                ),
                description = (
                    f"FAC = PKR {fac:,.0f} total / {units:,.0f} kWh = "
                    f"PKR {fac_per_unit:.2f}/kWh. "
                    f"NEPRA typically approves FAC in the range "
                    f"PKR {FAC_MIN_PKR_PER_KWH:.1f}–{FAC_MAX_PKR_PER_KWH:.1f}/kWh quarterly. "
                    f"Cross-check this month's rate against the latest NEPRA notification "
                    f"(NEPRA website → Determinations → Fuel Cost Adjustments). "
                    f"If incorrect, file a bill dispute with KE customer service."
                ),
                financial_impact = 0,
                evidence = {
                    "fac_total_pkr":  round(fac, 2),
                    "units_kwh":      units,
                    "fac_per_kwh":    round(fac_per_unit, 4),
                    "nepra_max_pkr_per_kwh": FAC_MAX_PKR_PER_KWH,
                },
            ))

        # ── Negative FAC (credit) ─────────────────────────────────────────
        elif fac < 0:
            findings.append(Finding(
                id       = "FAC_CREDIT_APPLIED",
                category = Category.FUEL,
                severity = Severity.INFO,
                title    = f"Fuel Adjustment Credit of PKR {abs(fac):,.0f} applied",
                description = (
                    f"A negative FAC of PKR {abs(fac):,.0f} "
                    f"({abs(fac_per_unit):.2f}/kWh) has been credited to this bill. "
                    f"This occurs when actual fuel cost was lower than projected. "
                    f"Verify against NEPRA's monthly determination."
                ),
                financial_impact = fac,
                evidence = {"fac_credit_pkr": round(fac, 2), "per_kwh": round(fac_per_unit, 4)},
            ))

        # ── FAC is reasonable ─────────────────────────────────────────────
        else:
            findings.append(Finding(
                id       = "FAC_NORMAL",
                category = Category.FUEL,
                severity = Severity.INFO,
                title    = f"Fuel Adjustment Charge PKR {fac_per_unit:.2f}/kWh is within expected range",
                description = (
                    f"FAC of PKR {fac:,.0f} ({fac_per_unit:.2f}/kWh) "
                    f"is within the NEPRA expected range."
                ),
                evidence = {"fac_per_kwh": round(fac_per_unit, 4)},
            ))

        return findings, recs

    # ══════════════════════════════════════════════════════════════════════
    #  MODULE 4 — Statistical Consumption Anomaly
    # ══════════════════════════════════════════════════════════════════════

    def _module_consumption_anomaly(
        self, bill, history: list
    ) -> tuple[list[Finding], list[Recommendation]]:
        findings: list[Finding]        = []
        recs:     list[Recommendation] = []

        current = bill.consumption.units_consumed
        hist_units = [b.consumption.units_consumed for b in history
                      if b.consumption.units_consumed > 0]

        if len(hist_units) < 3 or current <= 0:
            return findings, recs

        import statistics as stats
        mean   = stats.mean(hist_units)
        stdev  = stats.stdev(hist_units) if len(hist_units) > 1 else 0

        if stdev == 0:
            return findings, recs

        z_score = (current - mean) / stdev

        # ── Try IsolationForest for better outlier detection ──────────────
        isolation_score = None
        if self.use_ml_anomaly and len(hist_units) >= 6:
            try:
                import numpy as np
                from sklearn.ensemble import IsolationForest
                X     = np.array(hist_units + [current]).reshape(-1, 1)
                clf   = IsolationForest(contamination=0.1, random_state=42)
                clf.fit(X[:-1])
                isolation_score = float(clf.decision_function([[current]])[0])
            except ImportError:
                pass

        # ── Determine significance ────────────────────────────────────────
        abs_z = abs(z_score)
        is_spike = current > mean

        if abs_z > Z_SCORE_CRIT_THRESHOLD or (isolation_score is not None and isolation_score < -0.25):
            severity = Severity.HIGH if is_spike else Severity.MEDIUM
        elif abs_z > Z_SCORE_WARN_THRESHOLD:
            severity = Severity.MEDIUM
        else:
            return findings, recs   # within normal variation

        pct_diff = (current - mean) / mean * 100

        findings.append(Finding(
            id       = "CONSUMPTION_SPIKE" if is_spike else "CONSUMPTION_DROP",
            category = Category.CONSUMPTION,
            severity = severity,
            title    = (
                f"Consumption {current:,.0f} kWh is {abs(pct_diff):.0f}% "
                f"{'above' if is_spike else 'below'} {len(hist_units)}-month average"
            ),
            description = (
                f"Current consumption {current:,.0f} kWh vs "
                f"{len(hist_units)}-month average {mean:,.0f} kWh "
                f"(z-score = {z_score:.1f}). "
                + (
                    "A sudden spike can indicate equipment malfunction, "
                    "metering error, billing of multiple periods, or "
                    "unauthorised load. Inspect meter and major equipment."
                    if is_spike else
                    "A sharp drop can indicate metering error, seasonal shutdown, "
                    "or load transferred to another connection."
                )
            ),
            financial_impact = 0,
            evidence = {
                "current_kwh":      current,
                "historical_mean":  round(mean, 1),
                "historical_stdev": round(stdev, 1),
                "z_score":          round(z_score, 2),
                "isolation_score":  round(isolation_score, 3) if isolation_score is not None else None,
                "pct_diff":         round(pct_diff, 1),
                "history_months":   len(hist_units),
            },
        ))

        if is_spike:
            recs.append(Recommendation(
                id      = "INVESTIGATE_CONSUMPTION_SPIKE",
                title   = "Investigate cause of consumption spike",
                description = (
                    f"Arrange a meter inspection and check recent additions "
                    f"of equipment. If meter reading is erroneous, file a "
                    f"rebilling request with KE. Potential overcharge: "
                    f"PKR {(current - mean) * (bill.charges.energy_charges / max(current, 1)):,.0f}."
                ),
                monthly_saving  = 0,
                annual_saving   = 0,
                effort          = EffortLevel.LOW,
                category        = Category.CONSUMPTION,
                priority        = 2,
            ))

        return findings, recs

    # ══════════════════════════════════════════════════════════════════════
    #  MODULE 5 — Tariff Optimisation
    # ══════════════════════════════════════════════════════════════════════

    def _module_tariff_optimisation(
        self, bill
    ) -> tuple[list[Finding], list[Recommendation]]:
        findings: list[Finding]        = []
        recs:     list[Recommendation] = []

        tariff = bill.tariff_category
        if not tariff:
            return findings, recs

        units   = bill.consumption.units_consumed
        energy  = bill.charges.energy_charges
        mdi     = bill.demand.mdi_kw

        # ── Effective rate check (compare declared vs computed) ───────────
        if units > 0 and energy > 0:
            effective_rate = energy / units
            published = KE_TARIFF_RATES.get(tariff, {})
            expected  = published.get("energy_rate", 0)

            if expected > 0 and abs(effective_rate - expected) / expected > 0.20:
                direction = "higher" if effective_rate > expected else "lower"
                findings.append(Finding(
                    id       = "TARIFF_RATE_ANOMALY",
                    category = Category.TARIFF,
                    severity = Severity.MEDIUM,
                    title    = (
                        f"Effective energy rate PKR {effective_rate:.2f}/kWh is "
                        f"{direction} than expected for {tariff}"
                    ),
                    description = (
                        f"Tariff {tariff}: declared energy charges PKR {energy:,.0f} / "
                        f"{units:,.0f} kWh = PKR {effective_rate:.2f}/kWh. "
                        f"Indicative {tariff} rate ≈ PKR {expected:.2f}/kWh. "
                        f"Difference may be due to slab pricing, time-of-use, "
                        f"or a billing error. Request itemised slab breakdown from KE."
                    ),
                    evidence = {
                        "effective_rate":   round(effective_rate, 2),
                        "expected_rate":    expected,
                        "tariff":           tariff,
                    },
                ))

        # ── EZ (Special Economic Zone) tariff opportunity ─────────────────
        if tariff in ("B3", "B4", "C1") and mdi >= 100:
            findings.append(Finding(
                id       = "EZ_TARIFF_OPPORTUNITY",
                category = Category.TARIFF,
                severity = Severity.INFO,
                title    = "EZ (Special Economic Zone) tariff may offer lower rates",
                description = (
                    f"Consumers on {tariff} tariff with MDI ≥ 100 kW may qualify "
                    f"for the EZ tariff (approx PKR 9/kWh vs current higher rates) "
                    f"if the business is eligible under NEPRA EZ regulations. "
                    f"Consult your industry association or KE's large consumer desk."
                ),
            ))

        # ── ToU (Time of Use) opportunity for large consumers ────────────
        if tariff in ("B2", "B3", "B4") and mdi >= 50 and units > 0:
            peak = bill.consumption.peak_units
            offpeak = bill.consumption.off_peak_units
            if peak > 0 and offpeak > 0:
                offpeak_ratio = offpeak / units
                if offpeak_ratio > 0.55:
                    # >55% consumption is off-peak → ToU may be beneficial
                    findings.append(Finding(
                        id       = "TOU_SHIFT_OPPORTUNITY",
                        category = Category.TARIFF,
                        severity = Severity.INFO,
                        title    = (
                            f"{offpeak_ratio*100:.0f}% of consumption is off-peak — "
                            f"load shifting could reduce energy cost"
                        ),
                        description = (
                            f"Off-peak units: {offpeak:,.0f} kWh ({offpeak_ratio*100:.0f}%). "
                            f"Shifting more production to off-peak hours (11pm–7am) "
                            f"reduces demand charges and may attract a ToU discount. "
                            f"Applicable for {tariff} consumers with smart meters."
                        ),
                        evidence = {
                            "peak_units":    peak,
                            "offpeak_units": offpeak,
                            "offpeak_pct":   round(offpeak_ratio*100, 1),
                        },
                    ))

                    potential_saving = energy * 0.08   # rough 8% saving estimate
                    recs.append(Recommendation(
                        id      = "SHIFT_LOAD_TO_OFFPEAK",
                        title   = "Shift high-energy processes to off-peak hours",
                        description = (
                            f"Schedule energy-intensive operations (large motors, compressors, "
                            f"ovens) to 11pm–7am off-peak window. "
                            f"Estimated energy cost reduction: PKR {potential_saving:,.0f}/month."
                        ),
                        monthly_saving  = round(potential_saving, 2),
                        annual_saving   = round(potential_saving * 12, 2),
                        effort          = EffortLevel.MEDIUM,
                        category        = Category.TARIFF,
                        priority        = 4,
                    ))

        return findings, recs

    # ══════════════════════════════════════════════════════════════════════
    #  MODULE 6 — Charge Verification
    # ══════════════════════════════════════════════════════════════════════

    def _module_charge_verification(
        self, bill
    ) -> tuple[list[Finding], list[Recommendation]]:
        findings: list[Finding] = []
        recs:     list[Recommendation] = []

        c     = bill.charges
        total = bill.total_amount

        if total <= 0:
            return findings, recs

        computed = (
            c.energy_charges + c.demand_charges + c.fuel_adjustment +
            c.pf_surcharge   + c.tv_fee         + c.gst_amount     +
            c.income_tax     + c.meter_rent      + c.fixed_charges  +
            c.late_payment_surcharge + c.arrears + c.subsidies
        )

        if computed <= 0:
            return findings, recs

        diff_pct = abs(computed - total) / total * 100

        if diff_pct > 20:
            findings.append(Finding(
                id       = "TOTAL_MISMATCH_LARGE",
                category = Category.BILLING,
                severity = Severity.HIGH,
                title    = (
                    f"Sum of charges PKR {computed:,.0f} differs from "
                    f"stated total PKR {total:,.0f} by {diff_pct:.0f}%"
                ),
                description = (
                    f"The extracted line items sum to PKR {computed:,.0f} "
                    f"but the bill states PKR {total:,.0f}. "
                    f"This could indicate unextracted charges, OCR errors, "
                    f"or a genuine billing discrepancy. "
                    f"Request an itemised statement from KE customer service."
                ),
                financial_impact = 0,
                evidence = {
                    "computed_sum_pkr": round(computed, 2),
                    "stated_total_pkr": total,
                    "difference_pct":   round(diff_pct, 1),
                },
            ))
        elif diff_pct > 5:
            findings.append(Finding(
                id       = "TOTAL_MISMATCH_MINOR",
                category = Category.BILLING,
                severity = Severity.LOW,
                title    = (
                    f"Minor discrepancy: extracted charges sum is "
                    f"{diff_pct:.0f}% different from stated total"
                ),
                description = (
                    f"Computed: PKR {computed:,.0f}, stated: PKR {total:,.0f}. "
                    f"Likely due to rounding or OCR extraction gaps. No action needed."
                ),
                evidence = {
                    "computed_pkr":   round(computed, 2),
                    "stated_pkr":     total,
                    "difference_pct": round(diff_pct, 1),
                },
            ))

        # ── Suspicious arrears ────────────────────────────────────────────
        if c.arrears > total * 0.20:
            findings.append(Finding(
                id       = "HIGH_ARREARS",
                category = Category.BILLING,
                severity = Severity.HIGH,
                title    = f"Arrears PKR {c.arrears:,.0f} are {c.arrears/total*100:.0f}% of total bill",
                description = (
                    f"Outstanding arrears of PKR {c.arrears:,.0f} indicate "
                    f"unpaid previous dues. KE may disconnect service after "
                    f"two months of arrears. Arrange a payment plan with KE billing."
                ),
                financial_impact = 0,
                evidence = {"arrears_pkr": c.arrears, "total_pkr": total},
            ))

        # ── Late payment surcharge ────────────────────────────────────────
        if c.late_payment_surcharge > 0:
            findings.append(Finding(
                id       = "LATE_PAYMENT_SURCHARGE",
                category = Category.BILLING,
                severity = Severity.LOW,
                title    = f"Late payment surcharge of PKR {c.late_payment_surcharge:,.0f}",
                description = (
                    "Bill was paid after the due date, incurring a surcharge. "
                    "Set up auto-payment or a calendar reminder 3 days before due date."
                ),
                financial_impact = c.late_payment_surcharge,
                evidence = {"lps_pkr": c.late_payment_surcharge},
            ))
            recs.append(Recommendation(
                id      = "SETUP_AUTOPAY",
                title   = "Set up KE e-billing and autopay to avoid late surcharges",
                description = (
                    f"Register at KE online portal (ke.com.pk) for e-billing. "
                    f"Link a bank account for auto-debit before due date. "
                    f"Saves PKR {c.late_payment_surcharge:,.0f}+/month in surcharges."
                ),
                monthly_saving  = round(c.late_payment_surcharge, 2),
                annual_saving   = round(c.late_payment_surcharge * 12, 2),
                effort          = EffortLevel.LOW,
                category        = Category.BILLING,
                priority        = 5,
            ))

        return findings, recs

    # ══════════════════════════════════════════════════════════════════════
    #  MODULE 7 — Billing Cycle
    # ══════════════════════════════════════════════════════════════════════

    def _module_billing_cycle(
        self, bill
    ) -> tuple[list[Finding], list[Recommendation]]:
        findings: list[Finding] = []

        num_days = bill.consumption.num_days
        if num_days <= 0:
            return findings, []

        # ── Abnormal cycle length ─────────────────────────────────────────
        if num_days < 25:
            findings.append(Finding(
                id       = "SHORT_BILLING_CYCLE",
                category = Category.CYCLE,
                severity = Severity.LOW,
                title    = f"Short billing cycle: {num_days} days",
                description = (
                    f"Billing cycle of {num_days} days is shorter than the standard "
                    f"30 days. Check if two bills were issued for this period, "
                    f"or if a special reading was taken."
                ),
                evidence = {"num_days": num_days},
            ))
        elif num_days > 35:
            findings.append(Finding(
                id       = "LONG_BILLING_CYCLE",
                category = Category.CYCLE,
                severity = Severity.MEDIUM,
                title    = f"Long billing cycle: {num_days} days",
                description = (
                    f"Billing cycle of {num_days} days is longer than standard 30 days. "
                    f"This inflates the stated units consumed. Ensure the next bill "
                    f"covers a proportionally shorter period."
                ),
                evidence = {"num_days": num_days},
            ))

        # ── Meter reading consistency check ───────────────────────────────
        prev = bill.consumption.previous_reading
        curr = bill.consumption.current_reading
        units = bill.consumption.units_consumed

        if prev > 0 and curr > 0 and units > 0:
            calculated = curr - prev
            # Handle meter rollover (5-digit meters roll at 99999)
            if calculated < 0:
                calculated += 100_000

            if abs(calculated - units) > units * 0.03:
                findings.append(Finding(
                    id       = "READING_MISMATCH",
                    category = Category.CYCLE,
                    severity = Severity.MEDIUM,
                    title    = (
                        f"Meter reading difference ({calculated:,.0f}) doesn't match "
                        f"billed units ({units:,.0f})"
                    ),
                    description = (
                        f"Prev reading: {prev:,.0f} → Current: {curr:,.0f} "
                        f"= {calculated:,.0f} kWh, but bill shows {units:,.0f} kWh. "
                        f"Request a meter inspection or re-reading."
                    ),
                    evidence = {
                        "previous_reading":   prev,
                        "current_reading":    curr,
                        "calculated_units":   calculated,
                        "billed_units":       units,
                        "difference":         abs(calculated - units),
                    },
                ))

        return findings, []

    # ══════════════════════════════════════════════════════════════════════
    #  SCORING HELPERS
    # ══════════════════════════════════════════════════════════════════════

    def _compute_score(self, findings: list[Finding]) -> float:
        score = 100.0
        for f in findings:
            score -= SEVERITY_DEDUCTIONS.get(f.severity.value, 0)
        return max(0.0, score)

    def _risk_level(self, score: float) -> str:
        if score >= 85: return "low"
        if score >= 65: return "medium"
        if score >= 40: return "high"
        return "critical"

    def _score_breakdown(self, findings: list[Finding]) -> dict:
        """Show score deductions broken down by category."""
        breakdown: dict[str, dict] = {}
        for f in findings:
            cat = f.category.value
            if cat not in breakdown:
                breakdown[cat] = {"deduction": 0, "findings": 0}
            breakdown[cat]["deduction"] += SEVERITY_DEDUCTIONS.get(f.severity.value, 0)
            breakdown[cat]["findings"] += 1
        return breakdown

    def _charges_breakdown(self, bill) -> dict:
        """Each charge line as PKR amount and % of total."""
        total  = bill.total_amount
        c      = bill.charges

        items = {
            "energy_charges":        c.energy_charges,
            "demand_charges":        c.demand_charges,
            "fuel_adjustment":       c.fuel_adjustment,
            "pf_surcharge":          c.pf_surcharge,
            "tv_fee":                c.tv_fee,
            "gst":                   c.gst_amount,
            "income_tax":            c.income_tax,
            "meter_rent":            c.meter_rent,
            "fixed_charges":         c.fixed_charges,
            "late_payment_surcharge": c.late_payment_surcharge,
            "arrears":               c.arrears,
            "subsidies":             c.subsidies,
        }
        result = {}
        for name, amount in items.items():
            if amount != 0:
                result[name] = {
                    "pkr": round(amount, 2),
                    "pct": round(amount / total * 100, 1) if total > 0 else 0,
                }
        return result

    # ══════════════════════════════════════════════════════════════════════
    #  UTILITY HELPERS
    # ══════════════════════════════════════════════════════════════════════

    @staticmethod
    def _estimate_kvar(bill) -> float:
        """Estimate required capacitor bank size in kVAR to reach target PF."""
        pf  = bill.demand.power_factor
        kw  = bill.demand.mdi_kw
        if not pf or pf <= 0 or not kw:
            return 50.0
        kva    = kw / pf
        target = PF_TARGET_FOR_CAPACITOR
        kvar   = kva * (math.sqrt(1 - pf**2) - math.sqrt(1 - target**2))
        return max(10.0, round(kvar, 0))


# ══════════════════════════════════════════════════════════════════════════════
#  CONVENIENCE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def audit_bill(bill, historical_bills=None, use_ml=True) -> AuditResult:
    """
    One-call convenience wrapper.

    Parameters
    ----------
    bill : ParsedKEBill
        From ke_parser.KEParser().parse(text).bill
    historical_bills : list[ParsedKEBill], optional
        Previous bills for anomaly detection.
    use_ml : bool
        Use scikit-learn IsolationForest (default True).

    Returns
    -------
    AuditResult
        Complete audit with score, findings, recommendations, JSON output.
    """
    return AuditEngine(use_ml_anomaly=use_ml).analyze(bill, historical_bills)


# ══════════════════════════════════════════════════════════════════════════════
#  CLI / TEST RUNNER
# ══════════════════════════════════════════════════════════════════════════════

# Sample bills for CLI testing — pulled from ke_parser SAMPLE_BILLS
_DEMO_BILLS = {
    "B3": {
        "name": "ke_industrial_b3 — PF penalty",
        "text": """K-ELECTRIC CONSUMER BILL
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
Total Amount Payable: Rs. 51,214
Amount After Due Date: Rs. 53,775""",
    },
    "B4": {
        "name": "ke_b4_pf_mdi_overrun — critical PF + MDI exceedance",
        "text": """K-ELECTRIC Industrial Consumer Bill
Consumer No: 741852963014
Consumer Name: STAR TEXTILES LIMITED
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
Fixed Charges: Rs. 200
Arrears: Rs. 0
Net Amount Payable: Rs. 182,112
Amount After Due Date: Rs. 191,218""",
    },
    "C1": {
        "name": "ke_commercial_c1 — under-utilised MD",
        "text": """KARACHI ELECTRIC SUPPLY COMPANY (K-Electric)
ELECTRICITY BILL
Consumer No: 987654321098
Consumer Name: PEARL CONTINENTAL HOTEL
Tariff Category: C1
Billing Month: March-2025
Issue Date: 05/04/2025
Due Date: 20/04/2025
Previous Reading: 78,450
Current Reading: 80,120
Units Consumed: 1,670
Number of Days: 31
MDI: 32.8 KW
Sanctioned Load: 40 KW
Power Factor: 0.91
Energy Charges: 21,710
Maximum Demand Charges: 5,248
Fuel Adjustment Charges (FAC): 2,672
TV License Fee: 35
GST: 5,267
WHT: 1,085
Arrears from previous bill: 1,250
Total Amount Due: 37,267
Amount Payable after due date: 39,130""",
    },
    "B1": {
        "name": "ke_residential_b1 — residential, no MDI/PF",
        "text": """K-ELECTRIC Monthly Bill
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
Amount after due date: Rs. 4,914""",
    },
    "LATE": {
        "name": "ke_late_pay_high_fac — late payment + high FAC",
        "text": """K-ELECTRIC CONSUMER BILL
Consumer No: 555444333222
Consumer Name: METRO SUPER MARKET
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
Total Amount Payable: Rs. 104,382""",
    },
}


GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BLUE   = "\033[94m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"


def _severity_colour(s: str) -> str:
    return {"critical": RED, "high": YELLOW,
            "medium": CYAN, "low": BLUE, "info": DIM}.get(s, RESET)


def _score_colour(score: float) -> str:
    if score >= 85: return GREEN
    if score >= 65: return YELLOW
    if score >= 40: return "\033[38;5;208m"
    return RED


def _print_audit(result: AuditResult, verbose: bool = False) -> None:
    """Pretty-print an AuditResult to the terminal."""
    sc  = _score_colour(result.audit_score)
    fc  = result.finding_counts
    print(f"\n{BOLD}{'━'*68}{RESET}")
    print(f"{BOLD}  Consumer: {result.consumer_no or 'N/A'}"
          f"  │  {result.billing_month or 'N/A'}"
          f"  │  Tariff: {result.tariff_category or 'N/A'}{RESET}")
    print(f"{'━'*68}{RESET}")

    # Score bar
    bar_width = 40
    filled = int(result.audit_score / 100 * bar_width)
    bar = "█" * filled + "░" * (bar_width - filled)
    print(f"\n  {BOLD}Audit Score:{RESET}  {sc}{BOLD}{result.audit_score:.1f}/100{RESET}  "
          f"{sc}{bar}{RESET}  "
          f"{sc}{BOLD}{result.risk_level.upper()} RISK{RESET}")

    print(f"\n  Findings: "
          f"{RED}{fc['critical']} critical{RESET}  "
          f"{YELLOW}{fc['high']} high{RESET}  "
          f"{CYAN}{fc['medium']} medium{RESET}  "
          f"{BLUE}{fc['low']} low{RESET}  "
          f"{DIM}{fc['info']} info{RESET}")

    print(f"\n  {BOLD}Financial Summary:{RESET}")
    print(f"    Total Bill:          PKR {result.total_bill_pkr:>12,.0f}")
    print(f"    Est. Monthly Saving: PKR {result.estimated_monthly_saving:>12,.0f}"
          f"  ({result.saving_pct:.1f}% of bill)")
    print(f"    Est. Annual Saving:  PKR {result.estimated_annual_saving:>12,.0f}")

    # Findings
    print(f"\n  {BOLD}Findings:{RESET}")
    for f in result.findings:
        if not verbose and f.severity == Severity.INFO:
            continue
        col = _severity_colour(f.severity.value)
        tag = f"[{f.severity.value.upper():8}]"
        print(f"    {col}{tag}{RESET}  {f.title}")
        if f.financial_impact != 0:
            print(f"    {' '*12}  {DIM}Financial impact: "
                  f"PKR {f.financial_impact:,.0f}/month{RESET}")

    # Recommendations
    if result.recommendations:
        print(f"\n  {BOLD}Top Recommendations:{RESET}")
        for i, r in enumerate(result.top_recommendations, 1):
            print(f"    {i}. {r.title}")
            print(f"       {DIM}Monthly saving: PKR {r.monthly_saving:,.0f}"
                  + (f"  │  Payback: {r.payback_months}m"
                     if r.payback_months else "")
                  + f"  │  Effort: {r.effort.value}{RESET}")

    print(f"\n  {DIM}Engine: v{result.analysis_version}  │  "
          f"Analysis time: {result.engine_ms}ms{RESET}")
    print(f"{BOLD}{'━'*68}{RESET}")


def run_all_demos(verbose: bool = False) -> int:
    """Run all 5 sample bills and print results. Returns failed count."""
    sys.path.insert(0, ".")
    try:
        from ke_parser import KEParser
    except ImportError:
        # Try parent directory
        sys.path.insert(0, "..")
        from ke_parser import KEParser

    parser = KEParser()
    engine = AuditEngine()
    failed = 0

    print(f"\n{BOLD}{'═'*68}{RESET}")
    print(f"{BOLD}  IntelliAuditor Audit Engine v2.0 — Demo Run{RESET}")
    print(f"{BOLD}{'═'*68}{RESET}")

    for key, demo in _DEMO_BILLS.items():
        print(f"\n{CYAN}{BOLD}── {demo['name']} ──{RESET}")
        try:
            parse_result = parser.parse(demo["text"])
            audit_result = engine.analyze(parse_result.bill)
            _print_audit(audit_result, verbose=verbose)
        except Exception as e:
            print(f"{RED}  FAILED: {e}{RESET}")
            failed += 1

    print(f"\n{GREEN if failed == 0 else RED}"
          f"{BOLD}Ran {len(_DEMO_BILLS)} bills — "
          f"{len(_DEMO_BILLS)-failed} OK  {failed} failed{RESET}\n")
    return failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="IntelliAuditor Audit Engine")
    ap.add_argument("--demo",    metavar="KEY",
                    choices=list(_DEMO_BILLS.keys()),
                    help="Show full JSON output for one demo bill (B3|B4|C1|B1|LATE)")
    ap.add_argument("--all",     action="store_true",
                    help="Run all demo bills with formatted output")
    ap.add_argument("--json",    metavar="FILE",
                    help="Load a ParsedKEBill JSON file and audit it")
    ap.add_argument("--verbose", action="store_true",
                    help="Include INFO-level findings in output")
    args = ap.parse_args()

    if args.json:
        sys.path.insert(0, ".")
        from ke_parser import KEParser
        with open(args.json) as f:
            text = f.read()
        result = KEParser().parse(text)
        audit  = AuditEngine().analyze(result.bill)
        print(audit.to_json())
        sys.exit(0)

    if args.demo:
        sys.path.insert(0, ".")
        try:
            from ke_parser import KEParser
        except ImportError:
            sys.path.insert(0, "..")
            from ke_parser import KEParser
        demo         = _DEMO_BILLS[args.demo]
        parse_result = KEParser().parse(demo["text"])
        audit_result = AuditEngine().analyze(parse_result.bill)
        _print_audit(audit_result, verbose=args.verbose)
        print(f"\n{DIM}--- Full JSON ---{RESET}\n")
        print(audit_result.to_json())
        sys.exit(0)

    # Default: run all demos
    rc = run_all_demos(verbose=args.verbose)
    sys.exit(rc)
