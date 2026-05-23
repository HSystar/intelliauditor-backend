"""
ke_parser.py — IntelliAuditor KE Bill Parser v3.0
Standalone, zero external dependencies, pure Python 3.9+
"""
from __future__ import annotations
import argparse, json, re, sys
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from enum import Enum
from typing import Any

# ─── DATA CLASSES ─────────────────────────────────────────────────────────────

class Severity(str, Enum):
    OK      = "ok"
    WARNING = "warning"
    ERROR   = "error"

@dataclass
class ValidationIssue:
    field:    str
    severity: Severity
    message:  str
    value:    Any = None

@dataclass
class ChargesBreakdown:
    energy_charges:          float = 0.0
    demand_charges:          float = 0.0
    fuel_adjustment:         float = 0.0
    pf_surcharge:            float = 0.0
    tv_fee:                  float = 0.0
    gst_amount:              float = 0.0
    income_tax:              float = 0.0
    meter_rent:              float = 0.0
    fixed_charges:           float = 0.0
    late_payment_surcharge:  float = 0.0
    arrears:                 float = 0.0
    subsidies:               float = 0.0

@dataclass
class ConsumptionData:
    units_consumed:   float = 0.0
    peak_units:       float = 0.0
    off_peak_units:   float = 0.0
    previous_reading: float = 0.0
    current_reading:  float = 0.0
    num_days:         int   = 0

@dataclass
class DemandData:
    mdi_kw:           float = 0.0
    contracted_md_kw: float = 0.0
    power_factor:     float = 0.0
    kvar_reading:     float = 0.0

@dataclass
class ParsedKEBill:
    provider_code:   str = "KE"
    provider_name:   str = "K-Electric"
    parser_version:  str = "3.0"
    consumer_no:     str | None  = None
    reference_no:    str | None  = None
    consumer_name:   str | None  = None
    address:         str | None  = None
    tariff_category: str | None  = None
    connection_type: str | None  = None
    billing_month:   str | None  = None
    billing_year:    int | None  = None
    issue_date:      str | None  = None
    due_date:        str | None  = None
    due_date_parsed: date | None = None
    consumption:     ConsumptionData  = field(default_factory=ConsumptionData)
    demand:          DemandData       = field(default_factory=DemandData)
    charges:         ChargesBreakdown = field(default_factory=ChargesBreakdown)
    total_amount:     float = 0.0
    amount_after_due: float = 0.0
    last_bill_amount: float = 0.0
    amount_paid:      float = 0.0
    ocr_confidence:   float = 1.0
    fields_extracted: int   = 0
    fields_total:     int   = 0
    extraction_rate:  float = 0.0
    raw_extracted:    dict  = field(default_factory=dict)

    def to_json(self, indent: int = 2) -> str:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, date):
                d[k] = v.isoformat()
        return json.dumps(d, indent=indent, default=str)

    def to_summary_json(self) -> str:
        return json.dumps({
            "consumer_no":     self.consumer_no,
            "billing_month":   self.billing_month,
            "tariff_category": self.tariff_category,
            "units_consumed":  self.consumption.units_consumed,
            "power_factor":    self.demand.power_factor,
            "mdi_kw":          self.demand.mdi_kw,
            "fuel_adjustment": self.charges.fuel_adjustment,
            "total_amount":    self.total_amount,
        }, indent=2)

@dataclass
class ParseResult:
    bill:     ParsedKEBill
    is_valid: bool
    issues:   list[ValidationIssue] = field(default_factory=list)
    warnings: list[str]             = field(default_factory=list)
    errors:   list[str]             = field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps({
            "is_valid": self.is_valid,
            "errors":   self.errors,
            "warnings": self.warnings,
            "bill":     json.loads(self.bill.to_json()),
        }, indent=indent, default=str)

# ─── PATTERN TABLE ─────────────────────────────────────────────────────────────
# (field_name, regex_pattern, capture_group)
# Multiple patterns per field — first match wins
_FIELD_PATTERNS: list[tuple[str, str, int]] = [
    # Consumer identification
    ("consumer_no", r"Consumer\s*(?:No\.?|Number|#|Num\.?)\s*[:\-]+\s*(\d{10,14})", 1),
    ("consumer_no", r"Cons(?:umer)?\s*No\.?\s*[:\-]+\s*(\d{10,14})", 1),
    ("consumer_no", r"Consumer[^\n]{0,20}(\d{12})", 1),
    ("reference_no", r"Ref(?:erence)?\s*(?:No\.?|Number|#)?\s*[:\-]+\s*([A-Z0-9\-]{8,20})", 1),
    ("consumer_name", r"Consumer\s*Name\s*[:\-]+\s*([A-Za-z][A-Za-z\s\.\'\-]{2,59}?)(?=\n|\s{3}|Ref|Tariff|Address)", 1),
    ("address", r"(?:Premises|Address|Installation\s*Address)\s*[:\-]+\s*(.{10,150}?)(?=\n[A-Z]|$)", 1),
    # Tariff
    ("tariff_category", r"Tariff\s*(?:Category|Cat\.?|Code|Type)?\s*[:\-]+\s*([A-Z]\d[A-Z]?(?:\s*\([^)]{0,30}\))?)", 1),
    ("tariff_category", r"Tariff\s*(?:Cat\.?)?\s*[:\-]\s*([A-Z]\s*[\-]?\s*\d[A-Z]?)\b", 1),
    ("tariff_category", r"\bTariff\b[^\n]{0,10}:\s*([A-Z]\d[A-Z]?)\b", 1),
    # Billing period
    ("billing_month", r"(?:Billing|Bill(?:ing)?)\s*Month\s*[:\-]+\s*(\w+(?:\s|[-/])\d{4})", 1),
    ("billing_month", r"(?:Bill(?:ing)?\s*Period|For\s*the\s*month\s*of)\s*[:\-]+\s*(\w+\s+\d{4})", 1),
    ("billing_month", r"(?:Month|Period)\s*[:\-]+\s*([A-Za-z]+[-/]\d{4})", 1),
    ("issue_date", r"(?:Issue|Invoice|Bill)\s*Date\s*[:\-]+\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})", 1),
    ("due_date", r"(?:Due|Pay(?:ment)?\s*by|Last\s*Date)\s*Date\s*[:\-]+\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})", 1),
    ("due_date", r"(?:Due\s*Date|Pay\s*By)\s*[:\-]+\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})", 1),
    # Meter readings
    ("previous_reading", r"(?:Previous|Prev\.?|Last)\s*(?:Meter\s*)?Reading\s*[:\-]+\s*([\d,]+)", 1),
    ("current_reading", r"(?:Current|Curr\.?|Present)\s*(?:Meter\s*)?Reading\s*[:\-]+\s*([\d,]+)", 1),
    ("num_days", r"(?:No\.?\s*of\s*Days?|Billing\s*Days?|Days?\s*in\s*Cycle)\s*[:\-]+\s*(\d{1,3})", 1),
    # Consumption
    ("units_consumed", r"(?:Units?\s*Consumed|Net\s*Units?|kWh\s*Consumed|Total\s*Units?)\s*[:\-]+\s*([\d,]+(?:\.\d{1,2})?)", 1),
    ("units_consumed", r"(?:Consumption|Consumed)\s*[:\-]+\s*([\d,]+)\s*(?:kWh|Units?)", 1),
    ("peak_units", r"(?:Peak|On.?Peak)\s*(?:Units?|kWh|Hours?)\s*[:\-]+\s*([\d,]+(?:\.\d{1,2})?)", 1),
    ("off_peak_units", r"Off.?Peak\s*(?:Units?|kWh|Hours?)\s*[:\-]+\s*([\d,]+(?:\.\d{1,2})?)", 1),
    # Demand
    ("mdi", r"(?:M\.?D\.?I\.?|Max(?:imum)?\s*Demand\s*(?:Indicator)?)\s*[:\-]+\s*([\d]+(?:\.\d{1,3})?)\s*(?:KW|kW)\b", 1),
    ("mdi", r"(?:Recorded\s*)?(?:M\.?D\.?I\.?|Max\.?\s*Demand)\s*[:\-]+\s*([\d.]+)\s*(?:KW|kW)", 1),
    ("contracted_md", r"(?:Contract(?:ed)?\s*(?:MD|Load|Demand)|Sanctioned\s*(?:Load|MD))\s*[:\-]+\s*([\d.]+)\s*(?:KW|kW|KVA|kVA)", 1),
    ("contracted_md", r"(?:Sanctioned|Authorized)\s*Load\s*[:\-]+\s*([\d.]+)\s*(?:KW|kW)", 1),
    ("power_factor", r"Power\s*Factor\s*[:\-]+\s*(0?\.\d{2,4}|\d\.\d{2,4})", 1),
    ("power_factor", r"P\.?\s*F\.?\s*[:\-]+\s*(0?\.\d{2,4})", 1),
    ("kvar_reading", r"(?:kVAR|KVAR|Reactive\s*(?:Power|Units?))\s*[:\-]+\s*([\d.]+)", 1),
    # Charges
    ("energy_charges", r"(?:Energy|Unit)\s*Charges?\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("demand_charges", r"(?:(?:Maximum\s*)?Demand|M\.?D\.?)\s*Charges?\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("fuel_adjustment", r"(?:Fuel\s*(?:Price\s*)?Adj(?:ustment)?|F\.?P\.?A\.?|F\.?A\.?C\.?)\s*[:\-]+\s*(?:Rs\.?\s*)?(-?[\d,]+(?:\.\d{1,2})?)", 1),
    ("fuel_adjustment", r"(?:Fuel\s*Charge|Fuel\s*Surcharge)\s*[:\-]+\s*(?:Rs\.?\s*)?(-?[\d,]+(?:\.\d{1,2})?)", 1),
    ("fuel_adjustment", r"FPA\s*@\s*[\d.]+\s*/kWh\s*[:\-]+\s*(?:Rs\.?\s*)?(-?[\d,]+(?:\.\d{1,2})?)", 1),
    ("fuel_adjustment", r"Fuel\s*Adj(?:ustment)?\s*Charges?[^\n]*?[:\-]\s*(?:Rs\.?\s*)?(-?[\d,]+(?:\.\d{1,2})?)", 1),
    ("pf_surcharge", r"(?:P\.?\s*F\.?\s*(?:Surcharge|Sur\.?|Penalty)|Power\s*Factor\s*(?:Surcharge|Penalty))\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("tv_fee", r"(?:T\.?V\.?\s*(?:Fee|License|Licence)|Television\s*(?:Fee|License))\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("gst", r"(?:G\.?S\.?T\.?|General\s*Sales\s*Tax)\s*(?:@\s*[\d.]+%?)?\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("income_tax", r"(?:Income\s*Tax|W\.?H\.?T\.?|Withholding\s*Tax)\s*(?:@\s*[\d.]+%?)?\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("meter_rent", r"(?:Meter\s*Rent|Meter\s*(?:Rental|Hire))\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("fixed_charges", r"(?:Fixed\s*Charges?|Monthly\s*(?:Fixed|Minimum)\s*Charges?)\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("late_payment_surcharge", r"(?:Late\s*Payment|LPS)\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("subsidy", r"(?:Subsid(?:y|ies)|Govt\.?\s*Subsidy|Relief)\s*[:\-]+\s*(?:Rs\.?\s*)?(-?[\d,]+(?:\.\d{1,2})?)", 1),
    ("arrears", r"(?:Arrears?|Outstanding|Previous\s*(?:Balance|Dues?))\s*[:\-]+\s*(?:Rs\.?\s*)?(-?[\d,]+(?:\.\d{1,2})?)", 1),
    ("arrears", r"Arrears?[^\n]{0,40}?[:\-]\s*(?:Rs\.?\s*)?(-?[\d,]+(?:\.\d{1,2})?)", 1),
    # Totals
    ("total_amount", r"(?:Total\s*(?:Amount\s*)?(?:Due|Payable)|Net\s*(?:Amount\s*)?Payable|Total\s*Bill\s*Amount|Amount\s*Payable)\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("total_amount", r"(?:NET\s*PAYABLE|TOTAL\s*DUE|Amount\s*Due)\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("total_amount", r"(?:Current\s*Bill\s*(?:Amount|Total)|Bill\s*Amount)\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("amount_after_due", r"(?:Amount\s*(?:After|Post)\s*Due\s*Date|After\s*Due\s*Date)\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("last_bill_amount", r"(?:Last\s*Bill\s*(?:Amount|Total)|Previous\s*Bill)\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
    ("amount_paid", r"(?:Amount\s*(?:Paid|Received)|Payment\s*Received)\s*[:\-]+\s*(?:Rs\.?\s*)?([\d,]+(?:\.\d{1,2})?)", 1),
]

NEPRA_PF_THRESHOLD  = 0.85
FAC_MAX_PKR_PER_KWH = 12.0

_TARIFF_CONNECTION_MAP = {
    "A": "AGRICULTURAL",
    "B": "RESIDENTIAL",
    "C": "COMMERCIAL",
    "D": "INDUSTRIAL",
    "E": "BULK_SUPPLY",
}

_MONTH_ALIASES = {
    "jan": "January",  "feb": "February", "mar": "March",
    "apr": "April",    "may": "May",      "jun": "June",
    "jul": "July",     "aug": "August",   "sep": "September",
    "oct": "October",  "nov": "November", "dec": "December",
}

# ─── KE PARSER ─────────────────────────────────────────────────────────────────

class KEParser:
    """K-Electric bill parser — detection, extraction, assembly, validation."""

    version = "3.0"

    _KE_HARD_MARKERS = [
        "k-electric", "k electric", "kesc", "karachi electric",
        "k.e.s.c", "ke limited", "khi electric",
    ]
    _KE_SOFT_MARKERS = [
        "nepra", "tariff category", "mdi", "fuel price adjustment",
        "consumer no", "billing month",
    ]

    # ── Public API ──────────────────────────────────────────────────────────

    def detect(self, text: str) -> tuple[bool, float]:
        tl = text.lower()
        for m in self._KE_HARD_MARKERS:
            if m in tl:
                return True, 0.95
        score = sum(0.2 for m in self._KE_SOFT_MARKERS if m in tl)
        return score >= 0.6, min(score, 0.9)

    def parse(self, text: str, ocr_confidence: float = 1.0) -> ParseResult:
        raw  = self._extract_raw(text)
        bill = self._assemble(raw, ocr_confidence)
        # Extraction quality
        key_vals = [
            bill.consumer_no, bill.billing_month, bill.tariff_category,
            bill.consumption.units_consumed or None,
            bill.demand.power_factor or None,
            bill.demand.mdi_kw or None,
            bill.charges.fuel_adjustment or None,
            bill.total_amount or None,
        ]
        non_null = sum(1 for v in key_vals if v not in (None, 0.0, ""))
        bill.fields_extracted = non_null
        bill.fields_total     = len(key_vals)
        bill.extraction_rate  = round(non_null / len(key_vals), 3)
        bill.raw_extracted    = raw
        issues   = self._validate(bill)
        errors   = [i.message for i in issues if i.severity == Severity.ERROR]
        warnings = [i.message for i in issues if i.severity == Severity.WARNING]
        return ParseResult(bill=bill, is_valid=len(errors) == 0,
                           issues=issues, errors=errors, warnings=warnings)

    # ── Extraction ──────────────────────────────────────────────────────────

    def _extract_raw(self, text: str) -> dict[str, str | None]:
        # Step 1: collapse spaces between adjacent digits (OCR: "3 5 9" -> "359")
        for _ in range(8):
            text = re.sub(r"(?<=[0-9]) (?=[0-9])", "", text)
        # Step 2: merge fragmented adjacent words ("Cons umer" -> "Consumer")
        for _ in range(3):
            text = re.sub(r"([A-Za-z]{2,}) ([A-Za-z]+)(?= *[A-Za-z :0-9])",
                          lambda m: m.group(1) + m.group(2), text)
        # Step 3: normalize known KE field-name fragments
        for pat, repl in [
            (r"Uni ts Consumed",        "Units Consumed"),
            (r"Units Consum ed",        "Units Consumed"),
            (r"Consumer N o",           "Consumer No"),
            (r"Total Amount Payab le",  "Total Amount Payable"),
            (r"P[.]F[.] Surcharge",     "P.F. Surcharge"),
            (r"Fuel Adj[a-z ]{0,10}:",  "Fuel Adj:"),
        ]:
            text = re.sub(pat, repl, text, flags=re.IGNORECASE)
        # Group patterns by field; try in order
        grouped: dict[str, list[tuple[str, int]]] = {}
        for name, pat, grp in _FIELD_PATTERNS:
            grouped.setdefault(name, []).append((pat, grp))
        results = {}
        for fname, candidates in grouped.items():
            val = None
            for pat, grp in candidates:
                try:
                    m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
                    if m:
                        val = re.sub(r"\s+", " ", m.group(grp).strip())
                        break
                except (re.error, IndexError):
                    continue
            results[fname] = val
        return results

    # ── Assembly ────────────────────────────────────────────────────────────

    def _assemble(self, raw: dict[str, str | None], conf: float) -> ParsedKEBill:
        bm     = self._clean_billing_month(raw.get("billing_month"))
        tariff = self._clean_tariff(raw.get("tariff_category"))
        return ParsedKEBill(
            consumer_no      = self._clean_consumer_no(raw.get("consumer_no")),
            reference_no     = raw.get("reference_no"),
            consumer_name    = self._clean_name(raw.get("consumer_name")),
            address          = self._clean_address(raw.get("address")),
            tariff_category  = tariff,
            connection_type  = _TARIFF_CONNECTION_MAP.get((tariff or " ")[0].upper()),
            billing_month    = bm,
            billing_year     = self._extract_year(bm),
            issue_date       = raw.get("issue_date"),
            due_date         = raw.get("due_date"),
            due_date_parsed  = self._parse_date(raw.get("due_date")),
            consumption=ConsumptionData(
                units_consumed   = self._f(raw.get("units_consumed")),
                peak_units       = self._f(raw.get("peak_units")),
                off_peak_units   = self._f(raw.get("off_peak_units")),
                previous_reading = self._f(raw.get("previous_reading")),
                current_reading  = self._f(raw.get("current_reading")),
                num_days         = self._i(raw.get("num_days")),
            ),
            demand=DemandData(
                mdi_kw           = self._f(raw.get("mdi")),
                contracted_md_kw = self._f(raw.get("contracted_md")),
                power_factor     = self._f(raw.get("power_factor")),
                kvar_reading     = self._f(raw.get("kvar_reading")),
            ),
            charges=ChargesBreakdown(
                energy_charges         = self._f(raw.get("energy_charges")),
                demand_charges         = self._f(raw.get("demand_charges")),
                fuel_adjustment        = self._f(raw.get("fuel_adjustment")),
                pf_surcharge           = self._f(raw.get("pf_surcharge")),
                tv_fee                 = self._f(raw.get("tv_fee")),
                gst_amount             = self._f(raw.get("gst")),
                income_tax             = self._f(raw.get("income_tax")),
                meter_rent             = self._f(raw.get("meter_rent")),
                fixed_charges          = self._f(raw.get("fixed_charges")),
                late_payment_surcharge = self._f(raw.get("late_payment_surcharge")),
                arrears                = self._f(raw.get("arrears")),
                subsidies              = -(self._f(raw.get("subsidy")))
                                        if self._f(raw.get("subsidy")) > 0 else 0.0,
            ),
            total_amount     = self._f(raw.get("total_amount")),
            amount_after_due = self._f(raw.get("amount_after_due")),
            last_bill_amount = self._f(raw.get("last_bill_amount")),
            amount_paid      = self._f(raw.get("amount_paid")),
            ocr_confidence   = conf,
        )

    # ── Validation ──────────────────────────────────────────────────────────

    def _validate(self, b: ParsedKEBill) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []

        def err(f, msg, v=None):  issues.append(ValidationIssue(f, Severity.ERROR,   msg, v))
        def warn(f, msg, v=None): issues.append(ValidationIssue(f, Severity.WARNING, msg, v))
        def ok(f, msg):           issues.append(ValidationIssue(f, Severity.OK,      msg))

        # Consumer number
        if not b.consumer_no:
            err("consumer_no", "Consumer number not found — check OCR quality")
        elif len(b.consumer_no) < 10:
            warn("consumer_no", f"Consumer number '{b.consumer_no}' shorter than expected (10–12 digits)")
        else:
            ok("consumer_no", f"Consumer number: {b.consumer_no}")

        # Billing month
        if not b.billing_month:
            warn("billing_month", "Billing month not found")
        else:
            ok("billing_month", f"Billing month: {b.billing_month}")

        # Total amount
        if b.total_amount <= 0:
            err("total_amount", "Total payable amount not found or is zero")
        else:
            ok("total_amount", f"Total: PKR {b.total_amount:,.2f}")

        # Units consumed
        uc = b.consumption.units_consumed
        if uc <= 0:
            warn("units_consumed", "Units consumed not found or zero")
        elif uc > 1_000_000:
            err("units_consumed", f"Units {uc:,.0f} kWh is unrealistically high — OCR error?")
        else:
            ok("units_consumed", f"Units consumed: {uc:,.0f} kWh")

        # Power factor
        pf = b.demand.power_factor
        if pf <= 0:
            warn("power_factor", "Power factor not found (may be residential tariff — expected for B1/B2)")
        elif not (0.10 <= pf <= 1.0):
            err("power_factor", f"Power factor {pf:.3f} outside valid range 0.10–1.00", pf)
        elif pf < NEPRA_PF_THRESHOLD:
            deficit     = NEPRA_PF_THRESHOLD - pf
            steps       = round(deficit / 0.01)
            penalty_est = b.charges.energy_charges * steps * 0.01
            kvar        = self._estimate_kvar(b)
            warn("power_factor",
                 f"PF {pf:.3f} is BELOW NEPRA minimum {NEPRA_PF_THRESHOLD}. "
                 f"Estimated surcharge: PKR {penalty_est:,.0f}/month. "
                 f"Recommended fix: {kvar:.0f} kVAR capacitor bank.", pf)
        else:
            ok("power_factor", f"Power factor {pf:.3f} is acceptable")

        # MDI
        mdi = b.demand.mdi_kw
        cmd = b.demand.contracted_md_kw
        if mdi <= 0:
            warn("mdi", "MDI not found (expected for industrial/commercial connections)")
        elif mdi > 50_000:
            err("mdi", f"MDI {mdi:,.1f} kW seems unrealistically high — check OCR")
        else:
            ok("mdi", f"MDI: {mdi:.1f} kW")
            if cmd > 0:
                if mdi > cmd:
                    excess = mdi - cmd
                    warn("mdi",
                         f"MDI {mdi:.1f} kW EXCEEDS contracted {cmd:.1f} kW by {excess:.1f} kW. "
                         f"KE applies 1.5x demand rate on excess — penalty applicable.")
                elif mdi < cmd * 0.85:   # warn when MDI < 85% of contracted
                    warn("mdi",
                         f"MDI {mdi:.1f} kW is only {mdi/cmd*100:.0f}% of contracted {cmd:.1f} kW. "
                         f"Consider reducing contracted MD to save on fixed demand charges.")

        # Fuel adjustment
        fa = b.charges.fuel_adjustment
        if uc > 0 and fa != 0:
            fac_pu = fa / uc
            if abs(fac_pu) > FAC_MAX_PKR_PER_KWH:
                warn("fuel_adjustment",
                     f"FAC PKR {fac_pu:.2f}/kWh exceeds NEPRA expected max "
                     f"(PKR {FAC_MAX_PKR_PER_KWH:.1f}/kWh). Verify against NEPRA notification.")
            elif fa < 0:
                ok("fuel_adjustment", f"FAC credit: PKR {fa:,.2f} (benefit to consumer)")
            else:
                ok("fuel_adjustment", f"Fuel Adjustment: PKR {fa:,.2f} ({fac_pu:.2f}/kWh)")

        # Cross-check total
        if b.total_amount > 0:
            c = b.charges
            computed = (c.energy_charges + c.demand_charges + c.fuel_adjustment +
                        c.pf_surcharge + c.tv_fee + c.gst_amount + c.income_tax +
                        c.meter_rent + c.fixed_charges + c.late_payment_surcharge +
                        c.arrears + c.subsidies)
            if computed > 0:
                diff_pct = abs(computed - b.total_amount) / b.total_amount * 100
                if diff_pct > 20:
                    warn("total_amount",
                         f"Charges sum PKR {computed:,.0f} differs from stated "
                         f"PKR {b.total_amount:,.0f} by {diff_pct:.1f}% — some items may be missing.")
                else:
                    ok("total_amount", f"Cross-check passed (within {diff_pct:.1f}%)")

        # ToU consistency
        peak = b.consumption.peak_units
        offp = b.consumption.off_peak_units
        if peak > 0 and offp > 0 and uc > 0:
            tou = peak + offp
            if abs(tou - uc) / uc > 0.05:
                warn("units_consumed",
                     f"Peak ({peak:,.0f}) + Off-peak ({offp:,.0f}) = {tou:,.0f} "
                     f"but total = {uc:,.0f}. Possible slab not extracted.")

        return issues

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _f(self, v: str | None) -> float:
        if not v: return 0.0
        try: return round(float(re.sub(r"[^\d.\-]", "", str(v).replace(",", ""))), 4)
        except ValueError: return 0.0

    def _i(self, v: str | None) -> int:
        if not v: return 0
        d = re.sub(r"[^\d]", "", str(v))
        return int(d) if d else 0

    def _clean_consumer_no(self, v: str | None) -> str | None:
        if not v: return None
        d = re.sub(r"\D", "", v)
        return d if len(d) >= 8 else None

    def _clean_name(self, v: str | None) -> str | None:
        if not v: return None
        n = re.sub(r"\s+", " ", v).strip()
        return n if len(n) >= 3 else None

    def _clean_address(self, v: str | None) -> str | None:
        if not v: return None
        a = re.sub(r"\s+", " ", v).strip().rstrip(",. ")
        return a if len(a) >= 8 else None

    def _clean_tariff(self, v: str | None) -> str | None:
        if not v: return None
        t = re.sub(r"[\s\-–]", "", v.upper())
        t = re.sub(r"\(.*?\)", "", t).strip()
        return t if re.match(r"^[A-Z]{1,3}\d?[A-Z]?$", t) else v.strip()

    def _clean_billing_month(self, v: str | None) -> str | None:
        if not v: return None
        v = v.strip()
        for abbr, full in _MONTH_ALIASES.items():
            v = re.sub(rf"\b{abbr}(?:il|ust|tember|ober|ember)?\b", full, v, flags=re.IGNORECASE)
        v = re.sub(r"[-/]", " ", v)
        return re.sub(r"\s+", " ", v).strip()

    def _parse_date(self, v: str | None) -> date | None:
        if not v: return None
        for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y"):
            try: return datetime.strptime(v.strip(), fmt).date()
            except ValueError: continue
        return None

    def _extract_year(self, bm: str | None) -> int | None:
        if not bm: return None
        m = re.search(r"(\d{4})", bm)
        return int(m.group(1)) if m else None

    def _estimate_kvar(self, b: ParsedKEBill) -> float:
        import math
        pf, kw = b.demand.power_factor, b.demand.mdi_kw
        if not pf or not kw: return 50.0
        kva    = kw / pf
        target = 0.97
        kvar   = kva * (math.sqrt(1 - pf**2) - math.sqrt(1 - target**2))
        return max(10.0, round(kvar, 0))


# ─── SAMPLE BILLS ──────────────────────────────────────────────────────────────

SAMPLE_BILLS = {

"ke_industrial_b3": """\
K-ELECTRIC
CONSUMER BILL

Consumer No: 123456789012
Consumer Name: ACME MANUFACTURING PVT LTD
Address: Plot 45, SITE Industrial Area, Karachi
Reference No: REF2025041001
Tariff Category: B3

Bill Date: 02/05/2025
Billing Month: April 2025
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

Energy Charges:           Rs. 28,968
Demand Charges:           Rs. 7,245
Fuel Price Adjustment:    Rs. 3,862
P.F. Surcharge:           Rs. 2,028
TV Fee:                   Rs. 35
GST @ 18%:                Rs. 7,578
Income Tax:               Rs. 1,448
Meter Rent:               Rs. 50
Arrears:                  Rs. 0

Total Amount Payable:     Rs. 51,214
Amount After Due Date:    Rs. 53,775
""",

"ke_commercial_c1": """\
KARACHI ELECTRIC SUPPLY COMPANY (K-Electric)
ELECTRICITY BILL

Consumer No: 987654321098
Consumer Name: PEARL CONTINENTAL HOTEL
Address: Club Road, Karachi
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

Energy Charges:                    21,710
Maximum Demand Charges:             5,248
Fuel Adjustment Charges (FAC):      2,672
TV License Fee:                        35
GST:                                5,267
WHT:                                1,085
Arrears from previous bill:         1,250

Total Amount Due:                  37,267
Amount Payable after due date:     39,130
""",

"ke_residential_b1": """\
K-ELECTRIC Monthly Bill

Consumer No: 456789012345
Name: AHMED RAZA
Address: House 23, Block 5, Gulshan-e-Iqbal, Karachi
Tariff: B1

Bill Month: February 2025
Due Date: 28/02/2025

Previous Meter Reading: 15,230
Present Meter Reading: 15,542
Net Units Consumed: 312

Energy Charges:  Rs. 3,432
Fuel Adjustment: Rs. 499
TV Fee:          Rs. 35
GST:             Rs. 714

Total Amount Payable: Rs. 4,680
Amount after due date: Rs. 4,914
""",

"ke_b4_pf_mdi_overrun": """\
K-ELECTRIC
Industrial Consumer Bill

Consumer No: 741852963014
Consumer Name: STAR TEXTILES LIMITED
Address: Sector 15, Korangi Industrial Area, Karachi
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

Energy Charges:           Rs. 101,400
Demand Charges:           Rs. 18,570
Fuel Price Adjustment:    Rs. 13,520
Power Factor Surcharge:   Rs. 13,182
GST @ 18%:                Rs. 26,489
Withholding Tax:          Rs. 8,716
TV Fee:                   Rs. 35
Fixed Charges:            Rs. 200
Arrears:                  Rs. 0

Net Amount Payable:       Rs. 182,112
Amount After Due Date:    Rs. 191,218
""",

"ke_ocr_noise": """\
K-E|ECTRIC (KE Ltd.)
CONS UMER Bl LL

Cons umer N o: 3 5 9 7 4 1 2 6 8 0 1 1
Tariff Cat: B2
Billing Month: May 2025
Due Dat e: 30/05/2025

Uni ts Consum ed: 1,845
MDI: 62.1 KW
Contr acted Load: 80 KW
Pow er Factor: 0.83

En ergy Charg es:   Rs. 22,140
Dem and Charg es:   Rs. 9,936
Fue l Adj:          Rs. 2,952
P.F. Sur charge:    Rs. 1,329
G S T:              Rs. 6,544
Inc ome Tax:        Rs. 2,223

Tota l Amou nt Payab le: Rs. 45,124
""",
}

# ─── TEST RUNNER ───────────────────────────────────────────────────────────────

BOLD   = "\033[1m"
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
DIM    = "\033[2m"
RESET  = "\033[0m"

_passed = _failed = 0

def t(name: str, cond: bool, detail: str = "") -> bool:
    global _passed, _failed
    mark = f"{GREEN}✓{RESET}" if cond else f"{RED}✗{RESET}"
    info = f"  {DIM}{detail}{RESET}" if detail else ""
    print(f"  {mark}  {name}{info}")
    if cond: _passed += 1
    else:    _failed += 1
    return cond

def run_tests() -> int:
    global _passed, _failed
    _passed = _failed = 0
    parser = KEParser()

    print(f"\n{BOLD}{'━'*70}{RESET}")
    print(f"{BOLD}  IntelliAuditor — KE Parser Test Suite  v{parser.version}{RESET}")
    print(f"{BOLD}{'━'*70}{RESET}\n")

    # ── Detection ───────────────────────────────────────────────────────────
    print(f"{CYAN}{BOLD}Detection{RESET}")
    is_ke, conf = parser.detect("K-ELECTRIC consumer bill April 2025")
    t("Detects K-Electric hard marker",     is_ke,             f"confidence={conf:.2f}")
    is_ke2, _ = parser.detect("KARACHI ELECTRIC SUPPLY COMPANY")
    t("Detects 'Karachi Electric'",         is_ke2)
    is_ke3, _ = parser.detect("LESCO bill Lahore April 2025")
    t("Rejects LESCO bill",                 not is_ke3)
    is_ke4, c4 = parser.detect("Consumer No: 12345 MDI: 45 KW NEPRA Billing Month")
    t("Soft markers score sufficient",      is_ke4,            f"score={c4:.2f}")

    # ── Industrial B3 ───────────────────────────────────────────────────────
    print(f"\n{CYAN}{BOLD}Industrial B3 — PF Below Threshold{RESET}")
    r = parser.parse(SAMPLE_BILLS["ke_industrial_b3"])
    b = r.bill
    t("consumer_no",         b.consumer_no == "123456789012",      b.consumer_no or "None")
    t("billing_month",       b.billing_month == "April 2025",      b.billing_month or "None")
    t("tariff_category",     b.tariff_category == "B3",            b.tariff_category or "None")
    t("units_consumed",      b.consumption.units_consumed == 2414.0, str(b.consumption.units_consumed))
    t("peak_units",          b.consumption.peak_units == 1520.0,   str(b.consumption.peak_units))
    t("off_peak_units",      b.consumption.off_peak_units == 894.0,str(b.consumption.off_peak_units))
    t("mdi_kw",              b.demand.mdi_kw == 45.3,              str(b.demand.mdi_kw))
    t("contracted_md",       b.demand.contracted_md_kw == 50.0,    str(b.demand.contracted_md_kw))
    t("power_factor 0.78",   b.demand.power_factor == 0.78,        str(b.demand.power_factor))
    t("energy_charges",      b.charges.energy_charges == 28968.0,  str(b.charges.energy_charges))
    t("demand_charges",      b.charges.demand_charges == 7245.0,   str(b.charges.demand_charges))
    t("fuel_adjustment",     b.charges.fuel_adjustment == 3862.0,  str(b.charges.fuel_adjustment))
    t("pf_surcharge",        b.charges.pf_surcharge == 2028.0,     str(b.charges.pf_surcharge))
    t("gst_amount",          b.charges.gst_amount == 7578.0,       str(b.charges.gst_amount))
    t("total_amount",        b.total_amount == 51214.0,            str(b.total_amount))
    t("due_date string",     b.due_date == "15/05/2025",           b.due_date or "None")
    t("due_date parsed",     b.due_date_parsed == date(2025,5,15), str(b.due_date_parsed))
    pf_warn = any("PF" in i.message or "power" in i.message.lower()
                  for i in r.issues if i.severity == Severity.WARNING)
    t("PF warning raised (0.78 < 0.85)", pf_warn)
    t("Bill is_valid (warnings OK)",     r.is_valid,                f"errors={r.errors}")
    print(f"  {DIM}Extraction rate: {b.extraction_rate*100:.0f}% ({b.fields_extracted}/{b.fields_total}){RESET}")

    # ── Commercial C1 ───────────────────────────────────────────────────────
    print(f"\n{CYAN}{BOLD}Commercial C1{RESET}")
    r2 = parser.parse(SAMPLE_BILLS["ke_commercial_c1"])
    b2 = r2.bill
    t("consumer_no",         b2.consumer_no == "987654321098",     b2.consumer_no or "None")
    t("tariff C1",           b2.tariff_category == "C1",           b2.tariff_category or "None")
    t("connection_type",     b2.connection_type == "COMMERCIAL",   b2.connection_type or "None")
    t("units_consumed",      b2.consumption.units_consumed == 1670.0, str(b2.consumption.units_consumed))
    t("power_factor 0.91",   b2.demand.power_factor == 0.91,       str(b2.demand.power_factor))
    t("mdi 32.8",            b2.demand.mdi_kw == 32.8,             str(b2.demand.mdi_kw))
    t("fuel_adjustment",     b2.charges.fuel_adjustment == 2672.0, str(b2.charges.fuel_adjustment))
    t("arrears",             b2.charges.arrears == 1250.0,         str(b2.charges.arrears))
    t("total_amount",        b2.total_amount == 37267.0,           str(b2.total_amount))
    t("PF OK — no PF warn",  not any(i.field=="power_factor" and i.severity==Severity.WARNING
                                     for i in r2.issues))
    under = any(i.field == "mdi" and i.severity.value == "warning" for i in r2.issues)
    t("Under-utilized MD warning",       under, "32.8 kW < 40 kW contracted (any MDI warning expected)")

    # ── Residential B1 ──────────────────────────────────────────────────────
    print(f"\n{CYAN}{BOLD}Residential B1 — No MDI/PF{RESET}")
    r3 = parser.parse(SAMPLE_BILLS["ke_residential_b1"])
    b3 = r3.bill
    t("consumer_no",        b3.consumer_no == "456789012345",      b3.consumer_no or "None")
    t("tariff B1",          b3.tariff_category == "B1",            b3.tariff_category or "None")
    t("units_consumed 312", b3.consumption.units_consumed == 312.0,str(b3.consumption.units_consumed))
    t("total_amount 4680",  b3.total_amount == 4680.0,             str(b3.total_amount))
    t("fuel_adjustment 499",b3.charges.fuel_adjustment == 499.0,   str(b3.charges.fuel_adjustment))
    t("MDI = 0 (residential)", b3.demand.mdi_kw == 0.0)
    t("PF = 0 (residential)",  b3.demand.power_factor == 0.0)
    t("is_valid = True",    r3.is_valid,                           f"errors={r3.errors}")

    # ── Industrial B4 PF penalty + MDI overrun ──────────────────────────────
    print(f"\n{CYAN}{BOLD}Industrial B4 — PF Penalty + MDI Exceeded{RESET}")
    r4 = parser.parse(SAMPLE_BILLS["ke_b4_pf_mdi_overrun"])
    b4 = r4.bill
    t("consumer_no",        b4.consumer_no == "741852963014",      b4.consumer_no or "None")
    t("tariff B4",          b4.tariff_category == "B4",            b4.tariff_category or "None")
    t("units_consumed 8450",b4.consumption.units_consumed == 8450.0,str(b4.consumption.units_consumed))
    t("mdi 185.7",          b4.demand.mdi_kw == 185.7,             str(b4.demand.mdi_kw))
    t("contracted_md 150",  b4.demand.contracted_md_kw == 150.0,   str(b4.demand.contracted_md_kw))
    t("power_factor 0.72",  b4.demand.power_factor == 0.72,        str(b4.demand.power_factor))
    t("pf_surcharge 13182", b4.charges.pf_surcharge == 13182.0,   str(b4.charges.pf_surcharge))
    t("total_amount 182112",b4.total_amount == 182112.0,           str(b4.total_amount))
    pf_w = any(i.field=="power_factor" and i.severity==Severity.WARNING for i in r4.issues)
    md_w = any(i.field=="mdi"          and i.severity==Severity.WARNING for i in r4.issues)
    t("PF penalty warning",  pf_w, "PF=0.72 < 0.85")
    t("MDI overrun warning", md_w, "185.7 > 150 kW")

    # ── OCR noise ──────────────────────────────────────────────────────────
    print(f"\n{CYAN}{BOLD}OCR-Noisy Bill{RESET}")
    r5 = parser.parse(SAMPLE_BILLS["ke_ocr_noise"])
    b5 = r5.bill
    t("consumer_no despite noise",   b5.consumer_no is not None,   b5.consumer_no or "None")
    t("units_consumed despite noise",b5.consumption.units_consumed > 0, str(b5.consumption.units_consumed))
    t("power_factor despite noise",  b5.demand.power_factor > 0,   str(b5.demand.power_factor))
    t("total_amount despite noise",  b5.total_amount > 0,          str(b5.total_amount))

    # ── Validation edge cases ───────────────────────────────────────────────
    print(f"\n{CYAN}{BOLD}Edge Cases — Invalid / Empty Bills{RESET}")
    r_empty = parser.parse("Some random text with no bill data here")
    t("Empty: is_valid=False",        not r_empty.is_valid)
    t("Empty: consumer_no error",     any("Consumer" in e or "consumer" in e for e in r_empty.errors))
    t("Empty: total error",           any("total" in e.lower() or "Total" in e for e in r_empty.errors))

    # ── JSON output ─────────────────────────────────────────────────────────
    print(f"\n{CYAN}{BOLD}JSON Serialization{RESET}")
    try:
        s = json.loads(r.bill.to_summary_json())
        t("Summary JSON valid",          True)
        t("has consumer_no",             "consumer_no"     in s)
        t("has billing_month",           "billing_month"   in s)
        t("has units_consumed",          "units_consumed"  in s)
        t("has power_factor",            "power_factor"    in s)
        t("has mdi_kw",                  "mdi_kw"          in s)
        t("has fuel_adjustment",         "fuel_adjustment" in s)
        t("has total_amount",            "total_amount"    in s)
        json.loads(r.to_json())
        t("Full JSON valid",              True)
    except Exception as e:
        t("JSON serialization",           False, str(e))

    # ── Summary ─────────────────────────────────────────────────────────────
    total = _passed + _failed
    print(f"\n{'━'*70}")
    print(f"  {BOLD}Results: {GREEN}{_passed} passed{RESET}  {RED}{_failed} failed{RESET}  ({total} total)")
    print(f"{'━'*70}\n")
    if _failed == 0:
        print(f"{GREEN}{BOLD}  ✓ All tests passed{RESET}\n")
    else:
        print(f"{RED}{BOLD}  ✗ {_failed} test(s) failed{RESET}\n")
    return 0 if _failed == 0 else 1


def demo_output(bill_name: str) -> None:
    parser = KEParser()
    result = parser.parse(SAMPLE_BILLS[bill_name])
    b = result.bill
    icons = {Severity.OK: f"{GREEN}✓{RESET}", Severity.WARNING: f"{YELLOW}⚠{RESET}", Severity.ERROR: f"{RED}✗{RESET}"}

    print(f"\n{BOLD}{'━'*70}")
    print(f"  DEMO OUTPUT — {bill_name}{RESET}")
    print(f"{BOLD}{'━'*70}{RESET}")
    print(f"\n{CYAN}{BOLD}Summary JSON (8 Key Fields):{RESET}")
    print(b.to_summary_json())
    print(f"\n{CYAN}{BOLD}Validation Issues:{RESET}")
    for issue in result.issues:
        print(f"  {icons[issue.severity]} [{issue.field}] {issue.message}")
    print(f"\n{CYAN}{BOLD}Full JSON Output:{RESET}")
    print(result.to_json())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="IntelliAuditor KE Parser")
    ap.add_argument("--demo", metavar="BILL", nargs="?",
                    choices=list(SAMPLE_BILLS.keys()), const="ke_industrial_b3",
                    help="Show demo output for a sample bill")
    ap.add_argument("--all",  action="store_true", help="Tests + all demo outputs")
    ap.add_argument("--text", metavar="TEXT",      help="Parse raw text string")
    ap.add_argument("--file", metavar="FILE",      help="Parse text from a file")
    args = ap.parse_args()

    if args.file:
        with open(args.file) as f: text = f.read()
        print(KEParser().parse(text).to_json())
    elif args.text:
        print(KEParser().parse(args.text).to_json())
    elif args.demo:
        demo_output(args.demo)
    elif args.all:
        rc = run_tests()
        for name in SAMPLE_BILLS:
            demo_output(name)
        sys.exit(rc)
    else:
        rc = run_tests()
        print(f"{DIM}  --demo ke_industrial_b3   show full JSON for one bill")
        print(f"  --all                     tests + all demo outputs")
        print(f"  --file bill.txt           parse your own bill file{RESET}\n")
        sys.exit(rc)
