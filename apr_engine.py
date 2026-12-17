"""AsliByaaj APR engine: the single source of truth for every label in the dataset.

Convention (verified against RBI's own worked example, see tests):
  * Cash flow at t=0 is the NET disbursed amount (loan minus every upfront charge).
  * Then N equal monthly instalments (EMI) are paid.
  * APR = monthly IRR * 12  (nominal annualisation), computed with the UNROUNDED EMI.
RBI's illustration (Rs 20,000, 15% reducing, 24 months, Rs 400 charges) gives 17.07%,
and this engine reproduces it.

Three loan structures are supported:
  reducing_annual : stated rate is % per YEAR on the reducing balance (standard EMI)
  flat_annual     : stated rate is % per YEAR on the ORIGINAL principal
  flat_monthly    : stated rate is % per MONTH on the ORIGINAL principal

Upfront charges (all deducted from the disbursed amount):
  processing fee (percent of loan or flat rupees, optionally + 18% GST),
  insurance premium, other charges (documentation, verification, ...).
Fee and GST are rounded half-up to whole rupees, so every displayed amount adds up exactly.

Verdict bands are OUR OWN descriptive heuristic, not an RBI classification.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

GST_RATE = 0.18


@dataclass(frozen=True)
class Loan:
    principal: float
    months: int
    rate_type: str            # reducing_annual | flat_annual | flat_monthly
    rate_pct: float           # percent; per year for *_annual, per month for flat_monthly
    fee_type: str = "none"    # none | pct | flat
    fee_value: float = 0.0    # percent of principal, or rupees
    gst_on_fee: bool = False  # True: 18% GST charged on top of the fee
    insurance: float = 0.0
    other_charges: float = 0.0


def _rupee(x: float) -> float:
    """Round half up to a whole rupee (lenders bill whole rupees)."""
    return float(int(x + 0.5))


def _emi_reducing(p: float, annual_pct: float, n: int) -> float:
    r = annual_pct / 100.0 / 12.0
    if r == 0:
        return p / n
    return p * r / (1.0 - (1.0 + r) ** (-n))


def monthly_irr(net: float, emi: float, n: int) -> float:
    """Solve net = sum_{t=1..n} emi/(1+i)^t for the monthly rate i (bisection, robust)."""
    if not (0 < net < emi * n):
        raise ValueError("net disbursed must be positive and below total repaid")
    lo, hi = 0.0, 5.0
    for _ in range(300):
        mid = (lo + hi) / 2.0
        pv = emi * (1.0 - (1.0 + mid) ** (-n)) / mid if mid > 0 else emi * n
        if pv > net:
            lo = mid        # PV too high -> rate must be larger
        else:
            hi = mid
    return (lo + hi) / 2.0


def compute(loan: Loan) -> dict:
    p, n = float(loan.principal), int(loan.months)

    if loan.fee_type == "pct":
        fee_base = _rupee(p * loan.fee_value / 100.0)
    elif loan.fee_type == "flat":
        fee_base = _rupee(loan.fee_value)
    else:
        fee_base = 0.0
    fee_gst = _rupee(fee_base * GST_RATE) if (loan.gst_on_fee and fee_base > 0) else 0.0
    fee_total = fee_base + fee_gst
    upfront = fee_total + loan.insurance + loan.other_charges
    net = p - upfront

    if loan.rate_type == "reducing_annual":
        emi = _emi_reducing(p, loan.rate_pct, n)
        stated_annual_equiv = loan.rate_pct
    elif loan.rate_type == "flat_annual":
        emi = (p + p * loan.rate_pct / 100.0 * n / 12.0) / n
        stated_annual_equiv = loan.rate_pct
    elif loan.rate_type == "flat_monthly":
        emi = (p + p * loan.rate_pct / 100.0 * n) / n
        stated_annual_equiv = loan.rate_pct * 12.0
    else:
        raise ValueError("unknown rate_type {!r}".format(loan.rate_type))

    total_repaid = emi * n
    i = monthly_irr(net, emi, n)
    apr = i * 12.0 * 100.0

    return {
        "principal": p, "months": n,
        "fee_base": fee_base, "fee_gst": fee_gst, "fee_total": fee_total,
        "insurance": float(loan.insurance), "other": float(loan.other_charges),
        "upfront_total": upfront, "net_disbursed": net,
        "emi": emi, "total_repaid": total_repaid,
        "total_interest": total_repaid - p,
        "total_cost": total_repaid - net,
        "apr_pct": apr,
        "stated_annual_equiv_pct": stated_annual_equiv,
        "apr_gap_pct": apr - stated_annual_equiv,
    }


def band(apr_pct: float) -> str:
    """Our own descriptive bands (NOT an RBI classification)."""
    if apr_pct < 12:
        return "low"
    if apr_pct < 24:
        return "moderate"
    if apr_pct < 36:
        return "high"
    if apr_pct < 60:
        return "very_high"
    return "extreme"


def loan_to_dict(loan: Loan) -> dict:
    return asdict(loan)
