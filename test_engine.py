"""Tests for the APR engine. Run: python3 test_engine.py"""

import random

import numpy as np
from scipy.optimize import brentq

from apr_engine import Loan, compute, band


def independent_apr(c: dict) -> float:
    """Different algorithm (scipy brentq on the full cash-flow vector) as a cross-check."""
    cfs = np.array([c["net_disbursed"]] + [-c["emi"]] * c["months"])
    f = lambda i: float(np.sum(cfs / (1.0 + i) ** np.arange(len(cfs))))
    return brentq(f, 1e-9, 5.0, xtol=1e-14) * 12 * 100


def test_rbi_worked_example():
    # RBI KFS circular (15 Apr 2024) Annex: Rs 20,000, 15% reducing, 24 months,
    # charges Rs 400 (Rs 160 processing + Rs 240 insurance), net disbursed 19,600,
    # published APR 17.07%.
    c = compute(Loan(20000, 24, "reducing_annual", 15.0,
                     fee_type="flat", fee_value=160, gst_on_fee=False,
                     insurance=240))
    assert abs(c["net_disbursed"] - 19600) < 1e-9
    assert round(c["apr_pct"], 2) == 17.07, c["apr_pct"]
    assert round(c["emi"]) == 970


def test_reducing_no_charges_equals_stated_rate():
    for rate in (9.0, 12.0, 18.5, 24.0, 36.0):
        c = compute(Loan(100000, 18, "reducing_annual", rate))
        assert abs(c["apr_pct"] - rate) < 1e-6


def test_flat_rate_is_much_costlier_than_it_sounds():
    # Classic: 1% flat per month for 12 months is NOT 12% a year
    c = compute(Loan(50000, 12, "flat_monthly", 1.0))
    assert c["stated_annual_equiv_pct"] == 12.0
    assert 20.0 < c["apr_pct"] < 23.0, c["apr_pct"]
    assert c["emi"] == (50000 + 50000 * 0.01 * 12) / 12


def test_fees_raise_apr_monotonically():
    base = Loan(50000, 12, "reducing_annual", 20.0)
    a0 = compute(base)["apr_pct"]
    a1 = compute(Loan(50000, 12, "reducing_annual", 20.0, "pct", 2.0, True))["apr_pct"]
    a2 = compute(Loan(50000, 12, "reducing_annual", 20.0, "pct", 4.0, True))["apr_pct"]
    assert a0 < a1 < a2


def test_gst_makes_it_costlier():
    no_gst = compute(Loan(50000, 12, "flat_annual", 14.0, "pct", 3.0, False))
    gst = compute(Loan(50000, 12, "flat_annual", 14.0, "pct", 3.0, True))
    assert gst["apr_pct"] > no_gst["apr_pct"]
    assert abs(gst["fee_gst"] - 0.18 * 1500) < 1e-9


def test_matches_independent_solver_on_random_loans():
    rng = random.Random(7)
    worst = 0.0
    for _ in range(5000):
        loan = Loan(
            principal=rng.choice(range(5000, 500001, 500)),
            months=rng.choice([3, 6, 9, 12, 18, 24, 36, 48, 60]),
            rate_type=rng.choice(["reducing_annual", "flat_annual", "flat_monthly"]),
            rate_pct=round(rng.uniform(0.5, 3.0), 2) if False else 0.0,
        )
        rt = loan.rate_type
        rate = (round(rng.uniform(9, 36), 2) if rt == "reducing_annual"
                else round(rng.uniform(6, 20), 2) if rt == "flat_annual"
                else round(rng.uniform(0.8, 3.0), 2))
        loan = Loan(loan.principal, loan.months, rt, rate,
                    fee_type=rng.choice(["none", "pct", "flat"]),
                    fee_value=round(rng.uniform(0.5, 5.0), 2) if rng.random() < .5 else rng.choice([199, 499, 999, 1500]),
                    gst_on_fee=rng.random() < .5,
                    insurance=rng.choice([0, 0, 500, 1200, 2500]),
                    other_charges=rng.choice([0, 0, 250, 750]))
        # keep fee_type/fee_value coherent
        if loan.fee_type == "pct" and loan.fee_value > 5:
            continue
        c = compute(loan)
        if c["net_disbursed"] <= 0:
            continue
        diff = abs(c["apr_pct"] - independent_apr(c))
        worst = max(worst, diff)
        assert diff < 1e-6, (loan, diff)
    print("   worst disagreement vs scipy brentq: {:.2e} pp".format(worst))


def test_bands():
    assert band(8) == "low" and band(18) == "moderate" and band(30) == "high"
    assert band(48) == "very_high" and band(95) == "extreme"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("\nall {} tests passed".format(len(tests)))
