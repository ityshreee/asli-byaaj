"""Score the v2 extractor end to end.

model output (JSON of loan terms)  ->  apr_engine  ->  APR   vs   ground-truth APR.

Usage:  python3 evaluate_extract.py predictions.jsonl     # lines {"id","output"}
        python3 evaluate_extract.py --selftest            # gold JSON must score 100%
Sets: test_in, test_template, test_stress (v1 ground truth) + test_wild (v2, unseen layouts).
Reports: valid-JSON %, every field exact %, APR within 0.5pp / 0.05pp, MAE, band acc, net exact.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from apr_engine import Loan, band, compute

ROOT = Path(__file__).parent / "data"
FIELDS = ["principal", "months", "rate_type", "rate_pct", "fee_type", "fee_value", "gst_on_fee",
          "insurance", "other_charges"]
SPLITS = ["test_in", "test_template", "test_stress", "test_wild"]


def load_truth(root=ROOT):
    a = pd.read_json(root / "all_with_metadata.jsonl", lines=True)
    a = a[a.split.isin(SPLITS)]
    w = pd.read_json(root / "test_wild.jsonl", lines=True)
    cols = ["id", "split", "lang", "prompt"] + FIELDS + ["gt_apr", "gt_band", "gt_net_disbursed"]
    return pd.concat([a[cols], w[cols]], ignore_index=True)


def parse_terms(text):
    """First {...} block in the text -> dict of the 9 fields, or None."""
    m = re.search(r"\{.*?\}", str(text), re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {k: d[k] for k in FIELDS}
    except Exception:
        return None


def same(a, b):
    if isinstance(b, str):
        return a == b
    if isinstance(b, bool):
        return a is b or a == b
    try:
        return abs(float(a) - float(b)) < 1e-9
    except Exception:
        return False


def score(truth, outputs):
    rows = []
    for r in truth.itertuples():
        d = parse_terms(outputs.get(r.id, ""))
        rec = {"id": r.id, "split": r.split, "lang": r.lang, "rate_type": r.rate_type,
               "valid": d is not None, "fields_exact": False, "apr": None, "err": float("nan"),
               "band_ok": False, "net_ok": False}
        if d is not None:
            rec["fields_exact"] = all(same(d[k], getattr(r, k)) for k in FIELDS)
            try:
                c = compute(Loan(float(d["principal"]), int(d["months"]), d["rate_type"], float(d["rate_pct"]),
                                 d["fee_type"], float(d["fee_value"]), bool(d["gst_on_fee"]),
                                 float(d["insurance"]), float(d["other_charges"])))
                apr = round(c["apr_pct"], 2)
                rec.update(apr=apr, err=abs(apr - r.gt_apr), band_ok=band(apr) == r.gt_band,
                           net_ok=int(c["net_disbursed"]) == r.gt_net_disbursed)
            except Exception:
                rec["valid"] = False
        rows.append(rec)
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (100 * (c - h), 100 * (c + h))


def summarize(s):
    def agg(g):
        return pd.Series({
            "n": len(g), "valid JSON %": round(100 * g.valid.mean(), 1),
            "all fields exact %": round(100 * g.fields_exact.mean(), 1),
            "APR within 0.5pp %": round(100 * (g.err <= 0.5).mean(), 1),
            "APR within 0.05pp %": round(100 * (g.err <= 0.05).mean(), 1),
            "95% CI (0.5pp)": "{:.1f}-{:.1f}".format(*wilson(int((g.err <= 0.5).sum()), len(g))),
            "MAE (pp)": round(g.err.mean(), 2) if g.err.notna().any() else float("nan"),
            "band acc %": round(100 * g.band_ok.mean(), 1), "net exact %": round(100 * g.net_ok.mean(), 1)})
    out = s.groupby("split").apply(agg, include_groups=False)
    out.loc["ALL"] = agg(s)
    return out


def report(s):
    print(summarize(s).to_string())
    print("\nPer language (APR within 0.5pp %):")
    print((100 * (s.err <= 0.5).groupby(s.lang).mean()).round(1).to_string())
    print("\nPer loan type (APR within 0.5pp %):")
    print((100 * (s.err <= 0.5).groupby(s.rate_type).mean()).round(1).to_string())


def main():
    truth = load_truth()
    if "--selftest" in sys.argv:
        gold = {r.id: json.dumps({k: getattr(r, k) for k in FIELDS}, default=lambda o: o.item()) for r in truth.itertuples()}
        report(score(truth, gold))
        return
    outs = {}
    for line in Path(sys.argv[1]).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            outs[d["id"]] = d["output"]
    miss = set(truth.id) - set(outs)
    if miss:
        print("WARNING: {} ids have no prediction (scored wrong)".format(len(miss)))
        truth = truth  # missing ids stay in the denominator
    report(score(truth, outs))


if __name__ == "__main__":
    main()
