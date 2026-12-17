"""Independent verification of the generated dataset. Run: python3 verify_dataset.py

Checks, for EVERY row:
  1. final 'APR: x%' line in the response equals the stored ground truth
  2. ground truth equals an independent recomputation (scipy brentq on raw cash flows)
  3. every number in the prompt text agrees with the loan metadata (amount, tenure, rate,
     fee, insurance, other charges, GST stated explicitly in the right direction)
  4. arithmetic printed inside the response adds up exactly (step 1 and step 3)
Dataset-level: no duplicate prompts, no prompt shared between splits, no loan shared
between splits, train contains only styles 0-4, test_template only style 5.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

DATA = Path(__file__).parent / "data" / "all_with_metadata.jsonl"
df = pd.read_json(DATA, lines=True)
fails = []


def fail(row, msg):
    fails.append((row["id"], msg))


def inr_num(x):
    x = int(round(x))
    s = str(abs(x))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        g = []
        while len(head) > 2:
            g.insert(0, head[-2:])
            head = head[:-2]
        if head:
            g.insert(0, head)
        s = ",".join(g + [tail])
    return s


def nums_in(text):
    """All numbers in text (Indian-grouped or plain, with decimals)."""
    return [float(t.replace(",", "")) for t in re.findall(r"\d[\d,]*\.?\d*", text)]


def independent_apr(row):
    p, n = row["principal"], int(row["months"])
    # recompute everything from raw loan terms, without importing apr_engine
    if row["fee_type"] == "pct":
        fee = int(p * row["fee_value"] / 100 + 0.5)
    elif row["fee_type"] == "flat":
        fee = int(row["fee_value"] + 0.5)
    else:
        fee = 0
    gst = int(fee * 0.18 + 0.5) if (row["gst_on_fee"] and fee > 0) else 0
    net = p - fee - gst - row["insurance"] - row["other_charges"]
    if row["rate_type"] == "reducing_annual":
        r = row["rate_pct"] / 1200
        emi = p * r / (1 - (1 + r) ** -n)
    elif row["rate_type"] == "flat_annual":
        emi = (p + p * row["rate_pct"] / 100 * n / 12) / n
    else:
        emi = (p + p * row["rate_pct"] / 100 * n) / n
    cf = np.array([net] + [-emi] * n)
    f = lambda i: float(np.sum(cf / (1 + i) ** np.arange(n + 1)))
    return brentq(f, 1e-9, 5.0, xtol=1e-14) * 1200, net


from generator import RESP


def expected_band(apr):
    return ("low" if apr < 12 else "moderate" if apr < 24 else "high" if apr < 36
            else "very_high" if apr < 60 else "extreme")


YES_GST = {"+ 18% GST", "plus 18% GST", "GST @18% extra", "ऊपर से 18% GST", "upar se 18% GST"}
NO_GST = {"inclusive of GST", "GST included", "all taxes included", "GST सहित", "सभी टैक्स शामिल", "sab tax included"}

for _, row in df.iterrows():
    p, resp = row["prompt"], row["response"]

    # 1. response APR line == ground truth
    m = re.search(r"APR: ([\d.]+)%\s*$", resp)
    if not m or abs(float(m.group(1)) - row["gt_apr"]) > 1e-9:
        fail(row, "final APR line mismatch")

    # 1b. verdict sentence matches the band of the DISPLAYED apr
    shown = float(m.group(1)) if m else -1
    verdict_line = next((l for l in resp.split("\n") if l.startswith(RESP[row["lang"]]["verdict"])), "")
    if verdict_line != RESP[row["lang"]]["verdict"] + RESP[row["lang"]]["bands"][expected_band(shown)]:
        fail(row, "verdict does not match displayed APR")
    if row["gt_band"] != expected_band(row["gt_apr"]):
        fail(row, "gt_band mismatch")

    # 2. independent recomputation
    apr, net = independent_apr(row)
    if abs(round(apr, 2) - row["gt_apr"]) > 0.0101:
        fail(row, "gt_apr {} vs independent {:.4f}".format(row["gt_apr"], apr))
    if int(net) != row["gt_net_disbursed"]:
        fail(row, "net disbursed mismatch")

    # 3. numbers in the prompt agree with metadata
    pn = nums_in(p)
    need = [row["principal"], float(row["months"]), row["rate_pct"]]
    if row["fee_type"] != "none":
        need.append(row["fee_value"])
    if row["insurance"] > 0:
        need.append(row["insurance"])
    if row["other_charges"] > 0:
        need.append(row["other_charges"])
    for v in need:
        if not any(abs(v - x) < 1e-9 for x in pn):
            fail(row, "prompt missing number {}".format(v))
    has_yes = any(s in p for s in YES_GST)
    has_no = any(s in p for s in NO_GST)
    if row["fee_type"] == "none":
        if has_yes or has_no:
            fail(row, "GST wording present without a fee")
    elif row["gst_on_fee"] and not (has_yes and not has_no):
        fail(row, "GST should be stated as extra")
    elif (not row["gst_on_fee"]) and not (has_no and not has_yes):
        fail(row, "GST should be stated as included")

    # 4. printed arithmetic
    lines = resp.split("\n")
    s1 = next(l for l in lines if l.startswith(("1.",)))
    if " - " in s1 and "=" in s1:
        vals = [float(v.replace(",", "")) for v in re.findall(r"₹([\d,]+)", s1)]
        if abs(vals[0] - sum(vals[1:-1]) - vals[-1]) > 1e-9:
            fail(row, "step-1 arithmetic")
    s3 = next(l for l in lines if l.startswith("3."))
    v3 = [float(v.replace(",", "")) for v in re.findall(r"₹([\d,]+)", s3)]
    if abs(v3[0] - v3[1] - v3[2]) > 1e-9:
        fail(row, "step-3 arithmetic")
    if v3[2] != row["gt_total_cost"]:
        fail(row, "total cost mismatch")

# dataset-level checks
dups = df.prompt.duplicated().sum()
if dups:
    fails.append(("dataset", "{} duplicate prompts".format(dups)))
share = df.groupby("prompt").split.nunique()
if (share > 1).any():
    fails.append(("dataset", "prompt shared across splits"))
lk = ["principal", "months", "rate_type", "rate_pct", "fee_type", "fee_value",
      "gst_on_fee", "insurance", "other_charges"]
if (df.groupby(lk).split.nunique() > 1).any():
    fails.append(("dataset", "loan shared across splits"))
if not set(df[df.split == "train"]["style"]) <= {0, 1, 2, 3, 4}:
    fails.append(("dataset", "train has a held-out style"))
if set(df[df.split == "test_template"]["style"]) != {5}:
    fails.append(("dataset", "test_template styles wrong"))

print("rows checked: {}".format(len(df)))
print("failures    : {}".format(len(fails)))
for f in fails[:25]:
    print("  ", f)
sys.exit(1 if fails else 0)
