"""AsliByaaj v2 dataset: "extract the loan terms, let verified code do the maths".

Target (completion) = a compact JSON of the loan terms. The APR is then computed by apr_engine,
so the end-to-end label stays exact. Prompts are made MESSIER than v1 so the extractor has to cope
with how real offers look: "1.5L", "50k", "2 years", "PF 2%", SMS / WhatsApp / spreadsheet layouts,
a stated EMI or an offer-validity line that must be IGNORED, light typos, lower-casing.

Outputs (data/):
  train_v2.parquet/.csv   prompt, completion   (1500 v1-style rows + 2500 messy rows)
  test_wild.jsonl         300 rows in 3 prompt layouts per language that NEVER appear in training
  stats_v2.json
No loan (parameter tuple) is shared with any v1 split or between v2 splits.
Run: python3 generator_v2.py
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict

import pandas as pd

from apr_engine import Loan, compute, band
from generator import OUT, inr_num, pg, r_int, sample_loan, loan_key

SEED = 7777

# ------------------------------------------------------------------ number / text formats
CUR_PRE = {"en": ["₹", "Rs ", "Rs. ", "INR ", ""], "hi": ["₹", "रु. ", ""], "hinglish": ["₹", "Rs ", "Rs. ", ""]}
CUR_SUF = {"en": ["", "", "", " rupees"], "hi": ["", "", " रुपये"], "hinglish": ["", "", " rupaye"]}
LAKH = {"en": ["lakh", "L", "lac"], "hi": ["लाख"], "hinglish": ["lakh", "L", "lac"]}


def money(v, lang, rng):
    v = int(round(v))
    kind = rng.choices(["indian", "western", "plain", "lakh", "k"], [40, 12, 12, 18, 18])[0]
    if kind == "lakh" and not (v >= 100000 and v % 1000 == 0):
        kind = "indian"
    if kind == "k" and not (v % 1000 == 0 and v < 100000):
        kind = "indian"
    if kind == "indian":
        s = inr_num(v)
    elif kind == "western":
        s = "{:,}".format(v)
    elif kind == "plain":
        s = str(v)
    elif kind == "lakh":
        w = rng.choice(LAKH[lang])
        s = "{:g}".format(round(v / 100000, 2)) + ("" if w == "L" else " ") + w
    else:
        s = str(v // 1000) + rng.choice(["k", "K"])
    pre, suf = rng.choice(CUR_PRE[lang]), rng.choice(CUR_SUF[lang])
    # a lakh/k figure with a spoken currency word reads naturally either way
    return pre + s + suf


TEN = {
    "en": ["{n} months", "{n} mths", "{n}M", "{n} EMIs", "{n} months tenure"],
    "hi": ["{n} महीने", "{n} माह", "{n} किस्तें"],
    "hinglish": ["{n} mahine", "{n} months", "{n}M", "{n} EMIs"],
}
TEN_Y = {"en": ["{y} year", "{y} years", "{y}yr"], "hi": ["{y} साल"], "hinglish": ["{y} saal", "{y} year"]}

RATE = {
    "en": {
        "reducing_annual": ["{r}% per annum on reducing balance", "{r}% p.a. (reducing balance)", "{r}% reducing p.a.",
                            "interest {r}% yearly, reducing balance"],
        "flat_annual": ["{r}% flat per year", "{r}% p.a. flat", "flat rate {r}% per annum"],
        "flat_monthly": ["{r}% flat per month", "{r}% flat p.m.", "flat {r}% pm", "{r}% monthly flat"],
    },
    "hi": {
        "reducing_annual": ["{r}% सालाना (घटते बैलेंस पर)", "{r}% वार्षिक, रिड्यूसिंग बैलेंस"],
        "flat_annual": ["{r}% फ्लैट सालाना", "{r}% प्रति वर्ष फ्लैट"],
        "flat_monthly": ["{r}% प्रति माह फ्लैट", "{r}% मासिक फ्लैट"],
    },
    "hinglish": {
        "reducing_annual": ["{r}% per annum reducing balance par", "{r}% p.a. reducing", "{r}% saalana (reducing balance)"],
        "flat_annual": ["{r}% flat per year", "{r}% saalana flat"],
        "flat_monthly": ["{r}% flat per month", "{r}% flat pm", "{r}% mahina flat"],
    },
}
FEE_PCT = {"en": ["{x}% processing fee", "processing fee {x}%", "{x}% PF", "{x}% of the loan as processing fee"],
           "hi": ["{x}% प्रोसेसिंग फीस", "प्रोसेसिंग फीस {x}%"],
           "hinglish": ["{x}% processing fee", "processing fee {x}%", "loan ka {x}% PF"]}
FEE_FLAT = {"en": ["{x} processing fee", "processing fee: {x}", "PF {x}"],
            "hi": ["{x} प्रोसेसिंग फीस", "प्रोसेसिंग शुल्क: {x}"],
            "hinglish": ["{x} processing fee", "{x} ki processing fee", "PF {x}"]}
GST_YES = {"en": ["+ 18% GST", "+18% GST", "GST @18% extra", "plus 18% GST on the fee", "(18% GST additional)"],
           "hi": ["+ 18% GST", "ऊपर से 18% GST", "18% GST अलग से"],
           "hinglish": ["+ 18% GST", "upar se 18% GST", "18% GST alag se"]}
GST_NO = {"en": ["inclusive of GST", "GST included", "incl. GST", "all taxes included"],
          "hi": ["GST सहित", "सभी टैक्स शामिल", "(GST शामिल)"],
          "hinglish": ["GST included", "sab tax included", "GST shamil"]}
INS = {"en": ["{x} insurance premium", "loan-linked insurance of {x}", "insurance {x}"],
       "hi": ["{x} बीमा प्रीमियम", "{x} का लोन-लिंक्ड बीमा"],
       "hinglish": ["{x} ka insurance premium", "insurance {x}"]}
OTHER = {"en": ["{x} documentation charges", "{x} admin and verification charges", "other charges {x}"],
         "hi": ["{x} डॉक्यूमेंटेशन शुल्क", "{x} वेरिफिकेशन शुल्क"],
         "hinglish": ["{x} documentation charges", "{x} verification charges"]}
NONE = {"en": "none", "hi": "कोई नहीं", "hinglish": "koi nahi"}
DEDUCT = {"en": ["Charges are deducted upfront from the loan.", "All charges are cut from the amount disbursed."],
          "hi": ["सभी शुल्क लोन की रकम से पहले ही काट लिए जाते हैं।"],
          "hinglish": ["Saare charges disbursed amount mein se kat jaate hain."]}
EMI_X = {"en": ["EMI: {e}", "Monthly EMI approx {e}.", "You pay {e}/month."],
         "hi": ["EMI: {e}", "मासिक किस्त लगभग {e}।"],
         "hinglish": ["EMI: {e}", "Monthly EMI approx {e}."]}
NOISE_X = {"en": ["Offer valid till 31 Dec.", "No collateral needed.", "Disbursal in 10 minutes.", "T&C apply."],
           "hi": ["ऑफर 31 दिसंबर तक वैध है।", "कोई गारंटी नहीं चाहिए।", "10 मिनट में डिस्बर्सल।"],
           "hinglish": ["Offer 31 Dec tak valid hai.", "Koi collateral nahi chahiye.", "10 minute mein disbursal."]}

# ------------------------------------------------------------------ layouts
# {amt} {ten} {rate} {chg} {extra}.  TRAIN layouts and WILD (held-out) layouts are disjoint.
TRAIN_T = {
    "en": [
        "Hi, got this from a loan app - {amt}, {ten}. {rate}. {chg}. {extra}What's my actual APR?",
        "OFFER ALERT: {amt} instant personal loan. Tenure: {ten}. Rate: {rate}. Fees: {chg}. {extra}Is it worth it? Real APR?",
        "{amt} | {ten} | {rate} | {chg}\n{extra}apr?",
        "forwarded message: 'Get {amt} today. {rate}, {chg}. Repay over {ten}.' {extra}compute the true APR pls",
        "I need to compare loans. This one: principal {amt}; duration {ten}; interest {rate}; deductions at disbursal: {chg}. {extra}Tell me the effective APR.",
        "Bank A offers me {amt} for {ten} at {rate}, with {chg}. {extra}Should I take it? What is the true APR?",
    ],
    "hi": [
        "एक लोन ऐप से मिला ऑफर - {amt}, {ten}। {rate}। {chg}। {extra}मेरा असली APR क्या है?",
        "ऑफर अलर्ट: {amt} का इंस्टेंट पर्सनल लोन। अवधि: {ten}। दर: {rate}। शुल्क: {chg}। {extra}क्या यह ठीक है? असली APR बताइए।",
        "{amt} | {ten} | {rate} | {chg}\n{extra}apr?",
        "फॉरवर्ड किया गया मैसेज: 'आज ही {amt} पाएं। {rate}, {chg}। चुकाने की अवधि {ten}।' {extra}सही APR निकालिए।",
        "मुझे लोन की तुलना करनी है। यह वाला: मूलधन {amt}; अवधि {ten}; ब्याज {rate}; वितरण पर कटौती: {chg}। {extra}प्रभावी APR बताइए।",
        "बैंक A मुझे {amt} दे रहा है, {ten} के लिए, {rate} पर, {chg} के साथ। {extra}क्या लेना चाहिए? असली APR क्या है?",
    ],
    "hinglish": [
        "Ek loan app se yeh mila - {amt}, {ten}. {rate}. {chg}. {extra}Mera asli APR kya hai?",
        "OFFER ALERT: {amt} ka instant personal loan. Tenure: {ten}. Rate: {rate}. Fees: {chg}. {extra}Sahi hai kya? Real APR batao.",
        "{amt} | {ten} | {rate} | {chg}\n{extra}apr?",
        "forwarded message: 'Aaj hi {amt} pao. {rate}, {chg}. {ten} mein chukao.' {extra}true APR nikalo pls",
        "Mujhe loans compare karne hain. Yeh wala: principal {amt}; duration {ten}; interest {rate}; disbursal par deductions: {chg}. {extra}Effective APR batao.",
        "Bank A mujhe {amt} de raha hai, {ten} ke liye, {rate} par, {chg} ke saath. {extra}Lena chahiye? Asli APR kya hai?",
    ],
}
WILD_T = {
    "en": [
        "Agent on WhatsApp: you can get {amt} over {ten}, {rate}, {chg}. {extra}what APR is that really?",
        "SMS from lender: Pre-approved {amt}. {rate}. Fees: {chg}. Tenure {ten}. {extra}T&C apply. True APR?",
        "Principal={amt}; Tenor={ten}; Rate={rate}; Fees={chg}. {extra}Compute APR.",
    ],
    "hi": [
        "WhatsApp पर एजेंट ने बताया: {amt} मिल जाएगा, {ten} में, {rate}, {chg}। {extra}असल में APR कितना हुआ?",
        "लेंडर का SMS: {amt} प्री-अप्रूव्ड। {rate}। शुल्क: {chg}। अवधि {ten}। {extra}असली APR क्या है?",
        "मूलधन={amt}; अवधि={ten}; दर={rate}; शुल्क={chg}। {extra}APR निकालिए।",
    ],
    "hinglish": [
        "Agent ne WhatsApp pe bola: {amt} mil jayega, {ten} mein, {rate}, {chg}. {extra}asal mein APR kitna hua?",
        "Lender ka SMS: {amt} pre-approved. {rate}. Fees: {chg}. Tenure {ten}. {extra}Asli APR kya hai?",
        "Principal={amt}; Tenor={ten}; Rate={rate}; Fees={chg}. {extra}APR nikalo.",
    ],
}
TYPOS = {"processing": "procesing", "interest": "intrest", "insurance": "insurence", "documentation": "documentaion"}


def build(lang, loan, c, rng, templates):
    """returns (prompt, tokens) - tokens are the exact strings that carry each loan term."""
    tok = []
    amt = money(loan.principal, lang, rng)
    tok.append(amt)
    if loan.months % 12 == 0 and rng.random() < 0.35:
        ten = rng.choice(TEN_Y[lang]).format(y=loan.months // 12)
    else:
        ten = rng.choice(TEN[lang]).format(n=loan.months)
    tok.append(ten)
    rate = rng.choice(RATE[lang][loan.rate_type]).format(r=pg(loan.rate_pct))
    tok.append(rate)
    parts = []
    if loan.fee_type == "pct":
        f = rng.choice(FEE_PCT[lang]).format(x=pg(loan.fee_value))
    elif loan.fee_type == "flat":
        f = rng.choice(FEE_FLAT[lang]).format(x=money(loan.fee_value, lang, rng))
    else:
        f = ""
    if f:
        g = rng.choice(GST_YES[lang] if loan.gst_on_fee else GST_NO[lang])
        parts.append(f + " " + g)
        tok += [f, g]
    if loan.insurance > 0:
        s = rng.choice(INS[lang]).format(x=money(loan.insurance, lang, rng))
        parts.append(s)
        tok.append(s)
    if loan.other_charges > 0:
        s = rng.choice(OTHER[lang]).format(x=money(loan.other_charges, lang, rng))
        parts.append(s)
        tok.append(s)
    rng.shuffle(parts)
    chg = ", ".join(parts) if parts else NONE[lang]
    extra = ""
    if parts and rng.random() < 0.5:
        extra += rng.choice(DEDUCT[lang]) + " "
    if rng.random() < 0.35:                    # a correct EMI that the model must NOT use as an input
        extra += rng.choice(EMI_X[lang]).format(e=money(r_int(c["emi"]), lang, rng)) + " "
    if rng.random() < 0.25:                    # irrelevant numbers
        extra += rng.choice(NOISE_X[lang]) + " "
    p = rng.choice(templates[lang]).format(amt=amt, ten=ten, rate=rate, chg=chg, extra=extra)
    if lang != "hi" and rng.random() < 0.2:
        for a, b in TYPOS.items():
            if rng.random() < 0.5:
                p = p.replace(a, b)
                tok = [t.replace(a, b) for t in tok]
    if rng.random() < 0.15:
        p = p.lower()
    return p, tok


def terms_json(loan: Loan) -> str:
    d = {"principal": int(loan.principal), "months": int(loan.months), "rate_type": loan.rate_type,
         "rate_pct": float(loan.rate_pct), "fee_type": loan.fee_type, "fee_value": float(loan.fee_value),
         "gst_on_fee": bool(loan.gst_on_fee), "insurance": float(loan.insurance),
         "other_charges": float(loan.other_charges)}
    return json.dumps(d, ensure_ascii=False)


def row_loan(r):
    return Loan(float(r.principal), int(r.months), r.rate_type, float(r.rate_pct), r.fee_type,
                float(r.fee_value), bool(r.gst_on_fee), float(r.insurance), float(r.other_charges))


def make(name, n, rng, used, templates, prompts_seen):
    langs = ["en"] * 4 + ["hinglish"] * 3 + ["hi"] * 3
    rows = []
    while len(rows) < n:
        loan = sample_loan(rng)
        k = loan_key(loan)
        if k in used:
            continue
        lang = rng.choice(langs)
        c = compute(loan)
        p, tok = build(lang, loan, c, rng, templates)
        assert all(t.lower() in p.lower() for t in tok), (p, tok)
        if p in prompts_seen:
            continue
        used.add(k)
        prompts_seen.add(p)
        rows.append({"id": "{}-{:05d}".format(name, len(rows)), "split": name, "lang": lang, "prompt": p,
                     "completion": terms_json(loan), **asdict(loan),
                     "gt_net_disbursed": r_int(c["net_disbursed"]), "gt_apr": round(c["apr_pct"], 2),
                     "gt_band": band(round(c["apr_pct"], 2)), "naive_apr": c["stated_annual_equiv_pct"]})
    return rows


def main():
    meta = pd.read_json(OUT / "all_with_metadata.jsonl", lines=True)
    used = {loan_key(row_loan(r)) for r in meta.itertuples()}
    seen = set(meta.prompt)
    rng = random.Random(SEED)

    # 1500 v1-style rows (original loans, original prompts) for continuity ...
    t1 = meta[meta.split == "train"].sample(1500, random_state=SEED)
    old = pd.DataFrame({"prompt": t1.prompt.values, "completion": [terms_json(row_loan(r)) for r in t1.itertuples()],
                        "lang": t1.lang.values})
    # ... + 2500 messy rows on fresh loans
    noisy = pd.DataFrame(make("train_v2", 2500, rng, used, TRAIN_T, seen))
    wild = pd.DataFrame(make("test_wild", 300, rng, used, WILD_T, seen))

    tr = pd.concat([old[["prompt", "completion"]], noisy[["prompt", "completion"]]]).sample(frac=1, random_state=SEED)
    tr = tr.reset_index(drop=True)
    tr.to_parquet(OUT / "train_v2.parquet", index=False)
    tr.to_csv(OUT / "train_v2.csv", index=False)
    wild.to_json(OUT / "test_wild.jsonl", orient="records", lines=True, force_ascii=False)

    # integrity: every completion reproduces the engine's APR; no prompt/loan leakage
    for r in noisy.itertuples():
        d = json.loads(r.completion)
        assert abs(round(compute(Loan(**d))["apr_pct"], 2) - r.gt_apr) < 0.0101
    assert tr.prompt.is_unique
    stats = {"train_v2_rows": len(tr), "messy_rows": len(noisy), "v1_style_rows": len(old),
             "test_wild_rows": len(wild), "wild_by_lang": wild.lang.value_counts().to_dict(),
             "wild_by_rate_type": wild.rate_type.value_counts().to_dict()}
    (OUT / "stats_v2.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    for r in noisy.head(4).itertuples():
        print("\nPROMPT :", r.prompt, "\nTARGET :", r.completion)
    for r in wild.head(3).itertuples():
        print("\nWILD   :", r.prompt, "\nTARGET :", r.completion)


if __name__ == "__main__":
    main()
