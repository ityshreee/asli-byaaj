"""AsliByaaj dataset generator.

Every answer is computed by apr_engine (exact, code-verified), never written by an LLM.

Splits
  train         3000 rows, prompt styles 0-4, parameters from the normal range
  test_in        400 rows, styles 0-4, NEW loans never seen in train
  test_template  300 rows, style 5 (a prompt layout that never appears in train)
  test_stress    150 rows, out-of-range loans (long/short tenures, extreme rates)

No loan (exact parameter tuple) appears in more than one split.
Run:  python3 generator.py
"""

from __future__ import annotations

import json
import random
import re
import statistics
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from apr_engine import Loan, compute, band

OUT = Path(__file__).parent / "data"
SEED = 2026

# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------


def inr_num(x) -> str:
    """Indian digit grouping: 1250000 -> 12,50,000"""
    x = int(round(x))
    s = str(abs(x))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups + [tail])
    return ("-" if x < 0 else "") + s


def inr(x) -> str:
    return "₹" + inr_num(x)


def pg(x) -> str:
    return "{:g}".format(x)


def r_int(x: float) -> int:
    return int(x + 0.5)


# ----------------------------------------------------------------------------------
# loan sampling
# ----------------------------------------------------------------------------------


def sample_loan(rng: random.Random, stress: bool = False) -> Loan:
    rate_type = rng.choices(["reducing_annual", "flat_annual", "flat_monthly"], [40, 25, 35])[0]
    # 25% "prime" loans (bank-style: modest reducing rate, tiny fees) so the cheap end of the
    # APR range is well covered; without them fees push almost every sampled offer expensive.
    prime = (not stress) and rng.random() < 0.25
    if prime:
        rate_type = "reducing_annual"
    for _ in range(100):
        if stress:
            if rng.random() < 0.5:
                P = rng.randrange(500000, 1000001, 25000)
            else:
                P = rng.randrange(2000, 5000, 250)
            n = rng.choice([2, 72, 84])
            if rate_type == "reducing_annual":
                rate = round(rng.uniform(37, 48) * 4) / 4
            elif rate_type == "flat_annual":
                rate = round(rng.uniform(21, 30) * 4) / 4
            else:
                rate = round(rng.uniform(3.1, 4.5) * 20) / 20
        else:
            t = rng.random()
            if t < 0.5:
                P = rng.randrange(5000, 50001, 1000)
            elif t < 0.85:
                P = rng.randrange(55000, 200001, 5000)
            else:
                P = rng.randrange(210000, 500001, 10000)
            n = rng.choices([3, 4, 6, 8, 9, 10, 12, 15, 18, 24, 30, 36, 48, 60],
                            [3, 2, 6, 2, 3, 2, 14, 3, 7, 9, 3, 9, 3, 3])[0]
            if rate_type == "reducing_annual":
                rate = round(rng.uniform(9, 36) * 4) / 4
            elif rate_type == "flat_annual":
                rate = round(rng.uniform(6, 20) * 4) / 4
            else:
                rate = round(rng.uniform(0.8, 3.0) * 20) / 20

        if prime:
            rate = round(rng.uniform(8, 16) * 4) / 4
            ft = rng.choices(["none", "pct"], [40, 60])[0]
            fv = rng.choice([0.25, 0.5, 0.75, 1, 1.5]) if ft == "pct" else 0
            gst = ft != "none" and rng.random() < 0.6
            ins = int(round(P * 0.5 / 100 / 10) * 10) if rng.random() < 0.1 else 0
            other = rng.choice([250, 500]) if rng.random() < 0.15 else 0
        else:
            ft = rng.choices(["none", "pct", "flat"], [15, 55, 30])[0]
            if ft == "pct":
                fv = rng.choice([0.5, 1, 1.5, 2, 2.25, 2.5, 3, 3.5, 4, 4.5, 5])
            elif ft == "flat":
                fv = rng.choice([99, 149, 199, 299, 399, 499, 699, 999, 1499, 1999, 2499])
            else:
                fv = 0
            gst = ft != "none" and rng.random() < 0.6
            ins = 0
            if rng.random() < 0.3:
                ins = int(round(P * rng.choice([0.5, 0.75, 1, 1.5, 2, 2.5, 3]) / 100 / 10) * 10)
            other = rng.choice([150, 250, 350, 500, 750, 1000]) if rng.random() < 0.3 else 0

        loan = Loan(float(P), n, rate_type, float(rate), ft, float(fv), gst, float(ins), float(other))
        c = compute(loan)
        cap = 600 if stress else 400
        if c["net_disbursed"] >= 0.6 * P and c["apr_pct"] <= cap:
            return loan
    raise RuntimeError("could not sample a sane loan")


# ----------------------------------------------------------------------------------
# prompt text (English / Hindi / Hinglish)
# ----------------------------------------------------------------------------------

CUR = {  # currency styles, one chosen per prompt
    "en": ["₹{}", "Rs {}", "INR {}"],
    "hi": ["₹{}", "{} रुपये"],
    "hinglish": ["₹{}", "Rs {}", "{} rupaye"],
}

PH = {
    "en": {
        "tenure": ["{n} months", "{n} monthly EMIs", "{n} EMIs", "a {n}-month term"],
        "reducing_annual": ["{r}% per annum on reducing balance", "{r}% p.a. (reducing balance)",
                            "interest at {r}% a year, reducing balance"],
        "flat_annual": ["{r}% flat per year", "a flat interest rate of {r}% p.a.", "{r}% p.a. flat"],
        "flat_monthly": ["{r}% flat per month", "just {r}% per month, flat", "flat {r}% monthly interest"],
        "fee_pct": ["{x}% processing fee", "processing fee of {x}% of the loan", "{x}% processing charge"],
        "fee_flat": ["{x} processing fee", "a processing fee of {x}"],
        "gst_yes": ["+ 18% GST", "plus 18% GST on the fee", "GST @18% extra"],
        "gst_no": ["inclusive of GST", "GST included", "all taxes included"],
        "ins": ["{x} insurance premium", "loan-linked insurance of {x}"],
        "other": ["{x} documentation charges", "{x} verification and admin charges"],
        "none": "none",
        "join": ", ",
        "deduct": ["Charges are deducted from the amount disbursed.",
                   "All charges are cut from the loan amount at disbursal.",
                   "The charges are deducted upfront from the loan."],
    },
    "hi": {
        "tenure": ["{n} महीने", "{n} EMI", "{n} मासिक किस्तें"],
        "reducing_annual": ["{r}% सालाना (घटते बैलेंस पर)", "{r}% वार्षिक ब्याज, रिड्यूसिंग बैलेंस पर"],
        "flat_annual": ["{r}% फ्लैट सालाना", "{r}% प्रति वर्ष फ्लैट"],
        "flat_monthly": ["{r}% प्रति माह फ्लैट", "सिर्फ {r}% मासिक फ्लैट ब्याज"],
        "fee_pct": ["{x}% प्रोसेसिंग फीस", "लोन का {x}% प्रोसेसिंग शुल्क"],
        "fee_flat": ["{x} प्रोसेसिंग फीस", "{x} का प्रोसेसिंग शुल्क"],
        "gst_yes": ["+ 18% GST", "ऊपर से 18% GST"],
        "gst_no": ["GST सहित", "सभी टैक्स शामिल"],
        "ins": ["{x} बीमा प्रीमियम", "{x} का लोन-लिंक्ड बीमा"],
        "other": ["{x} डॉक्यूमेंटेशन शुल्क", "{x} वेरिफिकेशन शुल्क"],
        "none": "कोई नहीं",
        "join": ", ",
        "deduct": ["सभी शुल्क लोन की रकम से पहले ही काट लिए जाते हैं।",
                   "शुल्क वितरित राशि में से काटे जाते हैं।"],
    },
    "hinglish": {
        "tenure": ["{n} mahine", "{n} EMIs", "{n} monthly kisten"],
        "reducing_annual": ["{r}% per annum reducing balance par", "{r}% saalana interest (reducing balance)"],
        "flat_annual": ["{r}% flat per year", "{r}% p.a. flat"],
        "flat_monthly": ["{r}% flat per month", "sirf {r}% monthly flat interest"],
        "fee_pct": ["{x}% processing fee", "loan ka {x}% processing charge"],
        "fee_flat": ["{x} processing fee", "{x} ki processing fee"],
        "gst_yes": ["+ 18% GST", "upar se 18% GST"],
        "gst_no": ["GST included", "sab tax included"],
        "ins": ["{x} ka insurance premium", "{x} ka loan-linked insurance"],
        "other": ["{x} documentation charges", "{x} verification charges"],
        "none": "koi nahi",
        "join": ", ",
        "deduct": ["Saare charges loan amount se pehle hi kaat liye jaate hain.",
                   "Charges disbursed amount mein se kat jaate hain."],
    },
}

# Prompt layouts. Styles 0-4 appear in train; style 5 is held out for test_template.
STYLES = {
    "en": [
        "I got a loan offer: {amt} for {ten}. Interest: {rate}. Charges: {chg}. {ded}What is the real APR?",
        "Offer details - loan {amt}, tenure {ten}, {rate}, charges: {chg}. {ded}Calculate the true annual cost (APR) and tell me if this loan is expensive.",
        "Dear customer, you are pre-approved for a personal loan of {amt}! Repay in {ten}. {Rate}. Charges: {chg}. {ded}Apply now!\n\nHow much APR am I really paying?",
        "Loan amount: {amt}\nTenure: {ten}\nInterest rate: {rate}\nCharges: {chg}\n{dednote}\nGive me the APR and the total cost of this loan.",
        "My friend says this loan is cheap: {amt}, {ten}, {rate}. Charges: {chg}. {ded}Is he right? Work out the real APR.",
        "A lending app shows: \"{amt} in {ten}. {Rate}. Charges: {chg}.\" {ded}Break down what I actually receive, what I repay in total, and the APR.",
    ],
    "hi": [
        "मुझे एक लोन ऑफर मिला है: {amt}, {ten} के लिए। ब्याज: {rate}। शुल्क: {chg}। {ded}असली APR क्या है?",
        "ऑफर की जानकारी - लोन {amt}, अवधि {ten}, {rate}, शुल्क: {chg}। {ded}इसका सही सालाना खर्च (APR) निकालिए और बताइए कि यह लोन महंगा है या नहीं।",
        "प्रिय ग्राहक, आपके लिए {amt} का पर्सनल लोन पहले से मंज़ूर है! चुकाने की अवधि: {ten}। {Rate}। शुल्क: {chg}। {ded}अभी अप्लाई करें!\n\nइसमें मैं असल में कितना APR दे रहा हूँ?",
        "लोन राशि: {amt}\nअवधि: {ten}\nब्याज दर: {rate}\nशुल्क: {chg}\n{dednote}\nइस लोन का APR और कुल खर्च बताइए।",
        "मेरे दोस्त का कहना है कि यह लोन सस्ता है: {amt}, {ten}, {rate}। शुल्क: {chg}। {ded}क्या वह सही है? असली APR निकालिए।",
        "एक लोन ऐप में लिखा है: \"{amt}, {ten}। {Rate}। शुल्क: {chg}।\" {ded}मुझे असल में कितना मिलेगा, कुल कितना चुकाना होगा और APR क्या है, यह समझाइए।",
    ],
    "hinglish": [
        "Mujhe ek loan offer mila hai: {amt}, {ten} ke liye. Interest: {rate}. Charges: {chg}. {ded}Asli APR kya hai?",
        "Offer details - loan {amt}, tenure {ten}, {rate}, charges: {chg}. {ded}Sahi saalana kharcha (APR) nikalo aur batao ki loan mehenga hai ya nahi.",
        "Dear customer, aapke liye {amt} ka personal loan pre-approved hai! Chukane ki avadhi: {ten}. {Rate}. Charges: {chg}. {ded}Abhi apply karein!\n\nMain asal mein kitna APR de raha hoon?",
        "Loan amount: {amt}\nTenure: {ten}\nInterest rate: {rate}\nCharges: {chg}\n{dednote}\nIs loan ka APR aur total cost batao.",
        "Mere dost ka kehna hai ki yeh loan sasta hai: {amt}, {ten}, {rate}. Charges: {chg}. {ded}Kya woh sahi hai? Asli APR nikalo.",
        "Ek lending app mein likha hai: \"{amt}, {ten}. {Rate}. Charges: {chg}.\" {ded}Mujhe asal mein kitna milega, total kitna chukana padega aur APR kya hai, samjhao.",
    ],
}
TRAIN_STYLES = [0, 1, 2, 3, 4]
TEMPLATE_HOLDOUT_STYLE = 5


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def build_prompt(lang: str, style: int, loan: Loan, rng: random.Random) -> str:
    ph = PH[lang]
    cf = rng.choice(CUR[lang])
    money = lambda v: cf.format(inr_num(v))

    ten = rng.choice(ph["tenure"]).format(n=loan.months)
    rate = rng.choice(ph[loan.rate_type]).format(r=pg(loan.rate_pct))

    parts = []
    if loan.fee_type != "none":
        if loan.fee_type == "pct":
            fee = rng.choice(ph["fee_pct"]).format(x=pg(loan.fee_value))
        else:
            fee = rng.choice(ph["fee_flat"]).format(x=money(loan.fee_value))
        # the GST status is ALWAYS stated explicitly so the label is unambiguous
        fee += " " + rng.choice(ph["gst_yes"] if loan.gst_on_fee else ph["gst_no"])
        parts.append(fee)
    if loan.insurance > 0:
        parts.append(rng.choice(ph["ins"]).format(x=money(loan.insurance)))
    if loan.other_charges > 0:
        parts.append(rng.choice(ph["other"]).format(x=money(loan.other_charges)))
    rng.shuffle(parts)
    chg = ph["join"].join(parts) if parts else ph["none"]

    ded = rng.choice(ph["deduct"]) if parts else ""
    note_word = "नोट: " if lang == "hi" else "Note: "
    return STYLES[lang][style].format(
        amt=money(loan.principal), ten=ten, rate=rate, Rate=_cap(rate), chg=chg,
        ded=(ded + " ") if ded else "",
        dednote=(note_word + ded) if ded else "",
    )


# ----------------------------------------------------------------------------------
# response text
# ----------------------------------------------------------------------------------

RESP = {
    "en": {
        "intro": "Let me work out the true cost of this loan.",
        "fee": "processing fee {v}", "gst": "GST on fee {v}",
        "ins": "insurance premium {v}", "other": "other charges {v}",
        "s1": "1. Money you actually receive: {body}",
        "s1_none": "no upfront charges, so you receive the full {P}.",
        "s2": "2. Monthly EMI: {emi}. Total you repay over {n} months: {tr}.",
        "s3": "3. Real cost of borrowing: {tr} - {net} = {cost}.",
        "s4": "4. APR (annualised IRR on the cash you actually receive, the RBI Key Facts Statement method): {apr}%.",
        "rtxt": {"flat_annual": "{r}% flat per year", "flat_monthly": "{r}% flat per month"},
        "note_flat": "Note: \"{rtxt}\" adds up to {S}% a year on the original amount, but you repay in monthly EMIs while interest is charged on the full original amount, so the real rate is {apr}% - about {ratio}x that figure.",
        "note_charges": "Note: the stated {r}% is only the interest rate; the upfront charges add about {gap} percentage points, so the real annual cost is {apr}%.",
        "note_none": "Note: with no extra charges, the APR equals the stated interest rate.",
        "verdict": "Verdict: ",
        "bands": {
            "low": "this is a low-cost loan (APR under 12%).",
            "moderate": "moderate cost (APR 12-24%).",
            "high": "high cost (APR 24-36%) - compare other lenders before accepting.",
            "very_high": "very expensive (APR 36-60%) - think twice and compare before accepting.",
            "extreme": "extremely expensive (APR above 60%) - avoid it unless you have no alternative, and verify that the lender is a regulated entity.",
        },
    },
    "hi": {
        "intro": "आइए इस लोन की असली लागत निकालते हैं।",
        "fee": "प्रोसेसिंग फीस {v}", "gst": "फीस पर GST {v}",
        "ins": "बीमा प्रीमियम {v}", "other": "अन्य शुल्क {v}",
        "s1": "1. आपको असल में मिलने वाली रकम: {body}",
        "s1_none": "कोई शुरुआती शुल्क नहीं, इसलिए पूरे {P} मिलते हैं।",
        "s2": "2. मासिक EMI: {emi}। {n} महीनों में कुल चुकाई जाने वाली रकम: {tr}।",
        "s3": "3. उधार की असली लागत: {tr} - {net} = {cost}।",
        "s4": "4. APR (आपको असल में मिली रकम पर सालाना IRR, RBI की Key Facts Statement विधि): {apr}%।",
        "rtxt": {"flat_annual": "{r}% सालाना फ्लैट", "flat_monthly": "{r}% प्रति माह फ्लैट"},
        "note_flat": "ध्यान दें: \"{rtxt}\" मूल रकम पर सालाना {S}% बनता है, लेकिन आप हर महीने EMI चुकाते हैं जबकि ब्याज पूरी मूल रकम पर लगता है, इसलिए असली दर {apr}% है - इस आँकड़े से लगभग {ratio} गुना।",
        "note_charges": "ध्यान दें: बताया गया {r}% सिर्फ़ ब्याज दर है; शुरुआती शुल्क इसमें लगभग {gap} प्रतिशत अंक जोड़ देते हैं, इसलिए असली सालाना लागत {apr}% है।",
        "note_none": "ध्यान दें: कोई अतिरिक्त शुल्क नहीं है, इसलिए APR बताई गई ब्याज दर के बराबर है।",
        "verdict": "निष्कर्ष: ",
        "bands": {
            "low": "यह कम लागत वाला लोन है (APR 12% से कम)।",
            "moderate": "लागत मध्यम है (APR 12-24%)।",
            "high": "लागत ज़्यादा है (APR 24-36%) - मंज़ूर करने से पहले दूसरे लेंडर्स से तुलना करें।",
            "very_high": "यह बहुत महंगा लोन है (APR 36-60%) - सोच-समझकर फ़ैसला करें और तुलना ज़रूर करें।",
            "extreme": "यह बेहद महंगा लोन है (APR 60% से ऊपर) - कोई और विकल्प न हो तभी लें, और पक्का करें कि लेंडर एक नियामक संस्था (regulated entity) है।",
        },
    },
    "hinglish": {
        "intro": "Chaliye is loan ki asli cost nikalte hain.",
        "fee": "processing fee {v}", "gst": "fee par GST {v}",
        "ins": "insurance premium {v}", "other": "other charges {v}",
        "s1": "1. Aapko asal mein milne wali raqam: {body}",
        "s1_none": "koi upfront charge nahi, isliye poore {P} milte hain.",
        "s2": "2. Monthly EMI: {emi}. {n} mahino mein total chukane wali raqam: {tr}.",
        "s3": "3. Udhaar ki asli cost: {tr} - {net} = {cost}.",
        "s4": "4. APR (aapko asal mein mili raqam par saalana IRR, RBI Key Facts Statement method): {apr}%.",
        "rtxt": {"flat_annual": "{r}% flat per year", "flat_monthly": "{r}% flat per month"},
        "note_flat": "Dhyan dein: \"{rtxt}\" original raqam par saalana {S}% banta hai, lekin aap har mahine EMI chukate ho jabki interest poori original raqam par lagta hai, isliye asli rate {apr}% hai - is figure se lagbhag {ratio} guna.",
        "note_charges": "Dhyan dein: bataya gaya {r}% sirf interest rate hai; upfront charges isme lagbhag {gap} percentage points jod dete hain, isliye asli saalana cost {apr}% hai.",
        "note_none": "Dhyan dein: koi extra charge nahi hai, isliye APR bataye gaye interest rate ke barabar hai.",
        "verdict": "Verdict: ",
        "bands": {
            "low": "yeh kam cost wala loan hai (APR 12% se kam).",
            "moderate": "cost medium hai (APR 12-24%).",
            "high": "cost zyada hai (APR 24-36%) - accept karne se pehle doosre lenders se compare karo.",
            "very_high": "yeh bahut mehenga loan hai (APR 36-60%) - soch-samajh kar decide karo aur compare zaroor karo.",
            "extreme": "yeh behad mehenga loan hai (APR 60% se upar) - koi aur option na ho tabhi lo, aur check karo ki lender regulated entity hai.",
        },
    },
}


def build_response(lang: str, loan: Loan, c: dict) -> str:
    R = RESP[lang]
    net = r_int(c["net_disbursed"])
    emi = r_int(c["emi"])
    tr = r_int(c["total_repaid"])
    cost = tr - net
    apr = "{:.2f}".format(c["apr_pct"])

    parts = []
    if c["fee_base"] > 0:
        parts.append(R["fee"].format(v=inr(c["fee_base"])))
        if c["fee_gst"] > 0:
            parts.append(R["gst"].format(v=inr(c["fee_gst"])))
    if c["insurance"] > 0:
        parts.append(R["ins"].format(v=inr(c["insurance"])))
    if c["other"] > 0:
        parts.append(R["other"].format(v=inr(c["other"])))
    if parts:
        body = "{} - {} = {}.".format(inr(loan.principal), " - ".join(parts), inr(net))
    else:
        body = R["s1_none"].format(P=inr(loan.principal))

    if loan.rate_type.startswith("flat"):
        S = pg(round(c["stated_annual_equiv_pct"], 2))
        note = R["note_flat"].format(
            rtxt=R["rtxt"][loan.rate_type].format(r=pg(loan.rate_pct)), S=S, apr=apr,
            ratio="{:.1f}".format(c["apr_pct"] / c["stated_annual_equiv_pct"]))
    elif c["upfront_total"] > 0:
        note = R["note_charges"].format(r=pg(loan.rate_pct), gap="{:.2f}".format(c["apr_gap_pct"]), apr=apr)
    else:
        note = R["note_none"]

    lines = [
        R["intro"], "",
        R["s1"].format(body=body),
        R["s2"].format(emi=inr(emi), n=loan.months, tr=inr(tr)),
        R["s3"].format(tr=inr(tr), net=inr(net), cost=inr(cost)),
        R["s4"].format(apr=apr),
        "", note,
        R["verdict"] + R["bands"][band(round(c["apr_pct"], 2))],
        "", "APR: {}%".format(apr),
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------
# dataset assembly
# ----------------------------------------------------------------------------------


def loan_key(loan: Loan):
    return tuple(asdict(loan).values())


def make_split(name, n, rng, used, langs, styles, stress=False):
    lang_cycle = [l for l, w in langs.items() for _ in range(w)]
    rows = []
    while len(rows) < n:
        loan = sample_loan(rng, stress=stress)
        k = loan_key(loan)
        if k in used:
            continue
        used.add(k)
        lang = rng.choice(lang_cycle)
        style = rng.choice(styles)
        c = compute(loan)
        prompt = build_prompt(lang, style, loan, rng)
        response = build_response(lang, loan, c)
        rows.append({
            "id": "{}-{:05d}".format(name, len(rows)),
            "split": name, "lang": lang, "style": style,
            "prompt": prompt, "response": response,
            **asdict(loan),
            "gt_net_disbursed": r_int(c["net_disbursed"]),
            "gt_emi": r_int(c["emi"]),
            "gt_total_repaid": r_int(c["total_repaid"]),
            "gt_total_cost": r_int(c["total_repaid"]) - r_int(c["net_disbursed"]),
            "gt_apr": round(c["apr_pct"], 2),
            "gt_band": band(round(c["apr_pct"], 2)),
            "naive_apr": c["stated_annual_equiv_pct"],
        })
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    used = set()
    langs = {"en": 4, "hinglish": 3, "hi": 3}
    splits = [
        make_split("train", 3000, rng, used, langs, TRAIN_STYLES),
        make_split("test_in", 400, rng, used, langs, TRAIN_STYLES),
        make_split("test_template", 300, rng, used, {"en": 1, "hinglish": 1, "hi": 1}, [TEMPLATE_HOLDOUT_STYLE]),
        make_split("test_stress", 150, rng, used, {"en": 1, "hinglish": 1, "hi": 1}, TRAIN_STYLES, stress=True),
    ]
    df = pd.DataFrame([r for s in splits for r in s])
    df.to_json(OUT / "all_with_metadata.jsonl", orient="records", lines=True, force_ascii=False)

    # Upload-ready file for Adaption: ONLY prompt + response columns
    tr = df[df.split == "train"][["prompt", "response"]].reset_index(drop=True)
    tr.to_csv(OUT / "train.csv", index=False)
    tr.to_parquet(OUT / "train.parquet", index=False)
    tr.to_json(OUT / "train.jsonl", orient="records", lines=True, force_ascii=False)
    for name in ("test_in", "test_template", "test_stress"):
        df[df.split == name].to_json(OUT / (name + ".jsonl"), orient="records", lines=True, force_ascii=False)

    # headline statistics (also the "why this matters" numbers for the write-up)
    stats = {"rows": df.groupby("split").size().to_dict(),
             "by_lang": df.groupby(["split", "lang"]).size().unstack(fill_value=0).to_dict("index"),
             "by_rate_type": df[df.split == "train"].groupby("rate_type").size().to_dict()}
    t = df[df.split == "train"]
    stats["train_apr_quantiles"] = {str(q): round(float(t.gt_apr.quantile(q)), 2)
                                    for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    stats["train_band_share"] = {k: round(v, 3) for k, v in t.gt_band.value_counts(normalize=True).items()}
    err = (t.gt_apr - t.naive_apr).abs()
    stats["naive_advertised_rate_mean_abs_error_pp"] = {
        "all": round(float(err.mean()), 2),
        **{k: round(float(err[t.rate_type == k].mean()), 2) for k in t.rate_type.unique()}}
    fl = t[t.rate_type.str.startswith("flat")]
    stats["flat_loans_true_apr_over_1_5x_advertised_share"] = round(float((fl.gt_apr > 1.5 * fl.naive_apr).mean()), 3)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
