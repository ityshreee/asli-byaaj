"""AsliByaaj pipeline: offer text -> (fine-tuned model) JSON terms -> exact APR + worked answer.

  python3 asli_pipeline.py --json '{"principal":...}' --lang en     # render from terms
Library use:  explain(terms_dict_or_json_text, lang)  -> the full step-by-step answer, every number exact.
The model only EXTRACTS; apr_engine (verified against RBI's example) does all the arithmetic.
"""
import argparse
import json
import re

from apr_engine import Loan, compute
from generator import build_response


def detect_lang(text: str) -> str:
    if re.search(r"[ऀ-ॿ]", text):
        return "hi"
    return "hinglish" if re.search(r"\b(mahine|kitna|hai|nahi|saal|ka|ki|par)\b", text, re.I) else "en"


def explain(terms, lang="en"):
    if isinstance(terms, str):
        terms = json.loads(re.search(r"\{.*?\}", terms, re.S).group(0))
    loan = Loan(float(terms["principal"]), int(terms["months"]), terms["rate_type"], float(terms["rate_pct"]),
                terms["fee_type"], float(terms["fee_value"]), bool(terms["gst_on_fee"]),
                float(terms["insurance"]), float(terms["other_charges"]))
    return build_response(lang, loan, compute(loan))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--lang", default="en", choices=["en", "hi", "hinglish"])
    a = ap.parse_args()
    print(explain(a.json, a.lang))
