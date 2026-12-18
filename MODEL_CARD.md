---
license: apache-2.0
language: [en, hi]
base_model: Qwen/Qwen3.5-2B
library_name: peft
tags: [finance, india, apr, rbi, loan, json-extraction, lora]
---

# AsliByaaj (असली ब्याज): Indian loan APR extractor

A small LoRA adapter (Qwen3.5-2B) that reads a loan offer in **English, Hindi or Hinglish** and outputs the loan terms as JSON. A deterministic calculator (`apr_engine.py`) then computes the **true APR by the RBI Key Facts Statement method** (monthly IRR x 12 on the NET disbursed amount, after fee, GST on fee, insurance and other upfront charges). The model never does the maths: it only extracts the 9 terms (principal, months, rate_type, rate_pct, fee_type, fee_value, gst_on_fee, insurance, other_charges).

Why it matters: in our data, the advertised rate understates the true APR by about 11.7 pp on average and 22.6 pp for "x% flat per month" offers (v1 training split).

## Use
```python
import json, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel
base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, "Ityyy/asli-byaaj-qwen3.5-2b-lora")
tok = AutoTokenizer.from_pretrained("Ityyy/asli-byaaj-qwen3.5-2b-lora")
# prompt = raw offer text only; chat template with enable_thinking=False; greedy decoding
```
Then pass the JSON to `apr_engine.compute(Loan(**terms))` or `asli_pipeline.explain(terms, lang)` from the GitHub repo. **Load with `AutoModelForImageTextToText`**: the text-only class silently ignores the adapter ("missing adapter keys").

## Results (our scorer, `evaluate_extract.py`; greedy decoding)
All numbers below were produced by `kaggle_eval_v2.py`. The baseline is the untuned base model with the schema instruction and 2 few-shot examples.

**Expanded out-of-generator hand-written offers (`test_hand2.jsonl`, n=40: EN / HI / Hinglish, written outside our generator)**

| | valid JSON | all fields exact | APR within 0.5pp (95% CI) | MAE pp | band acc | net exact |
|---|---|---|---|---|---|---|
| base + few-shot | 97.5% | 45.0% | 67.5% (52.0-79.9) | 2.29 | 87.5% | 57.5% |
| **this adapter** | 97.5% | **87.5%** | **95.0% (83.5-98.6)** | **0.04** | **97.5%** | **95.0%** |

- Per language (APR within 0.5pp): `en` 64.3 → **92.9**, `hi` 76.9 → **92.3**, `hinglish` 61.5 → **100.0**
- Per loan type (APR within 0.5pp): `flat_annual` 66.7 → **100.0**, `flat_monthly` 64.3 → **92.9**, `reducing_annual` 70.0 → **95.0**

**Held-out sets from our generator (n=400: 100 each of test_in, test_template, test_stress, test_wild; test_wild uses layouts unseen in training)**

| | valid JSON | all fields exact | APR within 0.5pp (95% CI) | MAE pp | band acc | net exact |
|---|---|---|---|---|---|---|
| base + few-shot | 96.0% | 53.5% | 70.2% (65.6-74.5) | 4.34 | 86.0% | 59.2% |
| **this adapter** | 100% | 99.8% | 100% (99.0-100) | 0.00 | 100% | 100% |

Base per loan type (APR within 0.5pp): flat_annual 69.5, flat_monthly 57.4, reducing 78.6. Adapter: 100 on all three; 100 on en / hi / hinglish.

**Initial hand-written offers outside our generator (n=19, small; written by the author with AI assistance, truth computed by the APR engine)**

| | valid JSON | all fields exact | APR within 0.5pp (95% CI) | MAE pp | band acc | net exact |
|---|---|---|---|---|---|---|
| base + few-shot | 100% | 42.1% | 68.4% (46.0-84.6) | 0.76 | 89.5% | 63.2% |
| **this adapter** | 94.7% | 89.5% | 89.5% (68.6-97.1) | 1.80 | 84.2% | 94.7% |

## Limitations (please read)
- The 400-row result is on **synthetic data from our own generator**; training loss reached about 0, so the model has learned this task family very well. The hand-written out-of-generator sets (`test_hand.jsonl`, n=19, and `test_hand2.jsonl`, n=40) are synthetic messages written outside the generator rather than scraped live lender PDFs; expect lower accuracy on real lender messages.
- Scope: monthly EMIs, upfront charges only. No moratorium, prepayment, late fees, floating rates or irregular schedules.
- Verdict bands (<12 low, 12-24 moderate, 24-36 high, 36-60 very high, >=60 extreme) and "18% GST on the fee only when stated as extra" are **our own choices, not RBI rules**.
- Not financial advice. Check the lender's Key Facts Statement.
- `apr_engine.py` matches RBI's worked example (17.07%) and a scipy solver on 5,000 loans (worst gap 3.6e-12 pp).

## Training (this adapter)
Qwen3.5-2B, LoRA r=16 alpha=32 on all attention and MLP projections of the language model, 2 epochs (500 steps), lr 2e-4, batch 8 x accum 2, max length 512, fp16 on a Kaggle T4 (40.9 min), loss on the JSON completion only. Data: `train_v2` (4,000 rows: 1,500 clean + 2,500 messy SMS/WhatsApp/spreadsheet-style offers with typos, "1.5L", "50k", EMI/date distractors). Script: `train_lora_kaggle.py`.

## Adaption platform runs (what we tried, honestly)
- **Adaptive Data, v1** (end-to-end worked answers): platform quality 8.0 (B) -> 4.9 (D); exact numbers in the completions were corrupted.
- **Adaptive Data, v2** (JSON extraction): every completion was rewritten into about 449 words of prose (score 5.0 C -> 8.4 B), which would break strict JSON. We trained on the original prompt/completion columns instead.
- **AutoScientist, v1:** recipe chosen by AutoScientist (exact settings not reproduced here). On 60 rows (rough) format validity went 1.7% -> 98.3% and net amount exact 0% -> 90%, but APR within 0.5pp only 18.3% (flat loans 0%): a 2B model learns the format, not iterative IRR maths. This motivated the extract-then-calculate design.
- **AutoScientist, v2 (JSON extraction):** we requested lr 1e-4, r=64, alpha=128; the final job ran lr 1e-5, r=16, alpha=32, dropout 0.05, warmup 0.1, 3 epochs. On 80 held-out rows (20 per split) it produced valid JSON on 2.5% of rows (wrong schema, e.g. `"rate_type": "flat"`, 6 fields, an invented `"tax"` key) vs 97.5% valid / 75.0% APR-within-0.5pp for the few-shot base on the same rows. We therefore trained our own recipe above. A later 4B 10-epoch AutoScientist run was not evaluated (no GPU available in time).
- The platform's on-dataset win rate is not used as a result; held-out win rate is locked on our plan.

## Files / reproduce
GitHub: https://github.com/ityshreee/asli-byaaj
Data: https://www.kaggle.com/datasets/ityshree/asli-byaaj-loan-data
Eval notebook: https://www.kaggle.com/code/ityshree/notebook86fce1f874
Rebuild data with `generator.py` / `generator_v2.py`, verify with `verify_dataset.py`, score with `evaluate_extract.py` (`--selftest` gives 100% on gold).
