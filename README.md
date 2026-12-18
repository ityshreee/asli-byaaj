# AsliByaaj (असली ब्याज)

Reads an Indian loan offer (**English / Hindi / Hinglish**) and returns the **true APR** by the **RBI Key Facts Statement (KFS)** method: a small LoRA fine-tuned model (`Qwen/Qwen3.5-2B`) extracts 9 loan terms as JSON, and `apr_engine.py` computes the APR exactly via monthly IRR × 12 on the net disbursed amount (the LLM never does the math).

See `MODEL_CARD.md` for full results, limitations, and the Adaption (Adaptive Data / AutoScientist) findings.

## Headline Results (`test_hand2.jsonl`, `n = 40` out-of-generator offers, greedy decoding)

| Metric | Base Few-Shot (`Qwen3.5-2B`) | Fine-Tuned (`asli-byaaj-qwen3.5-2b-lora`) | Change |
| :--- | :---: | :---: | :---: |
| **Valid JSON %** | 97.5% | 97.5% | — |
| **All Fields Exact %** | 45.0% | **87.5%** | +42.5 pp |
| **APR within 0.5 pp %** | 67.5% | **95.0%** | **+27.5 pp** |
| **APR within 0.05 pp %** | 52.5% | **92.5%** | +40.0 pp |
| **95% CI (0.5 pp)** | 52.0–79.9% | **83.5–98.6%** | Non-overlapping |
| **MAE (pp)** | 2.29 pp | **0.04 pp** | ~57× lower |
| **Band Accuracy %** | 87.5% | **97.5%** | +10.0 pp |
| **Net Disbursed Exact %** | 57.5% | **95.0%** | +37.5 pp |

- **Per language (APR within 0.5 pp %):** EN `64.3% → 92.9%` · HI `76.9% → 92.3%` · Hinglish `61.5% → 100.0%`
- **Per loan type (APR within 0.5 pp %):** `flat_annual` `66.7% → 100.0%` · `flat_monthly` `64.3% → 92.9%` · `reducing_annual` `70.0% → 95.0%`

## Quick start
```bash
pip install pandas pyarrow
python test_engine.py                 # engine checks (RBI example 17.07%)
python evaluate_extract.py --selftest # gold answers must score 100%
