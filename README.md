# AsliByaaj (असली ब्याज)
Reads an Indian loan offer (English / Hindi / Hinglish) and returns the true APR by the RBI Key Facts Statement method: a small LoRA model extracts the loan terms, `apr_engine.py` computes the APR exactly.

See `MODEL_CARD.md` for results, limitations and the Adaption (Adaptive Data / AutoScientist) findings.

Quick start
```
pip install pandas pyarrow
python test_engine.py            # engine checks (RBI example 17.07%)
python evaluate_extract.py --selftest   # gold answers must score 100%
```
Model evaluation (GPU): `kaggle_eval_v2.py` (see its docstring). Training: `train_lora_kaggle.py`.
Weights: Hugging Face Ityyy/asli-byaaj-qwen3.5-2b-lora and Kaggle Models. Data: Kaggle dataset (see model card).
Scope: monthly EMIs, upfront charges only; verdict bands are our own, not RBI's. Not financial advice.
