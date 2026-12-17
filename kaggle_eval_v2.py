"""v2 evaluation on Kaggle: base Qwen3.5-2B (fair baseline: schema + 2 examples in the prompt)
vs the fine-tuned LoRA extractor (raw offer text only). Both feed the same apr_engine.
UNTESTED on a GPU when written.

  !python kaggle_eval_v2.py --asli /kaggle/input/datasets/ityshree/asli-byaaj-eval/asli \
        --adapter /kaggle/input/datasets/ityshree/<v2-adapter-dataset> --n 20 --only both
Needs in the asli folder: evaluate_extract.py, apr_engine.py, data/all_with_metadata.jsonl, data/test_wild.jsonl
"""
import argparse, json, sys, warnings
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    from transformers import AutoModelForImageTextToText as AutoLM
except ImportError:
    AutoLM = AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--asli", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--base", default="Qwen/Qwen3.5-2B")
ap.add_argument("--n", type=int, default=0, help="rows per split (0 = all)")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--max_new", type=int, default=160)
ap.add_argument("--out", default="/kaggle/working")
ap.add_argument("--hand", action="store_true", help="score the 20 hand-written offers instead")
ap.add_argument("--only", choices=["both", "base", "ft"], default="both")
a = ap.parse_args()

sys.path.insert(0, a.asli)
import evaluate_extract as ee  # noqa: E402
ee.ROOT = Path(a.asli) / "data"
truth = ee.load_truth(ee.ROOT)
if a.hand:
    import pandas as pd
    truth = pd.read_json(ee.ROOT / "test_hand.jsonl", lines=True)
elif a.n:
    truth = truth.groupby("split").head(a.n)
print("rows:", len(truth), truth.split.value_counts().to_dict())

SCHEMA = ('Extract the loan terms from the offer below and reply with ONE JSON object only, no other text, '
          'with exactly these keys: principal (number, rupees), months (integer), rate_type '
          '("reducing_annual" | "flat_annual" | "flat_monthly"), rate_pct (number, the percent as written), '
          'fee_type ("none" | "pct" | "flat"), fee_value (percent of loan if pct, rupees if flat, else 0), '
          'gst_on_fee (true only if 18% GST is charged ON TOP of the fee, false if included or no fee), '
          'insurance (rupees, else 0), other_charges (rupees, else 0). Ignore EMI figures, dates and other numbers.\n\n')
SHOTS = [
    ('ऑफर अलर्ट: ₹105,000 का इंस्टेंट पर्सनल लोन। अवधि: 24 किस्तें। दर: 15.5% सालाना (घटते बैलेंस पर)। शुल्क: 1% प्रोसेसिंग फीस (GST शामिल)। सभी शुल्क लोन की रकम से पहले ही काट लिए जाते हैं। क्या यह ठीक है? असली APR बताइए।',
     '{"principal": 105000, "months": 24, "rate_type": "reducing_annual", "rate_pct": 15.5, "fee_type": "pct", "fee_value": 1.0, "gst_on_fee": false, "insurance": 0.0, "other_charges": 0.0}'),
    ('Offer details - loan INR 43,000, tenure 12 EMIs, just 1.4% per month, flat, charges: INR 750 documentation charges. All charges are cut from the loan amount at disbursal. Calculate the true annual cost (APR) and tell me if this loan is expensive.',
     '{"principal": 43000, "months": 12, "rate_type": "flat_monthly", "rate_pct": 1.4, "fee_type": "none", "fee_value": 0.0, "gst_on_fee": false, "insurance": 0.0, "other_charges": 750.0}'),
]
FEW = "".join("Offer: {}\nJSON: {}\n\n".format(p, j) for p, j in SHOTS)

tok = AutoTokenizer.from_pretrained(a.adapter if (Path(a.adapter) / "tokenizer.json").exists() else a.base)
tok.padding_side = "left"
tok.pad_token = tok.pad_token or tok.eos_token


def fmt(user):
    m = [{"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def run(model, name, wrap):
    rows = sorted(truth.itertuples(), key=lambda r: len(r.prompt))
    outs = {}
    for i in range(0, len(rows), a.bs):
        b = rows[i:i + a.bs]
        enc = tok([fmt(wrap(r.prompt)) for r in b], return_tensors="pt", padding=True).to(model.device)
        g = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False)
        for r, s in zip(b, g):
            outs[r.id] = tok.decode(s[enc.input_ids.shape[1]:], skip_special_tokens=True)
        print(name, i + len(b), "/", len(rows), flush=True)
    for k in list(outs)[:2]:
        print("--- sample ---\n", outs[k][:400])
    (Path(a.out) / "pred_v2_{}.jsonl".format(name)).write_text(
        "\n".join(json.dumps({"id": k, "output": v}, ensure_ascii=False) for k, v in outs.items()))
    print("\n=== {} ===".format(name))
    ee.report(ee.score(truth, outs))


dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
if "Qwen3.5" not in a.base:
    from transformers import AutoModelForCausalLM as AutoLM  # text-only models (e.g. Qwen3-4B)
base = AutoLM.from_pretrained(a.base, dtype=dt, device_map="auto")
if a.only in ("both", "base"):
    run(base, "base_fewshot", lambda p: SCHEMA + FEW + "Offer: {}\nJSON:".format(p))
if a.only == "base":
    raise SystemExit(0)
from peft import PeftModel  # noqa: E402
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    ft = PeftModel.from_pretrained(base, a.adapter)
    if any("missing adapter keys" in str(x.message) for x in w):
        raise SystemExit("ADAPTER NOT LOADED - fix the model class")
ft.eval()
run(ft, "finetuned_v2", lambda p: p)
