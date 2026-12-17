"""Run base vs fine-tuned (LoRA) Qwen3.5-2B on the AsliByaaj held-out sets, then score with evaluate.py.

UNTESTED on a GPU when written - expect to adjust small things on first run.

Kaggle setup:
  1. Upload as a Kaggle Dataset (folder 'asli'): evaluate.py, apr_engine.py, data/all_with_metadata.jsonl
  2. Upload the downloaded adapter folder as a second Dataset (folder 'adapter')
  3. Notebook: GPU T4/P100 on, Internet ON (to download the base model), then:
        !pip install -q -U transformers peft accelerate
        !python kaggle_eval.py --asli /kaggle/input/asli --adapter /kaggle/input/adapter --n 100
     --n 100 = quick smoke test (first 100 per split). Drop it for the full run.
"""
import argparse, json, sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    from transformers import AutoModelForImageTextToText as AutoLM  # adapter keys are 'model.language_model.*'
except ImportError:
    AutoLM = AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--asli", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--base", default="Qwen/Qwen3.5-2B")
ap.add_argument("--n", type=int, default=0, help="rows per split (0 = all)")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--max_new", type=int, default=700)
ap.add_argument("--out", default="/kaggle/working")
ap.add_argument("--only", choices=["both","base","ft"], default="both")
a = ap.parse_args()

sys.path.insert(0, a.asli)
import evaluate as ev  # noqa: E402
ev.DATA = Path(a.asli) / "data" / "all_with_metadata.jsonl"

df = pd.read_json(ev.DATA, lines=True)
df = df[df.split.isin(ev.TEST_SPLITS)]
if a.n:
    df = df.groupby("split").head(a.n)
print("test rows:", len(df), df.split.value_counts().to_dict())

tok = AutoTokenizer.from_pretrained(a.adapter if (Path(a.adapter) / "tokenizer.json").exists() else a.base)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def fmt(p):
    msgs = [{"role": "user", "content": p}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def run(model, name):
    outs = {}
    rows = list(df.itertuples())
    rows.sort(key=lambda r: len(r.prompt))
    for i in range(0, len(rows), a.bs):
        b = rows[i:i + a.bs]
        enc = tok([fmt(r.prompt) for r in b], return_tensors="pt", padding=True).to(model.device)
        g = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False)
        for r, seq in zip(b, g):
            outs[r.id] = tok.decode(seq[enc.input_ids.shape[1]:], skip_special_tokens=True)
        print(name, i + len(b), "/", len(rows), flush=True)
    for k in list(outs)[:2]:
        print("--- sample output ---\n", outs[k][:700])
    path = Path(a.out) / "pred_{}.jsonl".format(name)
    path.write_text("\n".join(json.dumps({"id": k, "output": v}, ensure_ascii=False) for k, v in outs.items()))
    s = ev.score(df, outs)
    print("\n=== {} ===".format(name))
    print(ev.summarize(s).to_string())
    print((100 * s.groupby("lang").within_0_5.mean()).round(1).to_string())
    print((100 * s.groupby("rate_type").within_0_5.mean()).round(1).to_string())
    return outs


base = AutoLM.from_pretrained(a.base, torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                                            device_map="auto")
if a.only in ("both", "base"):
    run(base, "base")
if a.only == "base":
    raise SystemExit(0)

from peft import PeftModel  # noqa: E402
import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    ft = PeftModel.from_pretrained(base, a.adapter)
    if any("missing adapter keys" in str(x.message) for x in w):
        raise SystemExit("ADAPTER NOT LOADED (missing keys) - results would equal base. Fix the model class.")
ft.eval()
run(ft, "finetuned")
