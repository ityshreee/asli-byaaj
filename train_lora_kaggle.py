"""Our own LoRA fine-tune of Qwen3.5-2B on train_v2 (prompt -> loan-terms JSON), for a free Kaggle GPU.

Why this exists: the AutoScientist v2 adapter scored 2.5% valid JSON on our held-out test (it emitted a
wrong schema), while the untuned base model with a few-shot prompt scored 97.5%. This script trains with
settings WE control (lr 2e-4, loss on the JSON only) so the same data gets a fair chance.
UNTESTED on a GPU when written.

Smoke test (~3 min):  !python train_lora_kaggle.py --data <train_v2.parquet> --limit 64 --epochs 1
Full run           :  !python train_lora_kaggle.py --data <train_v2.parquet>
Then evaluate      :  !python <asli>/kaggle_eval_v2.py --asli <asli> --adapter /kaggle/working/adapter_v2b --only ft
"""
import argparse, math, random, time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer
try:
    from transformers import AutoModelForImageTextToText as AutoLM   # same class the eval script uses
except ImportError:
    from transformers import AutoModelForCausalLM as AutoLM
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--base", default="Qwen/Qwen3.5-2B")
ap.add_argument("--out", default="/kaggle/working/adapter_v2b")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max_minutes", type=float, default=100, help="stop gracefully and save after this long")
a = ap.parse_args()
random.seed(0)
torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained(a.base)
tok.pad_token = tok.pad_token or tok.eos_token
END = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token


def prefix(user):          # IDENTICAL to the prompt the eval script builds
    m = [{"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)


df = pd.read_parquet(a.data)
if a.limit:
    df = df.head(a.limit)
data, dropped = [], 0
for r in df.itertuples():
    p = tok(prefix(r.prompt), add_special_tokens=False).input_ids
    c = tok(r.completion + END, add_special_tokens=False).input_ids
    if len(p) + len(c) > a.max_len:
        dropped += 1
        continue
    data.append((p + c, [-100] * len(p) + c))
print("train rows:", len(data), "dropped (too long):", dropped)
ex = data[0]
print("--- example (prompt part | learned part) ---")
print(tok.decode([t for t, l in zip(*ex) if l == -100])[-200:], "|", tok.decode([t for t, l in zip(*ex) if l != -100]))

native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
dt = torch.bfloat16 if native_bf16 else torch.float16
model = AutoLM.from_pretrained(a.base, dtype=dt, device_map={"": 0})
model.config.use_cache = False
cfg = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
model = get_peft_model(model, cfg)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()
try:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
except Exception as e:
    print("no gradient checkpointing:", e)
model.train()

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
steps_per_epoch = math.ceil(len(data) / (a.bs * a.accum))
total = steps_per_epoch * a.epochs
warm = max(1, int(0.05 * total))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
scaler = torch.amp.GradScaler("cuda", enabled=(dt == torch.float16))


def batch(rows):
    L = max(len(x[0]) for x in rows)
    ids = torch.full((len(rows), L), tok.pad_token_id)
    lab = torch.full((len(rows), L), -100)
    att = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (x, y) in enumerate(rows):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids.cuda(), att.cuda(), lab.cuda()


t0, step, bad = time.time(), 0, 0
stop = False
for ep in range(a.epochs):
    random.shuffle(data)
    for i in range(0, len(data), a.bs * a.accum):
        chunk = data[i:i + a.bs * a.accum]
        run = 0.0
        for j in range(0, len(chunk), a.bs):
            ids, att, lab = batch(chunk[j:j + a.bs])
            with torch.autocast("cuda", dtype=dt):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            if not torch.isfinite(loss):
                bad += 1
                if bad > 20:
                    raise SystemExit("loss is NaN/inf repeatedly - try --lr 1e-4 or report this")
                continue
            scaler.scale(loss * len(chunk[j:j + a.bs]) / len(chunk)).backward()
            run += loss.item() * len(chunk[j:j + a.bs]) / len(chunk)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        if step % 10 == 0 or step == 1:
            el = (time.time() - t0) / 60
            print("epoch {} step {}/{} loss {:.4f} lr {:.2e} elapsed {:.1f}m eta {:.1f}m".format(
                ep + 1, step, total, run, sched.get_last_lr()[0], el, el / step * (total - step)), flush=True)
        if (time.time() - t0) / 60 > a.max_minutes:
            print("time limit reached - saving")
            stop = True
            break
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("saved adapter after epoch", ep + 1, "->", a.out, flush=True)
    if stop:
        break
print("done in {:.1f} min".format((time.time() - t0) / 60))
