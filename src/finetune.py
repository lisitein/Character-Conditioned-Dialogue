"""LoRA fine-tuning of an Italian decoder-only LM on the attributed dialogue corpus.

    python src/finetune.py --cond C --seed 42
    python src/finetune.py --cond A --seed 42   # no [CHAR]/[PROFILE]

Output
    out/lora_{cond}_s{seed}/        the adapter (peft save_pretrained)
    out/train_log_{cond}_s{seed}.json  loss curve, hyperparameters, git-relevant hashes

Design notes that the report must repeat
----------------------------------------
* **LoRA, not full fine-tuning.** 637 turns cannot support updating 124M parameters
  without catastrophic forgetting; r=8/alpha=16 touches ~0.5 % of them.
* **Labels are masked on the prompt.** The loss is computed on the reply only, so
  the adapter learns "given this character and this context, say X", not "reproduce
  the template".
* **Split by chapter**, read straight from the `split` column of dialogues.csv
  (train cap1–28 / val cap29–33 / test cap34–38). Random splitting would leak
  scenes: two turns of the same exchange would land on both sides.
* No `Trainer`: the loop is 40 lines and has no hidden defaults. `peft.get_peft_model`
  is the fine-tuning call the report cites.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import build_full, build_prompt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "out"

MODEL = "GroNLP/gpt2-small-italian"
MAX_LEN = 256
EPOCHS = 8
BATCH = 8
GRAD_ACCUM = 4
LR = 2e-4
WARMUP = 0.06
WEIGHT_DECAY = 0.0
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05


def read_rows(split: str):
    import csv
    with (DATA / "dialogues.csv").open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def load_profiles():
    cfg = yaml.safe_load((DATA / "characters.yaml").read_text(encoding="utf-8"))
    return {c["canon"]: c.get("profile", "") for c in cfg["characters"]}


def encode(tok, r, profiles, cond: str, max_len: int):
    """Token ids + labels with the prompt masked to -100."""
    prompt = build_prompt(cond, r["speaker"], profiles.get(r["speaker"], ""),
                          r["ctx_prev1"], r["ctx_prev2"])
    full = build_full(cond, r["speaker"], profiles.get(r["speaker"], ""),
                      r["ctx_prev1"], r["ctx_prev2"], r["text"])
    pid = tok(prompt, add_special_tokens=False)["input_ids"]
    fid = tok(full, add_special_tokens=False)["input_ids"]
    # Re-tokenisation of prompt+text can differ at the seam; mask by the prompt's
    # own length and drop the example if the seam makes the reply vanish.
    n_prompt = min(len(pid), len(fid) - 1)
    fid = fid[:max_len]
    labels = [-100] * n_prompt + fid[n_prompt:]
    if len(labels) < 2 or all(l == -100 for l in labels):
        return None
    return {"input_ids": fid, "labels": labels}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        lab[i, :k] = torch.tensor(b["labels"])
        att[i, :k] = 1
    return ids, lab, att


@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    tot, n = 0.0, 0
    for ids, lab, att in batches:
        out = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device))
        tot += float(out.loss) * ids.shape[0]
        n += ids.shape[0]
    model.train()
    return tot / max(1, n)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="C", choices=["A", "C"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--limit", type=int, default=0, help="use only N training rows (smoke test)")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    profiles = load_profiles()
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_rows = read_rows("train")
    val_rows = read_rows("val")
    if args.limit:
        train_rows = train_rows[: args.limit]

    def mk(rows):
        enc = [encode(tok, r, profiles, args.cond, args.max_len) for r in rows]
        enc = [e for e in enc if e]
        return [collate(enc[i:i + args.batch], tok.pad_token_id)
                for i in range(0, len(enc), args.batch)]

    train_b = mk(train_rows)
    val_b = mk(val_rows)
    n_examples = sum(b[0].shape[0] for b in train_b)

    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.config.pad_token_id = tok.pad_token_id
    # GPT-2 uses Conv1D, whose weight lives in "c_attn"; peft handles the shape.
    lcfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                      target_modules=["c_attn"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.to(device)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(train_b) / GRAD_ACCUM)
    total_steps = steps_per_epoch * args.epochs
    warm = max(1, int(WARMUP * total_steps))

    def lr_at(step):
        # LambdaLR is called once at scheduler construction with step 0, so add 1
        # to make the first real update sit at 1/warm of the warmup.
        step = step + 1
        if step <= warm:
            return step / warm
        t = (step - warm) / max(1, total_steps - warm)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    log = {
        "model": args.model, "cond": args.cond, "seed": args.seed,
        "device": device, "torch": torch.__version__,
        "hyperparameters": {
            "epochs": args.epochs, "batch": args.batch, "grad_accum": GRAD_ACCUM,
            "lr": args.lr, "max_len": args.max_len, "warmup_frac": WARMUP,
            "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
            "target_modules": ["c_attn"], "optimizer": "AdamW", "weight_decay": WEIGHT_DECAY,
            "schedule": "linear warmup + cosine decay",
        },
        "n_train_rows_used": len(train_rows), "n_train_examples": n_examples,
        "n_val_examples": sum(b[0].shape[0] for b in val_b),
        "trainable_params": trainable, "total_params": total,
        "trainable_frac": round(trainable / total, 6),
        "epochs_log": [],
    }
    print(f"[{args.cond} s{args.seed}] {n_examples} train / {log['n_val_examples']} val examples, "
          f"{trainable:,}/{total:,} trainable params ({trainable/total:.2%}), device={device}")

    t0 = time.time()
    global_step, micro = 0, 0
    best_val, best_state, bad_epochs = float("inf"), None, 0
    for ep in range(args.epochs):
        order = list(range(len(train_b)))
        random.shuffle(order)
        run, seen = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for bi in order:
            ids, lab, att = train_b[bi]
            out = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device))
            (out.loss / GRAD_ACCUM).backward()
            run += float(out.loss) * ids.shape[0]
            seen += ids.shape[0]
            micro += 1
            if micro % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
        vloss = evaluate(model, val_b, device) if val_b else float("nan")
        rec = {"epoch": ep + 1, "train_loss": round(run / max(1, seen), 5),
               "val_loss": round(vloss, 5), "lr": round(sched.get_last_lr()[0], 8),
               "steps": global_step, "elapsed_s": round(time.time() - t0, 1)}
        log["epochs_log"].append(rec)
        print(f"  epoch {ep+1}/{args.epochs}  train {rec['train_loss']:.4f}  val {rec['val_loss']:.4f}  "
              f"lr {rec['lr']:.2e}  {rec['elapsed_s']}s")

        # early stopping on val loss (patience 3), keeping the best LoRA weights
        if vloss == vloss and vloss < best_val:
            best_val, bad_epochs = vloss, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items() if "lora_" in k}
        else:
            bad_epochs += 1
            if bad_epochs >= 3 and best_state is not None:
                log["stopped_early_at_epoch"] = ep + 1
                print(f"  early stop at epoch {ep+1} (best val {best_val:.4f})")
                break

    if best_state is not None:
        model.load_state_dict({**model.state_dict(), **{k: v.to(device) for k, v in best_state.items()}},
                              strict=False)
        log["restored_best_val_epoch"] = max(
            (r["epoch"] for r in log["epochs_log"] if r["val_loss"] == round(best_val, 5)), default=None)

    adir = OUT / f"lora_{args.cond}_s{args.seed}"
    adir.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adir))
    log["adapter_dir"] = str(adir.relative_to(ROOT)).replace("\\", "/")
    log["final_train_loss"] = log["epochs_log"][-1]["train_loss"]
    log["final_val_loss"] = log["epochs_log"][-1]["val_loss"]
    log["loss_decreased"] = bool(log["epochs_log"][-1]["train_loss"] < log["epochs_log"][0]["train_loss"])
    log["wall_clock_s"] = round(time.time() - t0, 1)
    (OUT / f"train_log_{args.cond}_s{args.seed}.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"adapter -> {adir}\nlog     -> out/train_log_{args.cond}_s{args.seed}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
