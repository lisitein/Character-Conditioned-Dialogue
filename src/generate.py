"""Generate the 20 + 20 + 20 judged outputs for conditions A, B, C.

    python src/generate.py --n 20 --seed 42

A  LoRA adapter trained on the same corpus *without* [CHAR]/[PROFILE]
B  retrieval baseline: nearest training turn by TF-IDF on (context + speaker)
C  LoRA adapter trained with the full template

The 20 contexts are drawn from the **test** split (cap34–38) so no condition has
seen them. The same 20 items are used for all three conditions — the judge page
compares three answers to one prompt, which is the only way a 3-point difference
in a 1–5 score can mean anything.

Decoding is **greedy** (do_sample=False). With 20 items and a 2-day budget,
sampling would add a variance component the report cannot control for; greedy
makes the artefact reproducible byte for byte.

Output: out/generations_{A,B,C}.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import build_prompt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "out"
MODEL = "GroNLP/gpt2-small-italian"
MAX_NEW = 64
SEED = 42
# substantiveness floor for a judged item (see pick_items)
MIN_REF_WORDS = 8
MIN_CTX1_WORDS = 5
MIN_CTX2_WORDS = 3


def read_rows(split):
    with (DATA / "dialogues.csv").open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def load_profiles():
    cfg = yaml.safe_load((DATA / "characters.yaml").read_text(encoding="utf-8"))
    return {c["canon"]: c.get("profile", "") for c in cfg["characters"]}


def pick_items(n, seed):
    """Test-split turns that a human can actually judge, then maximally spread.

    Substantiveness filter — without it the judged item is often a one-word
    interjection ("Ebbene?", "Per burla?") whose reference line cannot be
    predicted by anyone, so the rating measures nothing:

        reference  >= MIN_REF_WORDS words
        ctx_prev1  >= MIN_CTX1_WORDS words
        ctx_prev2  >= MIN_CTX2_WORDS words

    Order: one turn per speaker first (so no single character dominates), then the
    rest by (chapter, turn). Deterministic — no sampling, so the item list is a
    property of the corpus, not of the seed.
    """
    rows = read_rows("test")
    pooled = [r for r in rows
              if len(r["text"].split()) >= MIN_REF_WORDS
              and len((r.get("ctx_prev1") or "").split()) >= MIN_CTX1_WORDS
              and len((r.get("ctx_prev2") or "").split()) >= MIN_CTX2_WORDS]
    pooled.sort(key=lambda r: (int(r["chapter"]), int(r["turn"])))

    picked, seen = [], set()
    for r in pooled:                     # one per speaker, earliest first
        if r["speaker"] not in seen:
            picked.append(r)
            seen.add(r["speaker"])
    for r in pooled:                     # then everything else, in order
        if r not in picked:
            picked.append(r)
    picked = picked[:n]
    picked.sort(key=lambda r: (int(r["chapter"]), int(r["turn"])))
    for i, r in enumerate(picked, 1):
        r["item_id"] = f"T{i:02d}"
    return picked


class Generator:
    def __init__(self, model_name, adapter: Path | None = None):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        if adapter is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, prompt: str, max_new: int = MAX_NEW) -> str:
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        out = self.model.generate(
            input_ids=ids, max_new_tokens=max_new, do_sample=False,
            num_beams=1, pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id,
            repetition_penalty=1.15,
        )
        text = self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        return clean(text)


def clean(s: str) -> str:
    s = s.replace("\n", " ").strip()
    for stop in ("[CHAR]", "[PROFILE]", "[CTX]", "[REPLY]", "«", "»"):
        if stop in s:
            s = s.split(stop)[0].strip()
    while "  " in s:
        s = s.replace("  ", " ")
    return s.strip()


class Retrieval:
    """Nearest training turn by TF-IDF cosine on (speaker + context)."""

    def __init__(self):
        rows = read_rows("train")
        self.rows = rows
        docs = [f'{r["speaker"]} {r["ctx_prev2"]} {r["ctx_prev1"]}' for r in rows]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self.matrix = self.vec.fit_transform(docs)

    def __call__(self, speaker, ctx_prev1, ctx_prev2):
        q = self.vec.transform([f"{speaker} {ctx_prev2} {ctx_prev1}"])
        sim = cosine_similarity(q, self.matrix)[0]
        j = int(sim.argmax())
        r = self.rows[j]
        return r["text"], r["speaker"], float(sim[j])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args(argv)

    profiles = load_profiles()
    items = pick_items(args.n, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    retr = Retrieval()
    gen_c = Generator(args.model, OUT / f"lora_C_s{args.seed}")
    gen_a = Generator(args.model, OUT / f"lora_A_s{args.seed}")

    outs = {"A": [], "B": [], "C": []}
    for r in items:
        base = {
            "item_id": r["item_id"], "chapter": int(r["chapter"]), "turn": int(r["turn"]),
            "speaker": r["speaker"], "ctx_prev1": r["ctx_prev1"], "ctx_prev2": r["ctx_prev2"],
            "reference": r["text"],          # the novel's actual line — for error analysis only
        }
        p_c = build_prompt("C", r["speaker"], profiles.get(r["speaker"], ""), r["ctx_prev1"], r["ctx_prev2"])
        p_a = build_prompt("A", r["speaker"], profiles.get(r["speaker"], ""), r["ctx_prev1"], r["ctx_prev2"])

        outs["C"].append({**base, "condition": "C", "prompt": p_c, "output": gen_c(p_c)})
        outs["A"].append({**base, "condition": "A", "prompt": p_a, "output": gen_a(p_a)})
        txt, spk, sim = retr(r["speaker"], r["ctx_prev1"], r["ctx_prev2"])
        outs["B"].append({
            **base, "condition": "B",
            "prompt": f'{r["speaker"]} {r["ctx_prev2"]} {r["ctx_prev1"]}',
            "output": txt, "retrieved_speaker": spk, "retrieval_similarity": round(sim, 4),
            "retrieval_match": spk == r["speaker"],
        })
        print(f'{r["item_id"]} [{r["speaker"]}]  A={outs["A"][-1]["output"][:60]!r}')
        print(f'{"":>14} C={outs["C"][-1]["output"][:60]!r}')
        print(f'{"":>14} B={txt[:60]!r} (sim {sim:.3f}, same speaker={spk == r["speaker"]})')

    for cond, rows in outs.items():
        p = OUT / f"generations_{cond}{args.suffix}.json"
        p.write_text(json.dumps({
            "condition": cond, "model": args.model, "adapter": f"lora_{cond}_s{args.seed}" if cond != "B" else "tfidf-retrieval",
            "decoding": "greedy", "max_new_tokens": MAX_NEW, "n": len(rows),
            "seed_for_item_selection": args.seed, "items": rows,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {p.relative_to(ROOT)}  ({len(rows)} items)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
