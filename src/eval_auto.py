"""The four automatic metrics of docs/TASK_NLP_TAMBURINI.zh.md §3.4.

    python src/eval_auto.py

1. **Style / character typicality** — two numbers, because the report has to admit
   the difference:
     `profile_sim`  cosine(generated, the hand-written `profile` string). Cheap, but
                    the profiles were written by the author of this project, so a
                    high score partly measures "matches my own description".
     `centroid_sim` cosine(generated, mean embedding of that character's TRAIN turns).
                    Data-derived, no author in the loop — this is the one to trust.
2. **Coherence** — cosine(generated, the quoted context it answers).
3. **Fluency** — LanguageTool (it-IT) matches per 100 words, via the local HTTP
   server in .cache/LanguageTool-6.6.  Lower is better.
4. **Diversity** — distinct-1, distinct-2 and self-BLEU-4 over the 20 outputs of a
   condition. Self-BLEU high = the model says the same thing 20 times.

Embeddings: paraphrase-multilingual-MiniLM-L12-v2 (multilingual because the
profiles are Italian but the report's prose is not; the model must not be
sensitive to which language a description is written in).

Output: out/auto_metrics.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "out"
LT_DIR = ROOT / ".cache" / "LanguageTool-6.6"
LT_PORT = 8081
EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# ---------------------------------------------------------------- embeddings
class Embedder:
    def __init__(self, model_name=EMB_MODEL):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model_name)

    def __call__(self, texts):
        v = self.m.encode(list(texts), normalize_embeddings=True, batch_size=32,
                          show_progress_bar=False)
        return np.asarray(v)

    @staticmethod
    def cos(a, b):
        return float(np.dot(a, b))


# ---------------------------------------------------------------- fluency
class LanguageTool:
    """LanguageTool as a plain HTTP server — no client library, no version churn."""

    def __init__(self, port=LT_PORT):
        self.port = port
        self.proc = subprocess.Popen(
            ["java", "-jar", "languagetool-server.jar", "--port", str(port), "--allow-origin", "*"],
            cwd=str(LT_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL)
        self._wait()

    def _wait(self, timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self.port}/v2/languages", method="GET")
                with urllib.request.urlopen(req, timeout=3):
                    return
            except Exception:
                time.sleep(1.5)
        raise RuntimeError("LanguageTool server did not start")

    def errors(self, text: str) -> int:
        import urllib.parse
        body = urllib.parse.urlencode({"language": "it-IT", "text": text}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v2/check", data=body,
                                     headers={"Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(req, timeout=60) as r:
            js = json.loads(r.read().decode("utf-8"))
        return len(js.get("matches", []))

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------- perplexity
class Perplexity:
    """Token-level perplexity of the generated text under the **un-finetuned** model.

    The direction is inverted relative to the other metrics: low = natural Italian.
    Using the base checkpoint (not the adapter) is the point — otherwise the model
    would be scoring its own dialect.
    """

    def __init__(self, model_name="GroNLP/gpt2-small-italian"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()

    def __call__(self, text: str):
        if not text.strip():
            return None
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        if ids.shape[1] < 2:
            return None
        with self.torch.no_grad():
            out = self.model(input_ids=ids, labels=ids)
        return round(float(self.torch.exp(out.loss)), 2)


# ---------------------------------------------------------------- diversity
def ngrams(tokens, n):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def distinct_n(texts, n):
    allg, uniq = 0, set()
    for t in texts:
        g = ngrams(t.split(), n)
        allg += len(g)
        uniq |= g
    return round(len(uniq) / allg, 4) if allg else 0.0


def self_bleu(texts):
    """Mean 4-gram BLEU of each output against the other outputs of the same condition."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    sm = SmoothingFunction().method1
    scores = []
    toks = [t.split() for t in texts]
    for i, hyp in enumerate(toks):
        refs = [t for j, t in enumerate(toks) if j != i]
        if not refs or len(hyp) < 4:
            continue
        scores.append(sentence_bleu(refs, hyp, weights=(0.25, 0.25, 0.25, 0.25),
                                    smoothing_function=sm))
    return round(float(np.mean(scores)), 4) if scores else 0.0


# ---------------------------------------------------------------- main
def load_gen(cond):
    p = OUT / f"generations_{cond}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def char_centroids(emb):
    """Mean embedding of each character's train turns — the data-derived style anchor."""
    import csv
    import yaml
    cfg = yaml.safe_load((DATA / "characters.yaml").read_text(encoding="utf-8"))
    profiles = {c["canon"]: c.get("profile", "") for c in cfg["characters"]}
    with (DATA / "dialogues.csv").open(encoding="utf-8") as f:
        train = [r for r in csv.DictReader(f) if r["split"] == "train"]
    by = {}
    for r in train:
        by.setdefault(r["speaker"], []).append(r["text"])
    cent = {}
    for spk, texts in by.items():
        cent[spk] = emb(texts).mean(axis=0)
        n = np.linalg.norm(cent[spk])
        if n:
            cent[spk] /= n
    return cent, profiles


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-lt", action="store_true", help="skip the fluency metric")
    ap.add_argument("--emb", default=EMB_MODEL)
    args = ap.parse_args(argv)

    emb = Embedder(args.emb)
    cent, profiles = char_centroids(emb)
    ppl = Perplexity()
    print("perplexity model loaded")

    lt = None
    if not args.no_lt:
        try:
            lt = LanguageTool()
            print("LanguageTool server up on :%d" % LT_PORT)
        except Exception as e:                                   # noqa: BLE001
            print(f"WARNING: LanguageTool unavailable ({e}); fluency will be null")

    results = {}
    for cond in ("A", "B", "C"):
        js = load_gen(cond)
        items = js["items"]
        rows = []
        for it in items:
            g = (it["output"] or "").strip()
            spk = it["speaker"]
            e_gen = emb([g])[0] if g else np.zeros(384)
            r = {
                "item_id": it["item_id"], "speaker": spk, "output": g,
                "n_words": len(g.split()),
            }
            r["profile_sim"] = round(Embedder.cos(e_gen, emb([profiles.get(spk, "")])[0]), 4) if profiles.get(spk) else None
            r["centroid_sim"] = round(Embedder.cos(e_gen, cent[spk]), 4) if spk in cent and g else None
            ctx = (it["ctx_prev1"] or "").strip()
            r["coherence_sim"] = round(Embedder.cos(e_gen, emb([ctx])[0]), 4) if ctx and g else None
            r["lt_errors"] = lt.errors(g) if (lt and g) else None
            r["lt_err_per_100w"] = round(100 * r["lt_errors"] / max(1, r["n_words"]), 3) if r["lt_errors"] is not None else None
            r["ppl"] = ppl(g)
            if cond == "B":
                r["retrieval_match"] = it.get("retrieval_match")
            rows.append(r)

        def agg(key):
            v = [x[key] for x in rows if x.get(key) is not None]
            return round(float(np.mean(v)), 4) if v else None

        texts = [x["output"] for x in rows]
        words_total = sum(x["n_words"] for x in rows)
        errs_total = sum(x["lt_errors"] or 0 for x in rows) if lt else None
        results[cond] = {
            "n": len(rows),
            "profile_sim_mean": agg("profile_sim"),
            "centroid_sim_mean": agg("centroid_sim"),
            "coherence_sim_mean": agg("coherence_sim"),
            "lt_err_per_100w_mean": agg("lt_err_per_100w"),
            # pooled rate: mean-of-ratios rewards one-word outputs ("Un febbrone," = 50 err/100w),
            # so the headline number divides total errors by total words per condition.
            "lt_err_per_100w_pooled": round(100 * errs_total / words_total, 3) if (lt and words_total) else None,
            "lt_errors_total": errs_total,
            "words_total": words_total,
            "ppl_mean": agg("ppl"),
            "distinct_1": distinct_n(texts, 1),
            "distinct_2": distinct_n(texts, 2),
            "self_bleu_4": self_bleu(texts),
            "n_words_mean": round(float(np.mean([x["n_words"] for x in rows])), 1),
            "items": rows,
        }
        print(f'{cond}: profile {results[cond]["profile_sim_mean"]} centroid {results[cond]["centroid_sim_mean"]} '
              f'coherence {results[cond]["coherence_sim_mean"]} '
              f'lt/100w pooled {results[cond]["lt_err_per_100w_pooled"]} '
              f'(mean-of-ratios {results[cond]["lt_err_per_100w_mean"]}) '
              f'ppl {results[cond]["ppl_mean"]} dist1 {results[cond]["distinct_1"]} selfBLEU {results[cond]["self_bleu_4"]}')

    if lt:
        lt.close()

    out = {
        "embedding_model": args.emb,
        "fluency_tool": "LanguageTool 6.6 it-IT" if not args.no_lt else "skipped",
        "note": "profile_sim compares against an author-written description; centroid_sim against "
                "the character's own train turns. Report both, prefer the second.",
        "conditions": results,
    }
    (OUT / "auto_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    print("wrote out/auto_metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
