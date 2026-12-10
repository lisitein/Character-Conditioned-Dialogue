"""Inter-rater agreement and condition means from the blind judge exports.

    python src/eval_human.py rater1.csv rater2.csv

Reads the two CSVs exported by `judge_dialogue.html` (same file, two raters),
joins them through `data/judge_key.json` to the condition labels — which is why
the key only becomes usable at this point — and reports:

* **Cohen's κ, quadratic-weighted**, per dimension and overall. Weighted because
  1–5 is ordinal: a 2-vs-3 disagreement must cost less than a 1-vs-5 one, and
  unweighted κ would pretend they are the same.
* mean score per condition per dimension, with the pairwise Δ that the report
  cites ("C beats A by +0.8 on *character*").
* how many cells the two raters actually disagree on, per condition.

Output: out/human_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "out"
DIMS = ("character", "fluency", "coherence")


def read(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return {(r["item_id"], r["candidate"]): r for r in csv.DictReader(f)}


def weighted_kappa(a, b, max_d=4):
    """Cohen's κ with quadratic weights on the raw score difference."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    labels = sorted(set(a) | set(b))
    idx = {v: i for i, v in enumerate(labels)}
    k = len(labels)
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    obs /= n
    ra, rb = obs.sum(axis=1), obs.sum(axis=0)
    exp = np.outer(ra, rb)
    w = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            w[i, j] = ((labels[i] - labels[j]) / max_d) ** 2
    num = (w * obs).sum()
    den = (w * exp).sum()
    return float(1 - num / den) if den else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("rater1")
    ap.add_argument("rater2")
    args = ap.parse_args(argv)

    key = json.loads((DATA / "judge_key.json").read_text(encoding="utf-8"))["key"]
    r1, r2 = read(args.rater1), read(args.rater2)
    shared = sorted(set(r1) & set(r2))
    if not shared:
        raise SystemExit("no shared (item_id, candidate) rows — same page?")

    rows = []
    for (iid, lab) in shared:
        cond = key[iid][lab]
        rec = {"item_id": iid, "candidate": lab, "condition": cond}
        for d in DIMS:
            v1 = int(r1[(iid, lab)][d]) if r1[(iid, lab)].get(d) else None
            v2 = int(r2[(iid, lab)][d]) if r2[(iid, lab)].get(d) else None
            rec[f"{d}_r1"], rec[f"{d}_r2"] = v1, v2
        rows.append(rec)

    res = {"n_shared_cells": len(rows), "n_items": len({r["item_id"] for r in rows}),
           "dims": {}, "condition_means": {}, "disagreements": {}}
    for d in DIMS:
        pairs = [(r[f"{d}_r1"], r[f"{d}_r2"]) for r in rows
                 if r[f"{d}_r1"] is not None and r[f"{d}_r2"] is not None]
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        res["dims"][d] = {
            "n": len(pairs),
            "kappa_quadratic": round(weighted_kappa(a, b), 4),
            "exact_agreement": round(sum(x == y for x, y in pairs) / len(pairs), 4),
            "mean_abs_diff": round(float(np.mean([abs(x - y) for x, y in pairs])), 3),
        }

    by_cond = {}
    for r in rows:
        for d in DIMS:
            vals = [v for v in (r[f"{d}_r1"], r[f"{d}_r2"]) if v is not None]
            by_cond.setdefault(r["condition"], {}).setdefault(d, []).extend(vals)
    for cond, dd in sorted(by_cond.items()):
        res["condition_means"][cond] = {d: round(float(np.mean(v)), 3) for d, v in dd.items()}

    if {"A", "B", "C"} <= set(res["condition_means"]):
        cm = res["condition_means"]
        res["deltas"] = {
            d: {f"{x}-{y}": round(cm[x][d] - cm[y][d], 3)
                for x, y in (("C", "A"), ("C", "B"), ("B", "A"))}
            for d in DIMS if all(d in cm[c] for c in "ABC")
        }

    for d in DIMS:
        pairs = [(r[f"{d}_r1"], r[f"{d}_r2"]) for r in rows
                 if r[f"{d}_r1"] is not None and r[f"{d}_r2"] is not None]
        res["disagreements"][d] = {
            "n_diff_ge_2": sum(abs(x - y) >= 2 for x, y in pairs),
            "n_diff_ge_3": sum(abs(x - y) >= 3 for x, y in pairs),
        }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "human_eval.json").write_text(json.dumps({**res, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    # the task book §4 names out/kappa.json; keep both names pointing at one file
    (OUT / "kappa.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False, indent=2))
    print("wrote out/human_eval.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
