"""Paired comparison C vs A on the 12 shared items.

Reads out/auto_metrics.json (per-item values), writes out/paired_stats.json and prints a table.
Paired bootstrap CI (20,000 resamples, seed 2026) + two-sided sign-flip permutation p-value.

Run:  python src/paired_stats.py
"""
from __future__ import annotations

import json
import random
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "out" / "auto_metrics.json"
OUT = ROOT / "out" / "paired_stats.json"
SEED = 2026
N_BOOT = 20_000
COLS = ("centroid_sim", "profile_sim", "coherence_sim", "ppl", "lt_err_per_100w", "n_words")


def main():
    cond = json.loads(METRICS.read_text(encoding="utf-8"))["conditions"]
    ids = [i["item_id"] for i in cond["A"]["items"]]
    rng = random.Random(SEED)

    def col(c, k):
        d = {i["item_id"]: i[k] for i in cond[c]["items"]}
        return [d[i] for i in ids]

    rows = {}
    print(f"{'metric':<18}{'A':>9}{'C':>9}{'C-A':>9}{'95% CI':>20}{'p':>9}{'C>A':>8}")
    for k in COLS:
        a, c = col("A", k), col("C", k)
        diffs = [y - x for x, y in zip(a, c)]
        boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(N_BOOT))
        lo, hi = boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT)]
        obs = abs(st.fmean(diffs))
        hits = sum(1 for _ in range(N_BOOT)
                   if abs(st.fmean([x * rng.choice((1, -1)) for x in diffs])) >= obs)
        p = (hits + 1) / (N_BOOT + 1)
        sd = st.stdev(diffs)
        rows[k] = {"mean_A": round(st.fmean(a), 4), "mean_C": round(st.fmean(c), 4),
                   "delta": round(st.fmean(diffs), 4), "ci": [round(lo, 4), round(hi, 4)],
                   "p": round(p, 4), "n_C_gt_A": sum(1 for d in diffs if d > 0),
                   "n": len(diffs), "d_z": round(st.fmean(diffs) / sd, 3) if sd else None}
        print(f"{k:<18}{st.fmean(a):>9.4f}{st.fmean(c):>9.4f}{st.fmean(diffs):>+9.4f}"
              f"  [{lo:+.4f},{hi:+.4f}]{p:>9.4f}{rows[k]['n_C_gt_A']:>6}/{len(diffs)}")

    OUT.write_text(json.dumps({"seed": SEED, "n_boot": N_BOOT, "items": ids, "metrics": rows},
                              indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
