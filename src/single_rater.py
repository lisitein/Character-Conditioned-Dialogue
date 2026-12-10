"""Single-rater workflow.

Reads the CSV exported from judge_dialogue.html (one row per item x candidate),
unblinds it with judge_key.json, and writes a §7.1-ready table plus kappa=n/a.

Usage:
    python single_rater.py                       # uses data/judge_dialogue_ratings.csv
    python single_rater.py path/to/ratings.csv
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "out"
DIMS = ("character", "fluency", "coherence")


def main(argv):
    path = Path(argv[1]) if len(argv) > 1 else DATA / "judge_dialogue_ratings.csv"
    if not path.exists():
        sys.exit(f"missing {path}\n-- export the CSV from the blind page first (button 'Export CSV')")

    key = json.loads((DATA / "judge_key.json").read_text(encoding="utf-8"))["key"]

    rows, skipped = [], 0
    with path.open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            iid = r["item_id"].strip()
            if iid not in key:
                continue
            cond = key[iid].get(r["candidate"].strip())
            if cond is None:
                skipped += 1
                continue
            try:
                scores = {d: int(r[d]) for d in DIMS}
            except (ValueError, KeyError):
                skipped += 1                       # unscored cell: counted, never imputed
                continue
            if any(v < 1 or v > 5 for v in scores.values()):
                skipped += 1
                continue
            rows.append({"item_id": iid, "condition": cond, **scores})

    if not rows:
        sys.exit("no scorable rows found")

    out = {"rater": "single", "kappa": None, "n_rows": len(rows), "n_skipped": skipped,
           "per_dimension": {}}

    print(f"{len(rows)} scored cells, {skipped} skipped\n")
    print(f"{'dimension':<12}{'A mean':>9}{'C mean':>9}{'C-A':>9}{'C>A':>8}{'n A/C':>9}")
    for d in DIMS:
        a = [r[d] for r in rows if r["condition"] == "A"]
        c = [r[d] for r in rows if r["condition"] == "C"]
        if not a or not c:
            continue
        shared = sorted({r["item_id"] for r in rows if r["condition"] == "A"} &
                        {r["item_id"] for r in rows if r["condition"] == "C"})
        diffs = []
        for iid in shared:
            va = next(r[d] for r in rows if r["item_id"] == iid and r["condition"] == "A")
            vc = next(r[d] for r in rows if r["item_id"] == iid and r["condition"] == "C")
            diffs.append(vc - va)
        delta = st.fmean(c) - st.fmean(a)
        out["per_dimension"][d] = {
            "mean_A": round(st.fmean(a), 3), "mean_C": round(st.fmean(c), 3),
            "delta_C_minus_A": round(delta, 3),
            "n_items_C_gt_A": sum(1 for x in diffs if x > 0), "n_paired": len(diffs),
            "sd_diff": round(st.stdev(diffs), 3) if len(diffs) > 1 else None,
        }
        print(f"{d:<12}{st.fmean(a):>9.2f}{st.fmean(c):>9.2f}{delta:>+9.2f}"
              f"{sum(1 for x in diffs if x > 0):>6}/{len(diffs):<2}{len(a):>5}/{len(c)}")

    OUT.mkdir(exist_ok=True)
    (OUT / "human_eval_single.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    print(f"\nwrote {OUT / 'human_eval_single.json'}")
    print("kappa: n/a (single rater) — report as such, never as 0.0")


if __name__ == "__main__":
    main(sys.argv)
