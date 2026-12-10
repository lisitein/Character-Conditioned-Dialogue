"""Draw a reproducible audit sample of the speaker attribution and show its context.

The corpus build attributes 750 of 2914 «…» segments by two surface rules.  The
report (§3) has to say how reliable those labels are, so this script draws a
stratified random sample, writes it blind (verdict columns empty) and prints the
surrounding narration for the human judge.

Run:  python src/audit_attribution.py --n 50
      python src/audit_attribution.py --n 50 --score   # after filling verdicts
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dialogues import QUOTE, chapter_text, tidy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IN_CSV = DATA / "dialogues.csv"
SAMPLE = DATA / "attribution_audit_sample.csv"
SEED = 2026
CTX = 150          # characters of narration kept on each side


def draw(n: int):
    rows = list(csv.DictReader(IN_CSV.open(encoding="utf-8")))
    by_rule = {}
    for r in rows:
        by_rule.setdefault(r["attribution_rule"], []).append(r)
    total = len(rows)
    rng = random.Random(SEED)

    picked = []
    # proportional allocation, at least 2 per rule, remainder to the biggest rule
    alloc = {k: max(2, round(n * len(v) / total)) for k, v in by_rule.items()}
    while sum(alloc.values()) > n:
        k = max(alloc, key=lambda x: alloc[x] if alloc[x] > 2 else -1)
        alloc[k] -= 1
    while sum(alloc.values()) < n:
        k = max(by_rule, key=lambda x: len(by_rule[x]))
        alloc[k] += 1
    for rule, k in alloc.items():
        picked.extend(rng.sample(by_rule[rule], min(k, len(by_rule[rule]))))
    picked.sort(key=lambda r: (int(r["chapter"]), int(r["turn"])))
    return picked, alloc


def locate(text: str, turn: int):
    """Offset span of the quote at index `turn` in the chapter (stable identity).

    Matching on quote TEXT is not safe: «Ora,» or «Sì,» occurs several times in
    a chapter, and a text match would then show the context of the wrong turn —
    which is exactly how a label can look wrong when it is right.
    """
    for i, m in enumerate(QUOTE.finditer(text)):
        if i == turn:
            return m.start(), m.end()
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--score", action="store_true", help="summarise verdicts already filled in")
    args = ap.parse_args(argv)

    if args.score:
        rows = list(csv.DictReader(SAMPLE.open(encoding="utf-8")))
        done = [r for r in rows if r["verdict"].strip()]
        per = {}
        for r in done:
            per.setdefault(r["attribution_rule"], []).append(r["verdict"].strip().lower())
        print(f"judged {len(done)}/{len(rows)}")
        for rule, vv in per.items():
            ok = sum(1 for v in vv if v == "correct")
            print(f"  {rule:12s} {ok}/{len(vv)} correct  ({ok/len(vv):.0%})")
        ok = sum(1 for r in done if r["verdict"].strip().lower() == "correct")
        print(f"  {'ALL':12s} {ok}/{len(done)} correct  ({ok/len(done):.0%})")
        return 0

    picked, alloc = draw(args.n)
    cache = {}
    fields = ["chapter", "turn", "speaker", "attribution_rule", "quote",
              "context_before", "context_after", "verdict", "note"]
    with SAMPLE.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in picked:
            ch = int(r["chapter"])
            if ch not in cache:
                cache[ch] = chapter_text(ch)[0]
            span = locate(cache[ch], int(r["turn"]))
            before = after = "(not located)"
            if span:
                before = cache[ch][max(0, span[0] - CTX):span[0]]
                after = cache[ch][span[1]:span[1] + CTX]
            w.writerow({
                "chapter": r["chapter"], "turn": r["turn"],
                "speaker": r["speaker"], "attribution_rule": r["attribution_rule"],
                "quote": r["text"], "context_before": before,
                "context_after": after, "verdict": "", "note": "",
            })
    print(f"allocation {alloc}  seed={SEED}")
    print(f"wrote {SAMPLE.relative_to(ROOT)}  ({len(picked)} rows, verdict columns empty)")

    with SAMPLE.open(encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f), 1):
            print("-" * 100)
            print(f"[{i:02d}] cap{r['chapter']} t{r['turn']}  claimed={r['speaker']}  rule={r['attribution_rule']}")
            print(f"     … {r['context_before'][-110:]}")
            print(f"     «{r['quote'][:150]}»")
            print(f"     {r['context_after'][:110]} …")
    return 0


if __name__ == "__main__":
    sys.exit(main())
