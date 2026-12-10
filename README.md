# Character-Conditioned Dialogue

Character-conditioned line generation for *I Promessi Sposi*: corpus → LoRA → generation → automatic
metrics → blind rating → report.

Result: character conditioning does not measurably change stylistic similarity; it measurably worsens
perplexity (paired test, p = 0.012). See `report/REPORT.md`.

## Run

```bash
python -m venv .venv && . .venv/Scripts/activate
pip install -r requirements.txt

python src/finetune.py --cond C --seed 42
python src/finetune.py --cond A --seed 42
python src/generate.py --n 20 --seed 42
python src/eval_auto.py
python src/paired_stats.py
python src/make_judge_pack.py --conditions A,C
python src/single_rater.py data/judge_dialogue_ratings.csv
python report/build_pdf.py
```

Corpus rebuilding (`src/build_dialogues.py`) needs the TEI chapters at `data/xml/`, which are not
included; `data/dialogues.csv` is frozen and shipped, so the pipeline above runs without them.

`src/eval_auto.py` needs LanguageTool 6.6 in `.cache/LanguageTool-6.6/`.

## Results

| Condition | centroid_sim | coherence | grammar err./100w | perplexity | mean words |
|---|---|---|---|---|---|
| A — no character fields | 0.486 | 0.361 | 4.70 | 25.2 | 47.9 |
| B — retrieval baseline | 0.611 | 0.358 | 5.80 | 614.0 | 5.8 |
| C — character fields | 0.490 | 0.351 | 3.10 | 31.0 | 51.1 |

Paired C − A over 12 items (`src/paired_stats.py`, bootstrap 20,000, seed 2026): centroid +0.004
[−0.066, +0.071] p = 0.91, 6/12; coherence −0.010 [−0.079, +0.065] p = 0.80, 4/12; perplexity +5.81
[+2.26, +9.64] p = 0.012, 10/12; grammar errors −1.77 per 100 words [−3.53, −0.21] p = 0.070, 4/12.

Human, single rater: character 3.17 → 2.42, fluency 2.17 → 1.83, coherence 3.00 → 2.42 (A → C).
κ = n/a.

## Corpus

2,914 quoted passages → 637 attributed lines (21.9%), 18 speakers, 8,526 words, median 4 words.
Attribution audit: 49/50 correct. sha256 `835460dd761e6f89f5438ea7dfd1622ad4265477ba62f512e07cc3f1616a7b92`.

Split by chapter: train 1–28 (449), val 29–33 (100), test 34–38 (88); 12 test items pass the
length filter (reference ≥ 8 words, context ① ≥ 5, ② ≥ 3).

## Files

```
src/build_dialogues.py    TEI → dialogues.csv            (needs data/xml/)
src/audit_attribution.py  50-line hand audit
src/prompts.py            prompt template, frozen
src/finetune.py           LoRA training (conditions A, C)
src/generate.py           item selection + generation (A, B retrieval, C)
src/eval_auto.py          6 automatic metrics
src/paired_stats.py       paired C−A test (bootstrap + permutation)
src/make_judge_pack.py    blind page + hidden key
src/eval_human.py         two-rater agreement (κ)
src/single_rater.py       one-rater summary
report/build_pdf.py       REPORT.md → REPORT.pdf
```

```
data/dialogues.csv              637 lines: chapter, turn, speaker, text, ctx_prev1/2, split
data/characters.yaml            canonical names, aliases, profiles, excluded aliases
data/judge_dialogue.html        blind rating page (offline, no build step)
data/judge_key.json             item_id → {X: condition, Y: condition}
data/judge_dialogue_ratings.csv rater export (24 rows)
data/attribution_audit_sample.csv
out/lora_{A,C}_s42/             adapters
out/generations_{A,B,C}.json
out/auto_metrics.json
out/paired_stats.json
out/human_eval_single.json
report/REPORT.md, REPORT.pdf
```

## Environment

`.venv` Python 3.12, torch 2.6.0+cu124, transformers 5.27, peft 0.22, RTX 4060 Laptop.
Training: 78 s (C), 65 s (A). LoRA r=8, α=16, `c_attn`, 294,912 trainable parameters (0.27%).
Base model `GroNLP/gpt2-small-italian`, greedy decoding, seed 42.
