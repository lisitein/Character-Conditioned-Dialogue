# Character-conditioned dialogue generation in *I Promessi Sposi*
### Project report — NLP course project

ManzoniAI · NLP 90155 · 2026-12-10

---

## 0. Summary in one paragraph

The project extracts every line of dialogue spoken by each character in *I Promessi Sposi*, trains a
small model to "speak like that character", and then measures how close it gets.
**It did not work.** The model learned the sentence rhythm of a nineteenth-century novel; it did not
learn who is speaking. What follows is the whole record: what I planned, what I built, what came out,
why it failed, and what I would change.

---

## 1. What I planned

### 1.1 The task

Give the model a character name, a short description of that character, and the two preceding lines of
dialogue; have it write the next line that character says.

### 1.2 Why this task

My thesis is a neuro-symbolic interactive narrative system. One layer of it is responsible for writing
events in Manzoni's prose — the style layer. Whether that layer can exist at all needs numbers before
it needs code. This course project is the measurement.

I picked *character* rather than *book-level style* because a character comes with its own reference
set: **the lines that character actually says**. "Does this sound like Renzo?" can be checked against
Renzo's other lines. "Does this sound like Manzoni?" has nothing to check against.

**In hindsight this choice cost me.** Characters fragment the data: 18 speakers, and the smallest has
exactly one line.

### 1.3 The plan on paper

| Step | Plan | Why |
|---|---|---|
| Corpus | Pull every quoted passage out of the TEI edition | dialogue is what sits inside `«…»` |
| Attribution | Decide who says each passage | the TEI has **no** speaker attribute; it has to be inferred |
| Split | Chapter-based: train 1–28 / val 29–33 / test 34–38 | adjacent lines from one exchange must not straddle train and test |
| Model | Italian GPT-2 small (124M) + LoRA | a few thousand words of data cannot support full fine-tuning |
| Control | Same model, same data, character fields removed from the prompt | separates "the character information" from "the fact of fine-tuning" |
| Baseline | Retrieve the most similar training line, copy it | tests whether the model is only paraphrasing |
| Evaluation | Six automatic metrics + a blind human page | automatic metrics scale; humans decide whether they measure the right thing |

---

## 2. What I actually did

### 2.1 Corpus: 637 attributed lines out of 2,914 quoted passages

The 38 chapters contain 2,914 quoted passages. The edition never says who is speaking. I attributed
them with surface rules:

- a quote followed by `disse / rispose` + a name → that person speaks (440 lines)
- name, then a colon, then a quote → that person speaks (170 lines)
- name, colon, quote directly, no speech verb → also counted (27 lines)

**Only 637 passages (21.9%) could be attributed.** The other 78% admit no rule.

Three cases are excluded on purpose, because counting them would mean counting errors:

1. in "said to X", X is the **addressee**, not the speaker;
2. a full stop between the quote and the name means the narration has moved on and the name no longer
   applies to this passage;
3. in "saw X", X is the object.

**Check:** 50 randomly sampled lines, hand-verified: 49 correct, 1 wrong (chapter 23, line 55 — a figure
from the narration taken for the speaker).

**This had consequences.** The 637 lines hold 8,526 words in total, median **4 words**. More than half
the lines are shorter than five words. Everything that fails later starts here.

### 2.2 Training: two conditions, one with the character, one without

| Condition | What the prompt contains | Purpose |
|---|---|---|
| C | character name + profile + two preceding lines | the system |
| A | only the two preceding lines | control: the gain must come from the character fields, not from training |
| B | no training; copy the most similar training line | baseline |

C and A use identical data (449 lines), identical hyper-parameters, identical seed. The only difference
is the two character lines in the prompt. That is the only way the difference between C and A can be
attributed to the character information.

Training took 78 s (C) and 65 s (A). Trainable parameters: 294,912, or 0.27% of the model.
Final validation loss: 4.676 (C) and 4.679 (A) — **a gap of 0.003, which was the first warning sign**:
the character fields were carrying almost nothing.

### 2.3 Generation: every condition, the same items

All conditions see the same test lines, decoded greedily (always the highest-probability token, no
sampling), so a rerun is bit-identical and every difference comes from the method.

### 2.4 Evaluation: six automatic metrics + a blind human page

Automatic:

1. similarity of the output to the hand-written character profile (`profile_sim`);
2. similarity of the output to the centroid of that character's other lines (`centroid_sim`) — **the
   more trustworthy of the two, because the reference is data, not my prose**;
3. similarity of the output to the preceding context (`coherence`);
4. grammar errors per 100 words (LanguageTool);
5. perplexity under the un-tuned base model;
6. diversity (distinct-1/2, self-BLEU-4).

Human: a self-contained page that shows two candidate replies labelled X / Y, with the condition labels
hidden, **and with the novel's real line withheld**, asking for three 1–5 scores: does this sound like
this character, is the Italian fluent, does it follow the context.

---

## 3. Results

### 3.1 Automatic metrics

| Condition | char. similarity (data ref.) | context | grammar err./100w | perplexity | mean words |
|---|---|---|---|---|---|
| A (no character) | 0.486 | 0.361 | 4.70 | 25.2 | 47.9 |
| B (retrieval) | **0.611** | **0.358** | 5.80 | 614 | 5.8 |
| C (character) | 0.490 | 0.351 | 3.10 | 31.0 | 51.1 |

C looks slightly better than A. Means alone do not settle this.

### 3.2 Paired test: is that difference more than noise

Same item, two methods, compared line by line (12 items):

| Metric | C − A | 95% interval | p | items where C > A |
|---|---|---|---|---|
| character similarity | +0.004 | [−0.066, +0.071] | 0.91 | 6/12 |
| profile similarity | +0.011 | [−0.048, +0.067] | 0.72 | 7/12 |
| context similarity | −0.010 | [−0.079, +0.065] | 0.80 | 4/12 |
| **perplexity** | **+5.81 (worse)** | [+2.26, +9.64] | **0.012** | 10/12 |
| grammar errors / 100 w | −1.77 (better) | [−3.53, −0.21] | 0.070 | 4/12 |

Paired bootstrap, 20,000 resamples, seed 2026; two-sided sign-flip permutation for p (`src/paired_stats.py`).

**Six out of twelve is a coin flip.** The two character metrics sit inside the noise: C is ahead on
`profile_sim` by 0.011 and on `centroid_sim` by 0.004, which is nothing against an item-level spread of
±0.07. Context similarity actually moves the wrong way, with C ahead on 4 of 12 items.

Two results point outside the noise, and they point in opposite directions. **Perplexity gets worse**
(+5.81, 10 of 12 items, p = 0.012): a language model finds C's lines harder to accept. **Grammar errors
go down** (−1.77 per 100 words, p = 0.070): C makes fewer outright mistakes. So the conditioning did
change the output — it made the Italian cleaner and the continuation less predictable — but it did not
move either character-similarity measure.

### 3.3 Human evaluation

One rater (me). A second rater could not be recruited before the deadline, so **there is no
inter-rater agreement** (κ = n/a) and this is reported as a single-rater measurement, not as a
two-rater study.

| Dimension | A | C | C − A | items where C > A |
|---|---|---|---|---|
| sounds like the character | 3.17 | 2.42 | −0.75 | 3/12 |
| fluent | 2.17 | 1.83 | −0.33 | 4/12 |
| follows the context | 3.00 | 2.42 | −0.58 | 2/12 |

The human scores put C **behind A on all three dimensions**, which agrees in direction with the
perplexity result.

Caveat: I am not a native Italian speaker, and the `cosى`-type character errors (should be `così`)
pulled my fluency judgements down. So the human numbers carry noise, but they do not contradict the
automatic ones.

### 3.4 The retrieval baseline looks best and is useless

B scores highest on character similarity (0.611) because it emits a sentence a character **actually
said**. But it averages 5.8 words (the others 48–51): it is a fragment that answers nothing, and its
perplexity is 614. It is similar because it is copying — and in 5 of the 12 items it copies **someone
else's** line.

---

## 4. Why it failed

Ordered by how much each one hurt.

### 4.1 Too little data, and too short

637 lines, 8,526 words, median 4 words. This is not "a bit small", it is two to three orders of
magnitude small. Most of what the model sees is three or four words ("Ebbene?", "Per burla?"), so what
it can learn is a register of short interjections. There is not enough long text for it to learn how a
person talks.

### 4.2 78% of the dialogue was thrown away

637 out of 2,914. What was lost is exactly the minor speakers — the innkeeper, the tailor, the notary —
whose voices are the most distinctive. Among the 18 retained speakers, Renzo alone holds 180 lines and
the rarest character holds 1. The label distribution is extremely unbalanced.

### 4.3 The context was the wrong context (the most fundamental failure)

The prompt carried "who he is + the last two lines". The model did not know:

- **where he is** (church, inn, the road out of Milan, a plague hut);
- **who he is talking to and what the relation is** (priest, fiancé, creditor, stranger) — which decides
  whether he says `lei` or `tu`, `padre` or `voi`;
- **what the situation is** (being hunted, lying, just been done a favour).

Without those three, the model can only imitate tone and fill in the rest. So:

- Agnese, an old woman, says *"io sono un uomo d'affari"* (I am a businessman);
- a seventeenth-century scene mentions *"papa Giovanni Paolo II"*;
- Renzo addresses *"il signor marchese"*, a title the novel never uses.

**This is a design error, not a tuning problem.** Dialogue generation is "who says what to whom, in
what situation". Supplying only *who* and *what was just said* asks the model to invent everything else.

### 4.4 The model is too small

124M parameters. It learns the rhythm of short lines and the common openings ("Ma non è vero?"), but
not the syntax of nineteenth-century Italian. C's and A's outputs often share their first tokens and
diverge later, which is what a model does when it has learned a neighbourhood of templates and walks
randomly inside it.

### 4.5 My measuring instrument was broken from the start

The first evaluation set took the **shortest** line per character, on the reasoning that short lines
are easier to generate. The result: 7 of 20 reference lines were three words or fewer ("Ebbene?").
**Nobody can guess those**, so those items were measuring noise.

I changed the filter to "reference ≥ 8 words, context ① ≥ 5 words, context ② ≥ 3 words". Of 88 test
lines, 12 qualify. The cost is a smaller sample and wider intervals; the gain is that the 12 items can
actually be judged.

**That mistake is itself part of the result.** An evaluation protocol is not valid because it was
written down; someone has to use it once.

---

## 5. What I would change

### 5.1 Doable immediately, no new data

1. **Complete the context**: add `[PLACE]` (where), `[ADDRESSEE]` (to whom, and the relation),
   `[SITUATION]` (one sentence). Filling these for 449 training lines is an afternoon of work.
2. **Let the relation pick the register**: a table of character relations → `Lei` / `tu` /
   `Vostra Eccellenza`. That is a rule's job, not a 124M model's guess.
3. **Replace the hand-written profile with a data-derived vector**: as it stands, `profile_sim` measures
   how much the output resembles *my* prose, not the character.

### 5.2 Needs time

4. **Attribute more lines**: 2,277 of the 2,914 are still unattributed. Train a speaker classifier on
   the 637 and use it to label the rest. Doubling coverage doubles every character's sample — the only
   route to improvement that does not require a new model.
5. **A larger base model** (1–3B Italian). This fixes fluency. It does **not** fix 637 lines, so it
   should come after 1–4, not instead of them.

### 5.3 What not to do

Do not expand 12 items to 200 and announce that significance improved. A larger sample makes the
estimate more precise. **The bottleneck is the data, so the estimate would simply approach zero more
precisely.**

---

## 6. What the project delivers

| Artifact | Path | Usable? |
|---|---|---|
| 637 dialogues with speakers (50 hand-checked) | `data/dialogues.csv` | yes; two runs are byte-identical |
| Two trained adapters (294,912 params each) | `out/lora_C_s42/`, `out/lora_A_s42/` | yes; 78 s to reproduce |
| Generations | `out/generations_{A,B,C}.json` | yes |
| Automatic metrics | `out/auto_metrics.json` | yes; reruns do not change the numbers |
| Blind rating page | `data/judge_dialogue.html` | yes; opens offline in any browser |
| Every script | `src/` | yes; the README gives the command order |
| Human ratings + summary | `data/judge_dialogue_ratings.csv`, `out/human_eval_single.json` | yes |

**Total machine time: about five minutes.** The constraint on this project was never compute; it was data.

---

## 7. Relation to the thesis

The thesis claims that the rule layer decides *what is said* and the model layer decides *how it is
said*.

This experiment effectively handed *what is said* to the model as well, and the content collapsed.
Only after the state fields (place, relation, situation) are in the prompt does the experiment test what
the thesis needs: given what has to be said, can the model say it like this person?

---

## Reproducing

`data/dialogues.csv` is the frozen corpus and is included, so everything downstream runs as-is.
Rebuilding it needs the TEI source of the novel at `data/xml/` (38 chapter files, not redistributed here).

```bash
python src/build_dialogues.py --alt                 # needs data/xml/
python src/audit_attribution.py --n 50
python src/finetune.py --cond C --seed 42
python src/finetune.py --cond A --seed 42
python src/generate.py --n 20 --seed 42
python src/eval_auto.py
python src/make_judge_pack.py --conditions A,C
python src/single_rater.py data/judge_dialogue_ratings.csv
python report/build_pdf.py
```

## Where every number comes from

| Number | File |
|---|---|
| 2,914 passages, 637 lines, 21.9% | `data/MANIFEST_dialogues.json`, `data/dialogues.csv` |
| 8,526 words, median 4 | `n_words` column of `data/dialogues.csv` |
| 49/50 correct | `data/attribution_audit_sample.csv` |
| loss curves | `out/train_C_s42.log`, `out/train_A_s42.log` |
| 294,912 parameters | `out/lora_C_s42/adapter_config.json` |
| automatic metrics | `out/auto_metrics.json` |
| paired test | `out/paired_stats.json` (`src/paired_stats.py`: bootstrap 20,000, seed 2026) |
| human scores | `data/judge_dialogue_ratings.csv` → `out/human_eval_single.json` |
