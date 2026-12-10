"""Build the speaker-attributed dialogue corpus for the L3 style-generation project.

Input   data/xml/cap1.xml … cap38.xml            (Quarantana TEI, word-tokenised)
        data/characters.yaml         (canonical names, aliases, profiles)
Output  data/dialogues.csv           (637 rule-attributed turns, train/val/test)
        data/MANIFEST_dialogues.json (sha256 + counts, for the report)

Why this file exists
--------------------
The TEI has **no speaker attribute**.  Every «…» segment must be attributed by a
surface rule, and the report has to state how many segments that rule recovers
(§3 of docs/TASK_NLP_TAMBURINI.zh.md).  Two rules are used:

    POST  » …, <verb> …, <Name>        e.g. «Vada» disse don Rodrigo,
    PRE   <Name> …, <verb> … «        e.g. Renzo disse: «…

Both windows are clipped to the paragraph that contains the quote, so a name in
the *next* paragraph can never be borrowed.  Names are matched against the
alias whitelist in characters.yaml, never against "any capitalised token" —
that is what produced the `Poi` false positives the task book warns about.

The alternation heuristic (`--alt`) is reported, not used: consecutive turns of a
two-party exchange can be inferred once one of them is attributed, but the
baseline corpus stays at the rule-attributed set so the row count is auditable.

Run:  python src/build_dialogues.py
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]          # manzoniAI/
XML_DIR = ROOT / "data" / "xml"
DATA_DIR = ROOT / "data"
CHARS_YAML = DATA_DIR / "characters.yaml"
OUT_CSV = DATA_DIR / "dialogues.csv"
OUT_ALT = DATA_DIR / "dialogues_alt.csv"
MANIFEST = DATA_DIR / "MANIFEST_dialogues.json"

N_CHAPTERS = 38
SPLIT_RANGES = [("train", 1, 28), ("val", 29, 33), ("test", 34, 38)]
CTX_CHARS = 400          # ctx_prev* are truncated to this many characters
MIN_QUOTE_CHARS = 4      # the task book's count used len(s.strip()) > 3

# --- TEI plumbing ------------------------------------------------------------
FIG_P = re.compile(r"<p\b[^>]*>\s*(?:<figure\b.*?</figure>\s*)+</p>", re.S)
P_EL = re.compile(r"<p\b[^>]*>(.*?)</p>", re.S)
TAG = re.compile(r"<[^>]+>")
QUOTE = re.compile(r"«\s*(.+?)\s*»", re.S)
WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
PREPS = {"a", "ad", "al", "alla", "allo", "ai", "agli", "all",
         "di", "del", "della", "dello", "dei", "degli", "dall",
         "da", "dal", "dalla", "dallo", "dai", "dagli",
         "per", "con", "su", "sul", "sulla", "sullo", "sui",
         "in", "nel", "nella", "nello", "nei", "negli",
         "tra", "verso", "contro", "sopra", "sotto",
         "senza", "presso", "accanto", "davanti", "dinanzi"}
# "fra" is deliberately NOT here: in this novel it is almost always the title of
# a friar ("disse fra Cristoforo"), never the preposition.
DATIVE_PREPS = PREPS
PUNCT_SPACE = re.compile(r"\s+([,.;:!?»%)\]])")
OPEN_SPACE = re.compile(r"«\s+")
APOS_SPACE = re.compile(r"'\s+(?=[A-Za-zÀ-ÖØ-öø-ÿ])")
WS = re.compile(r"\s+")


def tidy(s: str) -> str:
    """Collapse the whitespace the tag-stripper inserted, and repair punctuation."""
    s = WS.sub(" ", s)
    s = OPEN_SPACE.sub("«", s)
    s = PUNCT_SPACE.sub(r"\1", s)
    s = APOS_SPACE.sub("'", s)
    return s.strip()


def chapter_text(ch: int):
    """Return (text, para_spans) for one chapter.

    text        all paragraphs joined with a single space
    para_spans  list of (start, end) offsets into text, one per <p>
    """
    raw = (XML_DIR / f"cap{ch}.xml").read_text(encoding="utf-8")
    raw = FIG_P.sub("", raw)
    parts, spans, pos = [], [], 0
    for m in P_EL.finditer(raw):
        t = tidy(TAG.sub(" ", m.group(1)))
        if not t:
            continue
        if parts:
            pos += 1                      # the joining space
        spans.append((pos, pos + len(t)))
        parts.append(t)
        pos += len(t)
    return " ".join(parts), spans


def para_of(spans, off: int) -> int:
    starts = [s for s, _ in spans]
    return max(0, bisect.bisect_right(starts, off) - 1)


def norm_tokens(s: str):
    """Words for matching: lowercase, de-accented, apostrophes kept."""
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return [w for w in WORD.findall(s.replace("'", ""))]


# --- name / verb matching ----------------------------------------------------
class Lexicon:
    def __init__(self, path: Path):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.version = str(cfg.get("version", "?"))
        self.profiles = {}
        self.alias_to_canon = {}
        self.alias_norms = {}       # tuple of words -> canon
        for c in cfg["characters"]:
            self.profiles[c["canon"]] = c.get("profile", "")
            for a in c["aliases"]:
                self.alias_to_canon[a] = c["canon"]
                self.alias_norms[tuple(norm_tokens(a))] = c["canon"]
        self.aliases_false = {tuple(norm_tokens(a)) for a in cfg.get("aliases_false", [])}
        self.verbs = {tuple(norm_tokens(v))[0] for v in cfg["verbs"] if norm_tokens(v)}
        # longest alias first, so "lorenzo tramaglino" beats "lorenzo"
        self.max_alias_len = max(len(k) for k in self.alias_norms)

    def find_name(self, toks, lo: int, hi: int, dative_veto: bool = True):
        """First alias fully inside toks[lo:hi] -> (canon, start, end).

        With `dative_veto`, a name governed by a preposition ("disse ad Agnese",
        "all'orecchio di don Rodrigo") is rejected and None is returned: that
        name is the ADDRESSEE of the turn, not its speaker.  "fra"/"padre"/"don"
        are titles, not prepositions, and are exempt.
        """
        for start in range(lo, hi):
            for n in range(min(self.max_alias_len, hi - start), 0, -1):
                key = tuple(toks[start:start + n])
                if key in self.alias_norms:
                    if dative_veto and start > 0 and toks[start - 1] in DATIVE_PREPS:
                        return None, None, None
                    return self.alias_norms[key], start, start + n
        return None, None, None

    def find_verb(self, toks, lo: int, hi: int):
        """First attribution verb index inside toks[lo:hi], or None."""
        for i in range(lo, hi):
            if toks[i] in self.verbs:
                return i
        return None


def prev_nonspace(text: str, i: int) -> str:
    """Character immediately before offset i, skipping spaces; '' at start."""
    j = i - 1
    while j >= 0 and text[j] in " \t\n":
        j -= 1
    return text[j] if j >= 0 else ""


def attribute(text, spans, q_start, q_end, lex: Lexicon):
    """Return (canon, raw_surface, rule) for the quote text[q_start:q_end].

    Ownership of an attribution clause that sits between two quotes is decided
    by the punctuation Manzoni puts before the next «:

        «A,» disse X: «B»     colon  -> the clause opens B   (PRE)
        «A,» disse X. «B»     period -> the clause closes A  (POST)
        «A,» disse X, «B»     comma  -> the clause opens B   (PRE)

    Without this test the two rules both fire on the same clause, which
    double-counts a turn and puts the label on the wrong side.
    """
    p_close = para_of(spans, q_end)
    p_open = para_of(spans, q_start)

    # ---- POST: » …, verb …, Name ------------------------------------------
    a = q_end + 1
    b = spans[p_close][1]
    nxt = text.find("«", a, b)
    if nxt != -1:
        b = nxt            # the clause never reaches past the next quote
    # NOTE: a clause ending in "," or ":" ("«A,» disse X, «B»") introduces a
    # *split speech*: it belongs to both halves, so the quote A keeps it and the
    # PRE rule will label B with the same name.  A clause ending in "." only
    # closes A — see the period guard below.
    post = text[a:b]
    ptok = norm_tokens(post)
    if ptok:
        v = lex.find_verb(ptok, 0, min(len(ptok), 14))
        if v is not None:
            # 2 tokens of slack before the verb, 6 after it: Manzoni writes
            # "disse don Abbondio:", rarely a name far from the verb.
            canon, s, e = lex.find_name(ptok, max(0, v - 2), min(len(ptok), v + 6))
            if canon:
                return canon, " ".join(ptok[s:e]), "post"

    # ---- PRE: Name …, verb … « --------------------------------------------
    if prev_nonspace(text, q_start) in {".", ";", "?", "!"}:
        return None, None, None      # a full stop closes the PREVIOUS quote
    a2 = spans[p_open][0]
    prv = text.rfind("»", a2, q_start)
    if prv != -1:
        a2 = prv + 1
    pre = text[a2:q_start]
    qtok = norm_tokens(pre)

    # Manzoni interleaves narration inside a spoken stretch:
    #   «Fatelo venir subito,» disse Federigo, «e con lui il parroco qui della
    #   chiesa. Il cappellano uscì ... E stette ... soggiunse: «sua signoria …»
    # A sentence break *inside* the pre-window means the narrator took the floor
    # and the following quote is a NEW turn, not a continuation of the one the
    # window started in.  Conservative on purpose: it costs a few real splits.
    if ". " in pre:
        return None, None, None

    if qtok:
        tail_lo = max(0, len(qtok) - 16)
        v = lex.find_verb(qtok, tail_lo, len(qtok))
        if v is not None:
            canon, s, e = lex.find_name(qtok, max(tail_lo, v - 6), min(len(qtok), v + 5))
            # "guardando Lucia, diceva: «…»" — a gerund takes the name as its
            # OBJECT, and the attribution verb that follows belongs to someone
            # else.  Veto only that shape: gerund before the name, verb after it.
            if canon and s > 0 and qtok[s - 1].endswith(("ando", "endo")) and v < s:
                canon = None
            if canon and e >= len(qtok) - 4:       # name must sit right before «
                return canon, " ".join(qtok[s:e]), "pre"
        canon, s, e = lex.find_name(qtok, max(0, len(qtok) - 4), len(qtok))
        if canon:
            return canon, " ".join(qtok[s:e]), "pre-noverb"

    return None, None, None


def split_of(ch: int) -> str:
    for name, lo, hi in SPLIT_RANGES:
        if lo <= ch <= hi:
            return name
    raise ValueError(ch)


def sha256_files(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()


def build(lex: Lexicon, write_alt: bool, verbose: bool):
    rows, alt_rows = [], []
    stats = Counter()
    per_chapter = []
    all_quotes = 0
    short_quotes = 0
    cross_para = 0

    for ch in range(1, N_CHAPTERS + 1):
        text, spans = chapter_text(ch)
        quotes = [(m.start(), m.end(), m.group(1)) for m in QUOTE.finditer(text)]
        all_quotes += len(quotes)
        short_quotes += sum(1 for _, _, t in quotes if len(t.strip()) <= 3)

        # attribute every quote first; alternation needs the whole sequence
        seq = []
        for qi, (qs, qe, inner) in enumerate(quotes):
            canon, raw, rule = attribute(text, spans, qs, qe, lex)
            if para_of(spans, qs) != para_of(spans, qe):
                cross_para += 1
            seq.append({
                "qi": qi, "start": qs, "end": qe,
                "text": tidy(inner), "speaker": canon,
                "raw": raw, "rule": rule,
            })
            stats[f"rule:{rule or 'none'}"] += 1

        # ---- alternation heuristic (two-party runs only) -------------------
        inferred = []
        for i, cur in enumerate(seq):
            if cur["speaker"]:
                continue
            prev = next((seq[j]["speaker"] for j in range(i - 1, -1, -1) if seq[j]["speaker"]), None)
            nxt = next((seq[j]["speaker"] for j in range(i + 1, len(seq)) if seq[j]["speaker"]), None)
            if prev and nxt and prev != nxt:
                cur["inf"] = prev
                inferred.append(cur)

        # ---- emit rule-attributed turns ------------------------------------
        n_ch = 0
        for cur in seq:
            if not cur["speaker"]:
                continue
            prevq = [seq[j] for j in range(max(0, cur["qi"] - 2), cur["qi"])]
            row = {
                "chapter": ch,
                "turn": cur["qi"],
                "speaker": cur["speaker"],
                "speaker_raw": cur["raw"],
                "text": cur["text"],
                "ctx_prev1": prevq[-1]["text"][:CTX_CHARS] if len(prevq) >= 1 else "",
                "ctx_prev2": prevq[-2]["text"][:CTX_CHARS] if len(prevq) >= 2 else "",
                "ctx_speaker_prev1": prevq[-1]["speaker"] or "" if prevq else "",
                "ctx_speaker_prev2": prevq[-2]["speaker"] or "" if len(prevq) >= 2 else "",
                "n_words": len(cur["text"].split()),
                "attribution_rule": cur["rule"],
                "split": split_of(ch),
            }
            rows.append(row)
            n_ch += 1
        per_chapter.append((ch, len(quotes), n_ch, len(inferred)))

        if write_alt:
            for cur in inferred:
                alt_rows.append({
                    "chapter": ch,
                    "turn": cur["qi"],
                    "speaker": cur["inf"],
                    "text": cur["text"],
                    "attribution_rule": "alternation",
                    "split": split_of(ch),
                })

    rows.sort(key=lambda r: (r["chapter"], r["turn"]))
    fields = list(rows[0].keys())
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    if write_alt:
        with OUT_ALT.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(alt_rows[0].keys()))
            w.writeheader()
            w.writerows(alt_rows)

    speakers = Counter(r["speaker"] for r in rows)
    splits = Counter(r["split"] for r in rows)
    rules = Counter(r["attribution_rule"] for r in rows)

    manifest = {
        "generated_by": "src/build_dialogues.py",
        "characters_yaml_version": lex.version,
        "source_sha256": sha256_files(sorted(XML_DIR.glob("cap*.xml"))),
        "output": str(OUT_CSV.relative_to(ROOT)).replace("\\", "/"),
        "output_sha256": hashlib.sha256(OUT_CSV.read_bytes()).hexdigest(),
        "n_rows": len(rows),
        "n_quotes_total": all_quotes,
        "n_quotes_short_skipped_note": short_quotes,
        "n_quotes_cross_paragraph": cross_para,
        "attribution_rate_over_all_quotes": round(len(rows) / all_quotes, 4),
        "rules": dict(rules),
        "speakers": dict(speakers.most_common()),
        "splits": dict(splits),
        "split_ranges": {n: [lo, hi] for n, lo, hi in SPLIT_RANGES},
        "columns": fields,
        "deterministic": "no randomness; two runs must produce an identical sha256",
    }
    if write_alt:
        manifest["alt_output"] = str(OUT_ALT.relative_to(ROOT)).replace("\\", "/")
        manifest["alt_output_sha256"] = hashlib.sha256(OUT_ALT.read_bytes()).hexdigest()
        manifest["alt_n_rows"] = len(alt_rows)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- console report -----------------------------------------------------
    print(f"quotes in corpus      : {all_quotes}  (<=3 chars: {short_quotes}, cross-paragraph: {cross_para})")
    print(f"attributed turns      : {len(rows)}  ({len(rows)/all_quotes:.1%} of all quotes)")
    print(f"rules                 : {dict(rules)}")
    print(f"splits                : {dict(splits)}")
    if write_alt:
        print(f"alternation-only      : {len(alt_rows)}  -> {OUT_ALT.name}")
    print("\nspeakers (>=5 turns):")
    for s, c in speakers.most_common():
        if c >= 5:
            print(f"  {s:<16s}{c:4d}")
    print(f"\n  ({len(speakers)} distinct speakers, {sum(1 for c in speakers.values() if c < 5)} of them with <5 turns)")

    false_speakers = {"poi", "ma", "cosi", "dio", "il", "la"}
    bad = [s for s in speakers
           if norm_tokens(s) and tuple(norm_tokens(s)) in lex.aliases_false
           or norm_tokens(s)[:1] and norm_tokens(s)[0] in false_speakers]
    print("\nfalse-positive speakers:", bad or "none  ✓")
    print("\nper chapter (quotes / attributed / inferred):")
    for ch, nq, na, ni in per_chapter:
        print(f"  cap{ch:<3d}{nq:5d}{na:7d}{ni:7d}")
    print(f"\nwrote {OUT_CSV}\nwrote {MANIFEST}")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--alt", action="store_true", help="also write the alternation-inferred turns")
    ap.add_argument("--sample", type=int, default=0, help="print N random rows for eyeballing")
    args = ap.parse_args(argv)

    lex = Lexicon(CHARS_YAML)
    man = build(lex, write_alt=args.alt, verbose=False)

    if args.sample:
        with OUT_CSV.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        import random
        random.seed(0)
        for r in random.sample(rows, min(args.sample, len(rows))):
            print("-" * 78)
            print(f"cap{r['chapter']} turn{r['turn']}  [{r['speaker']}]  rule={r['attribution_rule']}")
            print(f"  prev1 : {r['ctx_prev1'][:110]}")
            print(f"  text  : {r['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
