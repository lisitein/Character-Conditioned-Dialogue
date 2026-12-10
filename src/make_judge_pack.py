"""Build the blind judging page for a pair of conditions.

    python src/make_judge_pack.py

Writes
    data/judge_dialogue.html   self-contained page, opens offline
    data/judge_key.json        item_id -> {X: condition, Y: condition}   (do not ship to raters)
    data/MANIFEST_judge.json   sha256 of the page + the seed + the permutation hash

What the rater sees, per item: the character, the two preceding quotes (plus an earlier
scene-setting line), and the candidate replies labelled X / Y in an order shuffled per item by `--seed`. What the
rater does NOT see: the condition labels, and — deliberately — the novel's real
line, because a judge who can see the reference rewards paraphrase and stops
judging style.

Scoring: three 1–5 scales per candidate
    *character*   does this sound like THIS character saying it?
    *fluency*     is it well-formed Italian?
    *coherence*   does it answer the context?
Plus a free-text note. Export writes judge_dialogue_ratings.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "out"
HTML = DATA / "judge_dialogue.html"
KEY = DATA / "judge_key.json"
MANIFEST = DATA / "MANIFEST_judge.json"

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Blind rating · character-conditioned dialogue</title>
<style>
:root{--bg:#12141a;--card:#1b1e26;--fg:#e8e8e8;--dim:#9aa0a6;--acc:#e05252;--ok:#3fa66b;--bd:#2c313c}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"Segoe UI",Roboto,"Helvetica Neue",sans-serif}
header{position:sticky;top:0;z-index:5;background:#0e1015;border-bottom:1px solid var(--bd);padding:14px 22px;display:flex;gap:26px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0;font-weight:600}
header .hint{color:var(--dim);font-size:13px}
.bar{margin-left:auto;display:flex;gap:18px;align-items:center;font-size:14px}
.bar b{color:var(--acc)}
button{font:inherit;background:#252a34;color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:6px 12px;cursor:pointer}
button:hover{background:#2f3542}
button.sel{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
#save{background:var(--ok);border-color:var(--ok);color:#fff;font-weight:600}
.wrap{max-width:1080px;margin:0 auto;padding:22px}
.item{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:18px 20px;margin-bottom:22px}
.item.done{border-color:var(--ok)}
.hdr{display:flex;gap:14px;align-items:baseline;font-size:13px;color:var(--dim);margin-bottom:10px}
.hdr .who{font-size:16px;color:var(--acc);font-weight:600}
.ctx{background:#0f1116;border-left:3px solid #3d4453;padding:10px 14px;border-radius:4px;color:#c9cdd4;font-size:14px;margin-bottom:16px}
.ctx div+div{margin-top:6px}
.ctx i{color:#7b8494;font-style:normal;font-size:12px;display:block}
.ctx .far{opacity:.62;border-left:2px solid #2a2f3a;padding-left:10px}
.ctx .note{color:#6f7787;font-size:11.5px;margin-top:8px;border-top:1px dashed #2a2f3a;padding-top:6px}
.cand{border:1px solid var(--bd);border-radius:8px;padding:12px 14px;margin-bottom:14px;background:#171a21}
.cand .lab{display:inline-block;width:24px;height:24px;line-height:24px;text-align:center;border-radius:50%;background:#2d3341;font-weight:700;font-size:13px;margin-right:8px}
.cand .txt{font-size:15.5px;color:#f0f1f3;margin:8px 0 12px}
.scales{display:grid;grid-template-columns:110px 1fr;gap:8px 14px;align-items:center;font-size:13px;color:var(--dim)}
.scales .btns{display:flex;gap:6px}
.scales button{padding:4px 11px;min-width:36px}
textarea{width:100%;margin-top:10px;background:#0f1116;color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:8px;font:inherit;font-size:13px;resize:vertical;min-height:38px}
.foot{color:var(--dim);font-size:12px;margin:40px 0 20px;text-align:center}
</style></head><body>
<header>
  <h1>Blind rating · conditions A vs C</h1>
  <span class="hint">There is no line to guess: the original text cannot be recovered from this. Judge only whether the reply reads like something this character would say (1 = not at all, 5 = very much). The two candidates come from two different systems; both produced a complete reply, and neither is the "correct answer".</span>
  <div class="bar">
    <span>Rated <b id="done">0</b>/__N__</span>
    <button id="save">Export CSV</button>
  </div>
</header>
<div class="wrap" id="items"></div>
<div class="foot">Candidate order is randomised per item. Keep the exported filename judge_dialogue_ratings.csv.</div>
<script>
const DATA = __DATA__;
const state = {};
const LABELS = ['X','Y'];
const DIMS = [['character','is this the character'],['fluency','is the Italian fluent'],['coherence','does it follow the context']];
const wrap = document.getElementById('items');
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
DATA.forEach(function(d,idx){
  const el = document.createElement('div');
  el.className='item'; el.id='it'+idx;
  let html = '<div class="hdr"><span>#'+(idx+1)+'</span><span>cap '+d.chapter+'</span><span class="who">'+esc(d.speaker)+'</span></div>';
  html += '<div class="ctx">'
        + (d.ctx_prev3 ? '<div class="far"><i>earlier line ⓪ (scene only; the model never saw this)</i>'+esc(d.ctx_prev3)+'</div>' : '')
        + (d.ctx_prev2 ? '<div><i>context ① earlier'+' · '+(d.who_prev2?esc(d.who_prev2):'unattributed')+'</i>'+esc(d.ctx_prev2)+'</div>' : '')
        + '<div><i>context ② immediately before'+' · '+(d.who_prev1?esc(d.who_prev1):'unattributed')+'</i>'+esc(d.ctx_prev1||'(none)')+'</div>'
        + '<div class="note">① then ② is the order of time; either line may be spoken by someone other than '+esc(d.speaker)+'.</div></div>';
  d.candidates.forEach(function(c,i){
    const k = d.item_id+'|'+c.label;
    html += '<div class="cand"><div><span class="lab">'+c.label+'</span></div>'
          + '<div class="txt">'+esc(c.text||'(empty output)')+'</div><div class="scales">';
    DIMS.forEach(function(dm){
      html += '<span>'+dm[0]+' <span style="color:#5c6474">· '+dm[1]+'</span></span><span class="btns" data-k="'+k+'" data-dim="'+dm[0]+'">';
      for(let v=1;v<=5;v++) html += '<button data-v="'+v+'">'+v+'</button>';
      html += '</span>';
    });
    html += '</div><textarea placeholder="note (optional)"></textarea></div>';
  });
  el.innerHTML = html;
  el.querySelectorAll('.btns button').forEach(function(b){
    b.onclick = function(){
      const span = b.parentElement, k = span.dataset.k, dim = span.dataset.dim;
      state[k] = state[k] || {};
      state[k][dim] = +b.dataset.v;
      span.querySelectorAll('button').forEach(x=>x.classList.toggle('sel', x===b));
      refresh();
    };
  });
  el.querySelectorAll('textarea').forEach(function(ta,i){
    const k = d.item_id+'|'+LABELS[i];
    ta.oninput = function(){ state[k]=state[k]||{}; state[k].note = ta.value; };
  });
  wrap.appendChild(el);
});
function refresh(){
  let done=0;
  DATA.forEach(function(d){
    const ok = d.candidates.every(c => { const s=state[d.item_id+'|'+c.label]||{}; return DIMS.every(dm=>s[dm[0]]); });
    if(ok) done++;
    const el=document.getElementById('it'+DATA.indexOf(d)); if(el) el.classList.toggle('done', ok);
  });
  document.getElementById('done').textContent=done;
}
document.getElementById('save').onclick=function(){
  const cols=['item_id','chapter','speaker','candidate','character','fluency','coherence','note'];
  const q=s=>'"'+String(s==null?'':s).replace(/"/g,'""')+'"';
  const lines=[cols.join(',')];
  DATA.forEach(function(d){
    d.candidates.forEach(function(c){
      const s=state[d.item_id+'|'+c.label]||{};
      lines.push([d.item_id,d.chapter,d.speaker,c.label,s.character||'',s.fluency||'',s.coherence||'',s.note||''].map(q).join(','));
    });
  });
  const blob=new Blob(['\\ufeff'+lines.join('\\r\\n')],{type:'text/csv;charset=utf-8'});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob);
  a.download='judge_dialogue_ratings.csv'; a.click(); URL.revokeObjectURL(a.href);
};
refresh();
</script></body></html>
"""


def load(cond):
    return json.loads((OUT / f"generations_{cond}.json").read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--conditions", default="A,C",
                    help="comma-separated conditions shown on the page; B is a "
                         "2-3-word retrieval fragment and cannot be scored on reply quality")
    args = ap.parse_args(argv)

    conds_shown = [c.strip() for c in args.conditions.split(",") if c.strip()]
    gens = {c: load(c) for c in conds_shown}
    by_item = {c: {it["item_id"]: it for it in gens[c]["items"]} for c in gens}
    item_ids = sorted(by_item["C"])
    for c in conds_shown[1:]:
        assert set(item_ids) == set(by_item[c]), f"conditions cover different items ({c})"

    # who said the two context lines: the generation files keep only the text, the CSV keeps the
    # speakers. A rater who cannot see who is talking cannot judge "does this answer the context".
    ctx_who, ctx3, rows_by_ch = {}, {}, {}
    with (ROOT / "data" / "dialogues.csv").open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            ctx_who[(str(r["chapter"]), str(r["turn"]))] = {"prev1": r.get("ctx_speaker_prev1", ""),
                                                  "prev2": r.get("ctx_speaker_prev2", "")}
            rows_by_ch.setdefault(str(r["chapter"]), []).append(r)
    for ch, lst in rows_by_ch.items():
        lst.sort(key=lambda r: int(r["turn"]))
        # two *attributed turns* earlier in the same chapter (plus prev1/prev2 above), for scene context only.
        # (An earlier version used lst[i-3], i.e. the third row back in the CSV, which for the first
        #  rows of a chapter does not exist -> the scene line silently disappeared. Hence the clamp.)
        for i, r in enumerate(lst):
            if i >= 2:
                three = lst[i - 2]
                ctx3[(str(ch), str(r["turn"]))] = {"text": three["text"], "who": three["speaker"]}

    rng = random.Random(args.seed)
    order = item_ids[:]
    rng.shuffle(order)                            # item order shuffled too, not only candidates

    payload, key = [], {}
    labels = ["X", "Y"][:len(conds_shown)]
    for iid in order:
        base = by_item["C"][iid]
        conds = list(conds_shown)
        rng.shuffle(conds)
        key[iid] = dict(zip(labels, conds))
        cands = []
        for lab, cond in zip(labels, conds):
            it = by_item[cond][iid]
            cands.append({"label": lab, "text": it["output"]})
        payload.append({
            "item_id": iid, "chapter": base["chapter"], "speaker": base["speaker"],
            "ctx_prev1": base["ctx_prev1"] or "",
            "ctx_prev2": base["ctx_prev2"] or "",
            "ctx_prev3": ctx3.get((str(base["chapter"]), str(base["turn"])), {}).get("text", "") or "",
            "who_prev3": ctx3.get((str(base["chapter"]), str(base["turn"])), {}).get("who", "") or "",
            "who_prev1": ctx_who.get((str(base["chapter"]), str(base["turn"])), {}).get("prev1", ""),
            "who_prev2": ctx_who.get((str(base["chapter"]), str(base["turn"])), {}).get("prev2", ""),
            "candidates": cands,
        })

    html = PAGE.replace("__N__", str(len(payload))).replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    HTML.parent.mkdir(parents=True, exist_ok=True)
    HTML.write_text(html, encoding="utf-8")
    KEY.write_text(json.dumps({"seed": args.seed, "n_items": len(payload), "key": key},
                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    perm = json.dumps({k: v for k, v in sorted(key.items())}, sort_keys=True)
    manifest = {
        "n_items": len(payload),
        "n_candidates": len(conds_shown),
        "shuffle_seed": args.seed,
        "generations": {c: hashlib.sha256((OUT / f"generations_{c}.json").read_bytes()).hexdigest()
                        for c in conds_shown},
        "html_sha256": hashlib.sha256(HTML.read_bytes()).hexdigest(),
        "key_sha256": hashlib.sha256(KEY.read_bytes()).hexdigest(),
        "permutation_sha256": hashlib.sha256(perm.encode()).hexdigest(),
        "warning": "judge_key.json must NOT be given to raters; publish it only after the scores are in.",
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {HTML.relative_to(ROOT)}  ({len(payload)} items × {len(conds_shown)} candidates)")
    print(f"wrote {KEY.relative_to(ROOT)}  (keep private)")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
