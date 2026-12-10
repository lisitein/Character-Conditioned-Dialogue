"""Frozen prompt templates for the three conditions.

Nothing here may be changed after the first generation run: the evaluation
protocol in docs/TASK_NLP_TAMBURINI.zh.md §3.2/§3.6 is fixed *before* results,
and the report reproduces these strings verbatim in an appendix.

Condition A  no character information at all — the same checkpoint, same text,
             with the [CHAR]/[PROFILE] block removed.  Answers: does the
             conditioning do anything?
Condition B  retrieval baseline at generation time (no model involved).
Condition C  the full template below, on the LoRA adapter.
"""

TEMPLATE_C = (
    "[CHAR] {speaker}\n"
    "[PROFILE] {profile}\n"
    "[CTX] {ctx_prev2} — {ctx_prev1}\n"
    "[REPLY]"
)

# A: identical layout minus the two conditioning fields.  Keeping the [CTX] block
# means the only difference between A and C is the conditioning — otherwise a
# lower score for A could just mean "it saw less text".
TEMPLATE_A = (
    "[CTX] {ctx_prev2} — {ctx_prev1}\n"
    "[REPLY]"
)

# Used only to build the *training* text: the target reply is appended.
SUFFIX_C = " {reply}"
SUFFIX_A = " {reply}"


def build_prompt(cond: str, speaker: str, profile: str, ctx_prev1: str, ctx_prev2: str) -> str:
    """Return the exact string handed to the tokenizer (no reply)."""
    ctx_prev1 = (ctx_prev1 or "").strip()
    ctx_prev2 = (ctx_prev2 or "").strip()
    if cond == "C":
        return TEMPLATE_C.format(speaker=speaker, profile=profile,
                                 ctx_prev1=ctx_prev1, ctx_prev2=ctx_prev2)
    if cond == "A":
        return TEMPLATE_A.format(ctx_prev1=ctx_prev1, ctx_prev2=ctx_prev2)
    raise ValueError(f"unknown condition {cond!r} (A or C; B is retrieval, no model)")


def build_full(cond: str, speaker: str, profile: str, ctx_prev1: str, ctx_prev2: str, reply: str) -> str:
    """prompt + reply, i.e. one training example."""
    return build_prompt(cond, speaker, profile, ctx_prev1, ctx_prev2) + " " + reply.strip()
