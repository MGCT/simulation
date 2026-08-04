"""Prompt construction for the three conditioning levels (SPEC A4).

Level 1: demographics only            (the floor — Project 1's setup)
Level 2: demographics + k raw Q/A     (SOEP paper's winning format)
Level 3: demographics + summary of k  (the format contrast)

The conditioning/held-out item split is enforced here: build_prompt refuses to
condition on the item being predicted.

LLM backend: reuse `01-opinion-dynamics/llm_backend.py` (OpenAICompatBackend
with retry/backoff) — import path wired in run_silicon_sample.py, not here.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Respondent:
    rid: str
    demographics: dict[str, str]            # e.g. {"age": "34", "education": "college"}
    history: list[tuple[str, str, str]] = field(default_factory=list)
    # (item_id, question_text, answer_text) — REAL answers, conditioning pool only


SYSTEM = (
    "You are answering a survey as the specific person described below. "
    "Answer as that person would, based only on who they are. "
    "Reply with the answer option text only."
)


def demographic_block(r: Respondent) -> str:
    return "About you:\n" + "\n".join(f"- {k}: {v}" for k, v in r.demographics.items())


def history_block_raw(r: Respondent, k: int) -> str:
    """Level 2: verbatim past Q/A dialogue — do NOT summarize (SPEC A4)."""
    lines = [f"Q: {q}\nA: {a}" for (_, q, a) in r.history[:k]]
    return "Your previous survey answers:\n\n" + "\n\n".join(lines)


def history_block_summary(r: Respondent, k: int, summarize) -> str:
    """Level 3: same k answers compressed to a persona paragraph.
    `summarize` is an injected LLM call: list[(q, a)] -> str.  Generated ONCE
    per respondent and cached by the runner (it costs a call)."""
    return "About your views:\n" + summarize([(q, a) for (_, q, a) in r.history[:k]])


def build_prompt(r: Respondent, level: int, k: int, item_id: str,
                 question_text: str, options: list[str],
                 summary_text: str | None = None) -> list[dict]:
    """Messages for one respondent x item prediction. Raises if the target item
    appears in the conditioning history (leakage guard)."""
    if any(h[0] == item_id for h in r.history[:k]):
        raise ValueError(f"leakage: {item_id} present in conditioning history of {r.rid}")
    parts = [demographic_block(r)]
    if level == 2 and k > 0:
        parts.append(history_block_raw(r, k))
    elif level == 3 and k > 0:
        if summary_text is None:
            raise ValueError("level 3 needs a precomputed summary_text")
        parts.append("About your views:\n" + summary_text)
    parts.append(f"Question: {question_text}\nOptions: {' / '.join(options)}")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n\n".join(parts)}]
