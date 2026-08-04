"""Scoring: the test-retest-normalized accuracy machinery (the paper's key
metric) — implemented now because it's pure logic; runnable the day data exists.

Definitions (1,000-people paper):
    retest consistency  = P(sitting1 == sitting2) per participant, over items
    raw accuracy        = P(agent == sitting1) per participant, over items
    normalized accuracy = raw / consistency   (1.0 = agent predicts the person
                          as well as the person predicts themselves 2 wks later)

Agents are scored per conditioning arm: interview | demographics | persona.
"""

from __future__ import annotations

import pandas as pd


def _wide(responses: pd.DataFrame, sitting: int) -> pd.DataFrame:
    s = responses[responses["sitting"] == sitting]
    return s.pivot(index="participant_id", columns="item_id", values="response")


def retest_consistency(responses: pd.DataFrame) -> pd.Series:
    """Per participant: share of items answered identically in both sittings.
    Sanity anchor: the paper's GSS figure is ~0.81 — if yours is ~0.95 or
    ~0.60, investigate the instrument before the agents."""
    s1, s2 = _wide(responses, 1), _wide(responses, 2)
    common = s1.columns.intersection(s2.columns)
    return (s1[common] == s2[common]).mean(axis=1).rename("consistency")


def raw_accuracy(predictions: pd.DataFrame, responses: pd.DataFrame) -> pd.DataFrame:
    """predictions: columns participant_id, item_id, arm, prediction.
    Scored against sitting 1 (the paper's convention). Returns per
    (participant, arm) accuracy."""
    s1 = responses[responses["sitting"] == 1][["participant_id", "item_id", "response"]]
    m = predictions.merge(s1, on=["participant_id", "item_id"], how="inner")
    m["hit"] = m["prediction"] == m["response"]
    return (m.groupby(["participant_id", "arm"])["hit"].mean()
             .rename("raw_accuracy").reset_index())


def normalized_accuracy(predictions: pd.DataFrame,
                        responses: pd.DataFrame) -> pd.DataFrame:
    """The headline table: per (participant, arm) raw and normalized accuracy,
    with the participant's own consistency as the ceiling column."""
    acc = raw_accuracy(predictions, responses)
    cons = retest_consistency(responses)
    out = acc.merge(cons, on="participant_id")
    out["normalized_accuracy"] = out["raw_accuracy"] / out["consistency"]
    return out


def leakage_check(protocol_text: str, items: list[dict],
                  embed=None, threshold: float = 0.8) -> list[str]:
    """Return item_ids whose question text is suspiciously similar to any
    protocol anchor/follow-up. `embed`: injected text->vector fn (LLM
    embedding API). TODO(Phase 0): wire an embedding backend; until then this
    raises rather than silently passing."""
    raise NotImplementedError("Phase 0: wire an embedding backend")
