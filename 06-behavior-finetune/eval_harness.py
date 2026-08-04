"""Distributional evaluation for behavior prediction — EMNLP SOCRATES §3.2,
reimplemented before reading their code (per SPEC Part E).

Data format (long, one row per response — both ground truth and predictions):
    study_id, condition_id, outcome_id, participant_id, response (numeric)

Metrics per (study, condition, outcome) cell, then averaged per study, then
across studies:
    wasserstein  — W1 between predicted and true response distributions,
                   each standardized to [0,1] by the TRUE cell's scale bounds
    accuracy     — 1 - mean |pred - true| / (r_max - r_min), matched by
                   participant (the individual metric)
Bounds reported with every run:
    empirical_best — bootstrap W1 of the true data vs itself (noise floor)
    uniform_guess  — W1 of the true data vs a uniform distribution on [0,1]

Self-test: `uv run python eval_harness.py` — synthetic data must show
floor << uniform, and must reproduce the accuracy-vs-distribution tension
(a mean-predictor beats a sampled predictor on accuracy but loses badly on
distribution). That tension is the paper's core measurement point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

CELL = ["study_id", "condition_id", "outcome_id"]


def _std01(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (x - lo) / max(hi - lo, 1e-9)


def _per_study(cell_scores: pd.DataFrame, col: str) -> float:
    """Average within study first, then across studies (paper's convention)."""
    return float(cell_scores.groupby("study_id")[col].mean().mean())


def distribution_alignment(truth: pd.DataFrame, pred: pd.DataFrame) -> dict:
    rows = []
    rng = np.random.default_rng(0)
    for key, t in truth.groupby(CELL):
        p = pred.merge(pd.DataFrame([dict(zip(CELL, key))]), on=CELL)
        if len(p) == 0:
            continue
        lo, hi = t["response"].min(), t["response"].max()
        tv = _std01(t["response"].to_numpy(float), lo, hi)
        pv = _std01(p["response"].to_numpy(float), lo, hi)
        boot = np.mean([
            wasserstein_distance(tv, tv[rng.integers(0, len(tv), len(tv))])
            for _ in range(100)
        ])
        rows.append({**dict(zip(CELL, key)),
                     "wasserstein": wasserstein_distance(tv, pv),
                     "empirical_best": float(boot),
                     "uniform_guess": wasserstein_distance(tv, rng.random(2000))})
    cells = pd.DataFrame(rows)
    return {"wasserstein": _per_study(cells, "wasserstein"),
            "empirical_best": _per_study(cells, "empirical_best"),
            "uniform_guess": _per_study(cells, "uniform_guess"),
            "cells": cells}


def individual_accuracy(truth: pd.DataFrame, pred: pd.DataFrame) -> float:
    m = truth.merge(pred, on=CELL + ["participant_id"], suffixes=("_t", "_p"))
    scale = truth.groupby(CELL)["response"].agg(["min", "max"]).reset_index()
    m = m.merge(scale, on=CELL)
    err = (m["response_t"] - m["response_p"]).abs() / (m["max"] - m["min"]).clip(lower=1e-9)
    m["acc"] = 1 - err
    per_cell = m.groupby(CELL + [])["acc"].mean().reset_index()
    return _per_study(per_cell, "acc")


def evaluate(truth: pd.DataFrame, pred: pd.DataFrame, label: str = "") -> dict:
    d = distribution_alignment(truth, pred)
    out = {"label": label,
           "accuracy": individual_accuracy(truth, pred),
           "wasserstein": d["wasserstein"],
           "empirical_best": d["empirical_best"],
           "uniform_guess": d["uniform_guess"]}
    print(f"{label:>16}  acc={out['accuracy']:.3f}  W1={out['wasserstein']:.4f}  "
          f"(floor {out['empirical_best']:.4f} / uniform {out['uniform_guess']:.4f})")
    return out


# ------------------------------------------------------------------ self-test

def _synthetic(n_studies=6, n_per_cell=300, seed=1):
    """Ordinal 1-7 responses with a real condition effect + individual spread."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_studies):
        for c in range(2):
            mu = 4 + (0.8 if c else 0.0) + rng.normal(0, 0.3)
            for i in range(n_per_cell):
                r = int(np.clip(round(rng.normal(mu, 1.4)), 1, 7))
                rows.append({"study_id": s, "condition_id": c, "outcome_id": 0,
                             "participant_id": f"s{s}c{c}p{i}", "response": r})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    truth = _synthetic()
    rng = np.random.default_rng(2)

    mean_pred = truth.copy()
    mean_pred["response"] = mean_pred.groupby(CELL)["response"].transform(
        lambda v: round(v.mean()))

    sampled_pred = truth.copy()
    sampled_pred["response"] = truth.groupby(CELL)["response"].transform(
        lambda v: rng.permutation(v.to_numpy()))

    print("== self-test (synthetic ordinal data)")
    m = evaluate(truth, mean_pred, "mean-predictor")
    s = evaluate(truth, sampled_pred, "dist-matched")
    ok = True
    ok &= s["empirical_best"] < 0.5 * s["uniform_guess"]
    ok &= m["accuracy"] > s["accuracy"]           # mean predictor wins accuracy...
    ok &= m["wasserstein"] > 3 * s["wasserstein"]  # ...and loses distribution badly
    ok &= s["wasserstein"] < 2.5 * s["empirical_best"]
    print("SELF-TEST PASS (accuracy-vs-distribution tension reproduced)"
          if ok else "SELF-TEST FAIL")
    raise SystemExit(0 if ok else 1)
