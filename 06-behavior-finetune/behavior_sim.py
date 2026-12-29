"""Simulated behavioural-experiment data with a known answer.

A stand-in for SOCSCI210-style data (persona, condition, outcome ->
response) that can be generated offline and whose true response
distribution for every participant is known, so the best achievable
accuracy and distributional fit can be computed exactly.

Each study has four conditions described by two numeric attributes (think
"incentive size" and "framing strength"); participants have four
demographics. A participant's 1-7 response is an ordered-logit draw:

    eta = mu_s + gamma_s . attrs_c + delta_s . demo_i
          + lambda_s * ideology_i * attrs_c[0]          (a persona x condition interaction)
    P(response <= k) = logistic(cut_k + shift_s - eta),  k = 1..6

The logistic noise is large on purpose: as in real experiments, most of
the variation between participants in the same cell is not predictable
from what is recorded about them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

K = 7
N_STUDIES, N_CONDITIONS = 6, 4
DEMOS = ["age_z", "female", "educ_z", "ideology_z"]
CUTS = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])


@dataclass
class World:
    mu: np.ndarray        # (S,)
    gamma: np.ndarray     # (S, 2)
    delta: np.ndarray     # (S, 4)
    lam: np.ndarray       # (S,)
    shift: np.ndarray     # (S,)
    attrs: np.ndarray     # (S, C, 2)


def make_world(seed):
    rng = np.random.default_rng(seed)
    return World(mu=rng.normal(0, 0.5, N_STUDIES),
                 gamma=rng.normal(0, 0.8, (N_STUDIES, 2)),
                 delta=rng.normal(0, 0.5, (N_STUDIES, len(DEMOS))),
                 lam=rng.normal(0, 0.6, N_STUDIES),
                 shift=rng.normal(0, 0.3, N_STUDIES),
                 attrs=rng.uniform(-1, 1, (N_STUDIES, N_CONDITIONS, 2)))


def true_probs(world: World, df: pd.DataFrame) -> np.ndarray:
    """Exact response distribution (n, K) of every row of df."""
    s = df["study_id"].to_numpy()
    c = df["condition_id"].to_numpy()
    demo = df[DEMOS].to_numpy(float)
    a = world.attrs[s, c]
    eta = (world.mu[s] + (world.gamma[s] * a).sum(1) + (world.delta[s] * demo).sum(1)
           + world.lam[s] * demo[:, 3] * a[:, 0])
    cdf = expit(CUTS[None, :] + world.shift[s][:, None] - eta[:, None])
    lower = np.concatenate([np.zeros((len(df), 1)), cdf], axis=1)
    upper = np.concatenate([cdf, np.ones((len(df), 1))], axis=1)
    return upper - lower


def simulate(seed=0, n_per_cell=500):
    """Long table, one row per participant, with response 1..7 and the exact
    response distribution in columns p1..p7."""
    world = make_world(seed)
    rng = np.random.default_rng(seed + 10_000)
    rows = []
    for s in range(N_STUDIES):
        for c in range(N_CONDITIONS):
            n = n_per_cell
            rows.append(pd.DataFrame({
                "study_id": s, "condition_id": c, "outcome_id": 0,
                "participant_id": [f"s{s}c{c}p{i}" for i in range(n)],
                "age_z": rng.normal(size=n), "female": rng.integers(0, 2, n),
                "educ_z": rng.normal(size=n), "ideology_z": rng.normal(size=n)}))
    df = pd.concat(rows, ignore_index=True)
    p = true_probs(world, df)
    u = rng.random(len(df))
    df["response"] = 1 + (u[:, None] > np.cumsum(p, axis=1)[:, :-1]).sum(1)
    for k in range(K):
        df[f"p{k + 1}"] = p[:, k]
    df["split"] = rng.choice(["train", "val", "test"], size=len(df), p=[0.6, 0.2, 0.2])
    return world, df


def features(df: pd.DataFrame, world: World) -> np.ndarray:
    """What a model is allowed to see: study one-hot, the condition's two
    attributes, demographics, and their products with the study indicator
    (so each study can have its own slopes). The ideology x attribute
    interaction is NOT given; the MLP must find it, the linear models cannot."""
    s = df["study_id"].to_numpy()
    c = df["condition_id"].to_numpy()
    onehot = np.eye(N_STUDIES)[s]
    a = world.attrs[s, c]
    demo = df[DEMOS].to_numpy(float)
    base = np.concatenate([a, demo], axis=1)                       # (n, 6)
    inter = (onehot[:, :, None] * base[:, None, :]).reshape(len(df), -1)
    return np.concatenate([onehot, base, inter], axis=1)


def raw_inputs(df: pd.DataFrame, world: World) -> np.ndarray:
    """Compact input for the MLP: study one-hot, attributes, demographics."""
    s = df["study_id"].to_numpy()
    c = df["condition_id"].to_numpy()
    return np.concatenate([np.eye(N_STUDIES)[s], world.attrs[s, c],
                           df[DEMOS].to_numpy(float)], axis=1)
