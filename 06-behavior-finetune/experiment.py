"""Train every small model on one simulated dataset and score it on held-out data.

Two held-out designs, following the paper's two generalisation settings:

- ``participants``: new participants in the same study conditions (a random
  20% of every cell is the test set);
- ``conditions``: one whole condition per study is never seen in training;
  the model must predict it from the condition's attributes.

Each model's predictive distribution is read out in two ways: as one best
guess per participant (the median category) or as one sample per
participant; for three models the sampling temperature is also swept to
trace their whole accuracy-versus-distribution curve.
"""

from __future__ import annotations

import numpy as np

import behavior_sim as B
import small_models as M

TEMPS = [0.25, 0.5, 0.75, 1.0, 1.5]
SWEPT = ("oracle", "softmax_ce", "mlp_early_stop")
LABELS = {
    "oracle": "true probabilities (the best possible model)",
    "cell_marginal": "cell histogram from training data (no individual information)",
    "ridge": "linear regression, squared error",
    "softmax_ce": "multinomial logistic, cross-entropy",
    "softmax_hist": "multinomial logistic, cell-histogram objective",
    "softmax_mix": "multinomial logistic, half cross-entropy, half histogram",
    "mlp_early_stop": "MLP, cross-entropy, early-stopped",
    "mlp_overfit": "MLP, cross-entropy, no early stopping or weight decay",
    "mlp_overfit_temp": "the same MLP after temperature scaling",
}


def split_masks(df, design):
    if design == "participants":
        return (df["split"] == "train").to_numpy(), (df["split"] == "val").to_numpy(), \
            (df["split"] == "test").to_numpy()
    held = (df["condition_id"] == B.N_CONDITIONS - 1).to_numpy()
    return (~held & (df["split"] == "train")).to_numpy(), \
        (~held & (df["split"] == "val")).to_numpy(), held


def fit_models(seed, design):
    """Returns (test frame, dict name -> predictive probabilities or point
    predictions, extra info). Probabilities are (n_test, 7)."""
    world, df = B.simulate(seed)
    tr, va, te = split_masks(df, design)
    X = B.features(df, world)
    Xs = (X - X[tr].mean(0)) / np.where(X[tr].std(0) > 0, X[tr].std(0), 1.0)
    R = B.raw_inputs(df, world)
    y = df["response"].to_numpy() - 1
    cells = (df["study_id"] * B.N_CONDITIONS + df["condition_id"]).to_numpy()
    probs, points, info = {}, {}, {}

    probs["oracle"] = df.loc[te, [f"p{k}" for k in range(1, 8)]].to_numpy()

    # Cell histogram from training rows; an unseen condition falls back to
    # its study's histogram over the training conditions.
    hist = np.zeros((B.N_STUDIES * B.N_CONDITIONS, M.K))
    np.add.at(hist, (cells[tr], y[tr]), 1.0)
    study_hist = hist.reshape(B.N_STUDIES, B.N_CONDITIONS, M.K).sum(1)
    for c in range(len(hist)):
        if hist[c].sum() == 0:
            hist[c] = study_hist[c // B.N_CONDITIONS]
    probs["cell_marginal"] = (hist / hist.sum(1, keepdims=True))[cells[te]]

    points["ridge"] = M.Ridge(l2=1.0).fit(Xs[tr], y[tr]).point(Xs[te])

    sm = M.Softmax(l2=1e-3).fit(Xs[tr], y[tr])
    probs["softmax_ce"] = sm.proba(Xs[te])
    # The histogram objective is defined over training cells; relabel them 0..n-1.
    _, cell_tr = np.unique(cells[tr], return_inverse=True)
    probs["softmax_hist"] = M.Softmax(l2=1e-3, hist_weight=1.0).fit(
        Xs[tr], y[tr], cell_tr).proba(Xs[te])
    probs["softmax_mix"] = M.Softmax(l2=1e-3, hist_weight=0.5).fit(
        Xs[tr], y[tr], cell_tr).proba(Xs[te])

    es = M.MLP(hidden=32, epochs=1500, lr=0.01, early_stop=True, seed=seed).fit(
        R[tr], y[tr], R[va], y[va])
    probs["mlp_early_stop"] = es.proba(R[te])
    of = M.MLP(hidden=64, epochs=3000, lr=0.01, early_stop=False, seed=seed).fit(
        R[tr], y[tr], R[va], y[va])
    probs["mlp_overfit"] = of.proba(R[te])
    T = M.fit_temperature(of.logits(R[va]), y[va])
    probs["mlp_overfit_temp"] = of.proba(R[te], T)
    info["temperature"] = T
    info["val_ce"] = {"softmax_ce": M.cross_entropy(sm.proba(Xs[va]), y[va]),
                      "mlp_early_stop": M.cross_entropy(es.proba(R[va]), y[va]),
                      "mlp_overfit": M.cross_entropy(of.proba(R[va]), y[va]),
                      "mlp_overfit_temp": M.cross_entropy(of.proba(R[va], T), y[va])}
    info["mlp_early_stop_epoch"] = int(min(es.history, key=lambda h: h[1])[0])
    test = df.loc[te].reset_index(drop=True)
    test["cell"] = cells[te]
    return test, probs, points, info


def tempered(p, T):
    q = np.maximum(p, 1e-300) ** (1.0 / T)
    return q / q.sum(axis=1, keepdims=True)


def evaluate(seed, design):
    """Score every model and read-out on the test set of one dataset.

    Two kinds of number:
    - realised: one best guess or one sample per participant, scored exactly
      as eval_harness.py does (this is the protocol a real run would follow);
    - expected: the same metrics in expectation over sampling, computed
      exactly from the probabilities (no sampling noise; used for the
      temperature curves and for comparing models)."""
    test, probs, points, info = fit_models(seed, design)
    _, cell = np.unique(test["cell"].to_numpy(), return_inverse=True)
    study = test["study_id"].to_numpy()
    y = test["response"].to_numpy()
    rng = np.random.default_rng(seed + 77)
    out = {"info": info, "realised": {}, "expected": {}, "test_ce": {}}
    for name, p in probs.items():
        out["test_ce"][name] = M.cross_entropy(p, y - 1)
        out["realised"][f"{name}|best guess"] = M.score(cell, study, y, M.median_category(p))
        out["realised"][f"{name}|sample"] = M.score(cell, study, y, M.sample_category(p, rng))
        out["expected"][f"{name}|T=1.0"] = M.expected_score(cell, study, y, p)
        if name in SWEPT:
            for T in TEMPS:
                if T != 1.0:
                    out["expected"][f"{name}|T={T}"] = M.expected_score(cell, study, y,
                                                                         tempered(p, T))
    for name, pt in points.items():
        out["realised"][f"{name}|best guess"] = M.score(cell, study, y, pt)
    # Sampling floor: a second, independent draw of the true responses.
    resample = M.sample_category(probs["oracle"], np.random.default_rng(seed + 99))
    out["floor_resample"] = M.score(cell, study, y, resample)["wasserstein"]
    return out
