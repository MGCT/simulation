"""Known-answer checks for the small-model training code. Fixed seeds, a few seconds.

    uv run --locked --project 06-behavior-finetune python 06-behavior-finetune/validate_training.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

import behavior_sim as B
import eval_harness as H
import small_models as M

checks = []
t0 = time.time()


def check(name, ok, detail):
    checks.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


rng = np.random.default_rng(0)

print("Scoring")
world, df = B.simulate(seed=3, n_per_cell=120)
y = df["response"].to_numpy()
pred = rng.integers(1, 8, len(df))
cells = (df["study_id"] * B.N_CONDITIONS + df["condition_id"]).to_numpy()
fast = M.score(cells, df["study_id"].to_numpy(), y, pred)
truth = df[H.CELL + ["participant_id", "response"]]
p_df = truth.assign(response=pred)
ref_w = H.distribution_alignment(truth, p_df)["wasserstein"]
ref_a = H.individual_accuracy(truth, p_df)
check("vectorised accuracy equals eval_harness", abs(fast["accuracy"] - ref_a) < 1e-12,
      f"{fast['accuracy']:.6f} vs {ref_a:.6f}")
check("vectorised W1 equals eval_harness (scipy)", abs(fast["wasserstein"] - ref_w) < 1e-12,
      f"{fast['wasserstein']:.6f} vs {ref_w:.6f}")
p = df[[f"p{k}" for k in range(1, 8)]].to_numpy()
exp_acc = M.expected_score(cells, df["study_id"].to_numpy(), y, p)["accuracy"]
draws = [M.score(cells, df["study_id"].to_numpy(), y, M.sample_category(p, rng))["accuracy"]
         for _ in range(200)]
check("exact expected accuracy equals the average over 200 sampled read-outs",
      abs(exp_acc - np.mean(draws)) < 4 * np.std(draws) / np.sqrt(200),
      f"{exp_acc:.4f} vs {np.mean(draws):.4f} (se {np.std(draws) / np.sqrt(200):.4f})")
ks = np.arange(1, 8)
cost = (p[:, None, :] * np.abs(ks[None, :, None] - ks[None, None, :])).sum(2)  # (n, guess)
check("median read-out minimises expected absolute error (brute force over 1..7)",
      np.all(cost[np.arange(len(p)), M.median_category(p) - 1] <= cost.min(1) + 1e-12),
      f"{len(p)} participants")

print("\nGradients")
X = rng.normal(size=(200, 5))
yy = rng.integers(0, 7, 200)
cc = rng.integers(0, 4, 200)
worst = 0.0
for hw in (0.0, 0.5, 1.0):
    sm = M.Softmax(l2=0.01, hist_weight=hw)
    th = rng.normal(0, 0.3, 5 * 7 + 7)
    _, g = sm._loss_grad(th, X, yy, cc)
    num = np.array([(sm._loss_grad(th + e, X, yy, cc)[0] - sm._loss_grad(th - e, X, yy, cc)[0])
                    / 2e-6 for e in np.eye(len(th)) * 1e-6])
    worst = max(worst, np.abs(num - g).max())
check("softmax gradients (cross-entropy, mixed, histogram) match finite differences",
      worst < 1e-6, f"max error {worst:.1e}")
mlp = M.MLP(hidden=4, epochs=1, seed=1).fit(X, yy)
params = mlp.params


def mlp_loss(flat):
    shapes = [q.shape for q in params]
    parts, i = [], 0
    for s in shapes:
        n = int(np.prod(s))
        parts.append(flat[i:i + n].reshape(s))
        i += n
    return M.cross_entropy(M.softmax(mlp._forward(X, parts)[1]), yy)


flat = np.concatenate([q.ravel() for q in params])
h, z = mlp._forward(X, params)
g_z = (M.softmax(z) - np.eye(7)[yy]) / len(yy)
g_h = (g_z @ params[2].T) * (1 - h ** 2)
analytic = np.concatenate([(X.T @ g_h).ravel(), g_h.sum(0), (h.T @ g_z).ravel(), g_z.sum(0)])
num = np.array([(mlp_loss(flat + e) - mlp_loss(flat - e)) / 2e-6
                for e in np.eye(len(flat)) * 1e-6])
check("MLP back-propagation matches finite differences", np.abs(num - analytic).max() < 1e-7,
      f"max error {np.abs(num - analytic).max():.1e}")

print("\nTraining recovers known answers")
W_true = rng.normal(0, 0.8, (5, 7))
Xb = rng.normal(size=(8000, 5))
p_true = M.softmax(Xb @ W_true)
yb = (rng.random(8000)[:, None] > np.cumsum(p_true, 1)[:, :-1]).sum(1)
sm = M.Softmax(l2=1e-4).fit(Xb, yb)
gap = np.abs(sm.proba(Xb) - p_true).mean()
check("cross-entropy softmax recovers a well-specified model's probabilities", gap < 0.01,
      f"mean |p_hat - p| = {gap:.4f}")
yt = (rng.random(8000)[:, None] > np.cumsum(M.softmax(Xb @ W_true / 2.0), 1)[:, :-1]).sum(1)
T = M.fit_temperature(Xb @ W_true, yt)
check("temperature scaling recovers a known temperature of 2", abs(T - 2.0) < 0.1, f"T = {T:.3f}")
cb = rng.integers(0, 6, 8000)
Xc = np.column_stack([Xb, np.eye(6)[cb]])     # the model can tell the cells apart
hist_fit = M.Softmax(l2=1e-6, hist_weight=1.0).fit(Xc, yb, cb)
q = np.array([hist_fit.proba(Xc[cb == c]).mean(0) for c in range(6)])
h_emp = np.array([np.bincount(yb[cb == c], minlength=7) / (cb == c).sum() for c in range(6)])
check("cell-histogram objective reproduces each cell's histogram", np.abs(q - h_emp).max() < 0.01,
      f"max gap {np.abs(q - h_emp).max():.4f}")

print("\nThe trade-off the project is about")
pc = M.score(cells, df["study_id"].to_numpy(), y, M.median_category(p))
ps = M.score(cells, df["study_id"].to_numpy(), y, M.sample_category(p, rng))
check("true probabilities: best guess is more accurate than a sample",
      pc["accuracy"] > ps["accuracy"], f"{pc['accuracy']:.3f} vs {ps['accuracy']:.3f}")
check("true probabilities: a sample matches the distribution far better",
      ps["wasserstein"] < 0.5 * pc["wasserstein"],
      f"W1 {ps['wasserstein']:.3f} vs {pc['wasserstein']:.3f}")

print(f"\n{sum(checks)}/{len(checks)} checks passed in {time.time() - t0:.1f} s")
raise SystemExit(0 if all(checks) else 1)
