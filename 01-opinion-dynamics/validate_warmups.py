"""Warm-up validation: DeGroot and Friedkin-Johnsen against analytic answers.

These two models have closed-form predictions, so this is a genuine test
suite: if a check fails, the implementation is wrong.

Run: uv run validate_warmups.py
"""

import numpy as np

from models import degroot, fj_equilibrium, friedkin_johnsen

rng = np.random.default_rng(42)
N = 25

# Random strongly-connected influence matrix with self-loops (aperiodic).
W = rng.uniform(0.1, 1.0, size=(N, N))
W /= W.sum(axis=1, keepdims=True)
x0 = rng.uniform(0.0, 1.0, size=N)

checks = []


def check(name, ok, detail):
    checks.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


print("DeGroot (1974)")
traj = degroot(W, x0, n_steps=200)
final = traj[-1]
spread = final.max() - final.min()
check("consensus reached", spread < 1e-10, f"final opinion spread = {spread:.2e}")

# Consensus value should equal pi @ x0, pi = stationary distribution of W
# (left eigenvector for eigenvalue 1) — i.e. centrality-weighted mean.
eigvals, eigvecs = np.linalg.eig(W.T)
pi = np.real(eigvecs[:, np.argmax(np.real(eigvals))])
pi /= pi.sum()
predicted = pi @ x0
check(
    "consensus = centrality-weighted mean",
    abs(final[0] - predicted) < 1e-10,
    f"simulated {final[0]:.6f} vs eigenvector prediction {predicted:.6f}",
)
check(
    "consensus != plain mean (centrality matters)",
    abs(predicted - x0.mean()) > 1e-4,
    f"plain mean {x0.mean():.6f} differs from consensus {predicted:.6f}",
)

print("\nFriedkin-Johnsen (1990)")
lam = rng.uniform(0.3, 0.95, size=N)
traj = friedkin_johnsen(W, x0, lam, n_steps=500)
final = traj[-1]
spread = final.max() - final.min()
check("persistent disagreement (any lam < 1)", spread > 0.01, f"spread = {spread:.4f}")
predicted = fj_equilibrium(W, x0, lam)
err = np.max(np.abs(final - predicted))
check(
    "simulation matches closed-form equilibrium",
    err < 1e-10,
    f"max |sim - (I - LW)^-1 (I - L) x0| = {err:.2e}",
)

lam_one = np.ones(N)
traj = friedkin_johnsen(W, x0, lam_one, n_steps=200)
degroot_final = degroot(W, x0, n_steps=200)[-1]
err = np.max(np.abs(traj[-1] - degroot_final))
check("lam = 1 recovers DeGroot", err < 1e-12, f"max diff = {err:.2e}")

print(f"\n{sum(checks)}/{len(checks)} checks passed")
raise SystemExit(0 if all(checks) else 1)
