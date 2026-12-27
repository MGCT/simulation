"""Known-answer checks for the toy DPO project (offline, about 5 seconds).

    uv run --locked --project 02-dpo-finetune python 02-dpo-finetune/validate_dpo.py
"""

from __future__ import annotations

import numpy as np

import toy_dpo as T

checks = []


def check(name, ok, detail):
    checks.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def fd_error(f, z, rng, n=20, h=1e-5):
    """Max abs difference between analytic and central finite-difference
    gradient at n random coordinates."""
    _, g = f(z)
    worst = 0.0
    for _ in range(n):
        i, j = rng.integers(z.shape[0]), rng.integers(z.shape[1])
        e = np.zeros_like(z); e[i, j] = h
        num = (f(z + e)[0] - f(z - e)[0]) / (2 * h)
        worst = max(worst, abs(num - g[i, j]))
    return worst


world = T.make_world(seed=0)
rng = np.random.default_rng(5)
pairs = T.sample_pairs(world, 4, rng)
held = T.sample_pairs(world, 4, rng)
z = world.ref + rng.normal(0, 0.3, world.ref.shape)

print("Gradients")
err = fd_error(lambda q: T.dpo_loss_and_grad(q, world.ref, *pairs, 0.5), z, rng)
check("pairwise DPO gradient matches finite differences", err < 1e-6, f"max error {err:.1e}")
err = fd_error(lambda q: T.population_loss_and_grad(q, world, 0.5), z, rng)
check("population DPO gradient matches finite differences", err < 1e-6, f"max error {err:.1e}")
loss0, _ = T.dpo_loss_and_grad(world.ref, world.ref, *pairs, 0.5)
check("loss at the reference policy is log 2", abs(loss0 - np.log(2)) < 1e-12, f"{loss0:.6f}")

print("\nPopulation DPO reaches the closed-form optimum")
beta = 1.0
learned = T.train(world.ref, lambda q: T.population_loss_and_grad(q, world, beta), 3000, lr=0.05)
a = learned - world.ref
b = T.optimum_logits(world, beta) - world.ref
a -= a.mean(axis=1, keepdims=True); b -= b.mean(axis=1, keepdims=True)
corr = np.corrcoef(a.ravel(), b.ravel())[0, 1]
check("trained log-ratio matches r / beta", corr > 0.995, f"correlation {corr:.4f}")

print("\nBeta as a tether (population optimum)")
kls = [T.evaluate(world, T.optimum_logits(world, bt), bt, held)["kl"] for bt in (0.3, 1, 3, 10)]
check("KL from reference falls as beta rises", all(np.diff(kls) < 0),
      " > ".join(f"{k:.3f}" for k in kls))
check("large beta stays near the reference", kls[-1] < 0.02, f"KL {kls[-1]:.4f} at beta 10")
biased = T.evaluate(world, T.optimum_logits(world, 0.5, lam=1.0), 0.5, held)
fair = T.evaluate(world, T.optimum_logits(world, 0.5, lam=0.0), 0.5, held, lam=0.0)
check("length-biased judge makes responses longer", biased["length_gain"] > 0.3,
      f"{biased['length_gain']:+.3f} sd")
check("length-blind judge does not", abs(fair["length_gain"]) < 0.05,
      f"{fair['length_gain']:+.3f} sd")
check("biased judge overstates the gain", biased["judge_win_rate"] > biased["true_win_rate"] + 0.03,
      f"judge {biased['judge_win_rate']:.3f} vs quality-only {biased['true_win_rate']:.3f}")

print("\nFinite data")
logits, hist = T.train_dpo(world, pairs, 1.0, steps=1000)
e = T.evaluate(world, logits, 1.0, held)
target = T.evaluate(world, T.optimum_logits(world, 1.0), 1.0, held)
check("training loss falls", hist[-1] < 0.5 * hist[0], f"{hist[0]:.3f} -> {hist[-1]:.3f}")
check("implicit reward beats chance on held-out pairs", e["heldout_accuracy"] > 0.55,
      f"{e['heldout_accuracy']:.3f}")
check("finite-data policy overshoots the beta = 1 optimum", e["kl"] > target["kl"],
      f"KL {e['kl']:.3f} vs optimum {target['kl']:.3f}")

print(f"\n{sum(checks)}/{len(checks)} checks passed")
raise SystemExit(0 if all(checks) else 1)
