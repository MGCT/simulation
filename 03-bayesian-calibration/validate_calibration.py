"""Known-answer checks for the offline partial-pooling project.

Runs one simulated panel (seed 0) and checks that the scoring code is right
(an oracle that knows the true parameters is calibrated; a perfect forecast
scores zero), that the fit recovers the generating parameters, and that the
estimators behave as theory predicts.

    uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/validate_calibration.py
"""

from __future__ import annotations

import numpy as np

import pooling as P

checks = []


def check(name, ok, detail):
    checks.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


panel, fits, train, calib, ev, n_train = P.run(seed=0)
y = panel.y[ev]
r, c = panel.resp[ev], panel.ctx[ev]

print("Scoring code")
onehot = np.eye(P.K)[y]
check("perfect forecast has RPS 0", P.rps(onehot, y) < 1e-9, f"{P.rps(onehot, y):.2e}")
oracle = P.category_probs(panel.alpha[r] + panel.beta[c], panel.cut)
uniform = np.full_like(oracle, 1 / P.K)
check("oracle beats uniform on RPS", P.rps(oracle, y) < P.rps(uniform, y),
      f"{P.rps(oracle, y):.4f} < {P.rps(uniform, y):.4f}")
# All ratings, not just held-out, for a tighter oracle calibration check.
all_oracle = P.category_probs(panel.alpha[panel.resp] + panel.beta[panel.ctx], panel.cut)
for lv in (0.5, 0.8, 0.9):
    cov, _ = P.expected_coverage(all_oracle, panel.y, lv)
    check(f"oracle sets are calibrated at {lv:.0%}", abs(cov - lv) < 0.03,
          f"coverage {cov:.3f} on {len(panel.y)} ratings")

print("\nParameter recovery (partial pooling, empirical Bayes)")
f = fits["partial"]
check("sigma within 15% of truth", abs(f.sigma - panel.sigma) / panel.sigma < 0.15,
      f"{f.sigma:.3f} vs true {panel.sigma}")
corr = np.corrcoef(f.beta, panel.beta)[0, 1]
check("context effects correlate with truth", corr > 0.9, f"r = {corr:.3f}")
gap = np.max(np.abs(f.cut - panel.cut))
check("cutpoints within 0.3 of truth", gap < 0.3, f"max gap {gap:.3f}")
post_sd = np.sqrt(f.post @ P.GRID**2 - (f.post @ P.GRID) ** 2)
few, many = n_train == 1, n_train >= 8
check("posterior is wider for sparse respondents",
      post_sd[few].mean() > post_sd[many].mean(),
      f"mean sd {post_sd[few].mean():.2f} (1 rating) vs {post_sd[many].mean():.2f} (8+)")

print("\nEstimator behaviour on held-out ratings")
scores = {k: P.rps(fit.predict(r, c), y) for k, fit in fits.items()}
check("partial pooling has the lowest RPS",
      scores["partial"] < min(scores["none"], scores["complete"]),
      ", ".join(f"{k} {v:.4f}" for k, v in scores.items()))
for lv in (0.8, 0.9):
    cov, _ = P.expected_coverage(fits["partial"].predict(r, c), y, lv)
    check(f"partial pooling coverage within 5 points at {lv:.0%}", abs(cov - lv) <= 0.05,
          f"{cov:.3f}")
cov_none, _ = P.expected_coverage(fits["none"].predict(r, c), y, 0.9)
check("no pooling is overconfident (under-covers at 90%)", cov_none < 0.87, f"{cov_none:.3f}")
cal_pr = fits["none"].predict(panel.resp[calib], panel.ctx[calib])
conf_cov, conf_size = P.conformal_sets(cal_pr, panel.y[calib], fits["none"].predict(r, c), y, 0.9)
check("split conformal repairs no-pooling coverage at 90%", conf_cov >= 0.85,
      f"{conf_cov:.3f} with mean set size {conf_size:.2f}")

print(f"\n{sum(checks)}/{len(checks)} checks passed")
raise SystemExit(0 if all(checks) else 1)
