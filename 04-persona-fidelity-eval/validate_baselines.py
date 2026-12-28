"""Known-answer checks for the synthetic-respondent baselines. Fixed seeds, about a second.

    uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/validate_baselines.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

import baselines as BL
import metrics as MT

checks = []
t0 = time.time()


def check(name, ok, detail):
    checks.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


pop = BL.simulate_population(n=4000, seed=0)
train, test = BL.split_halves(pop, 0)
items = BL.ITEMS
rng = np.random.default_rng(0)

print("Simulated population")
low = pop["educ_group"] == 0
m_low = pop.loc[low, items[:9]].isna().mean().mean()
m_rest = pop.loc[~low, items[:9]].isna().mean().mean()
check("non-response is higher with lower education (designed 15% vs 5%)",
      abs(m_low - 0.15) < 0.02 and abs(m_rest - 0.05) < 0.02, f"{m_low:.3f} vs {m_rest:.3f}")
check("split-ballot items are asked of about half", abs(pop[items[9:]].notna().mean().mean() - 0.475) < 0.03,
      f"answered by {pop[items[9:]].notna().mean().mean():.3f}")
coef = MT.coefficient_recovery(pop, pop, items, BL.DEMOS)
e_t2 = coef[(coef["demographic"] == "educ_group") & coef["item"].isin(["q6", "q7", "q9"])]
check("education raises the second attitude's items, as designed", (e_t2["beta_real"] > 0.1).all(),
      f"coefficients {np.round(e_t2['beta_real'].to_numpy(), 2).tolist()}")

print("\nGenerators against closed forms")
big = pd.concat([test] * 40, ignore_index=True)      # 80,000 synthetic respondents
ind = BL.independent_marginals(train, big, items, rng)
r_ind = ind[items].corr().to_numpy()[np.triu_indices(12, 1)]
check("independent marginals: every correlation is zero (|r| < 0.015)", np.abs(r_ind).max() < 0.015,
      f"max |r| = {np.abs(r_ind).max():.3f} over 66 pairs")
cell = BL.cell_marginals(train, big, items, rng)
# Closed form: with items independent within a cell, the covariance of two
# items is the covariance of their cell means across the target's cells.
ct, cg = BL.cell_id(train), BL.cell_id(big)
mu = np.array([[np.nanmean(train[c].to_numpy()[ct == k]) for c in items] for k in range(18)])
w = np.bincount(cg, minlength=18) / len(cg)
centred = mu - w @ mu
between = (centred * w[:, None]).T @ centred
sd = cell[items].std(ddof=0).to_numpy()
expected = (between / np.outer(sd, sd))[np.triu_indices(12, 1)]
got = cell[items].corr().to_numpy()[np.triu_indices(12, 1)]
check("cell marginals: correlations equal the closed-form between-cell part",
      np.abs(got - expected).max() < 0.015,
      f"max gap {np.abs(got - expected).max():.3f}; correlations range "
      f"{expected.min():.2f} to {expected.max():.2f}")
cop = BL.gaussian_copula(train, big, items, rng)
gap = max(np.abs(BL._marginal(cop[c].to_numpy()) - BL._marginal(train[c].to_numpy())).max()
          for c in items)
check("copula: every item's answer distribution matches training (quantile mapping)", gap < 0.005,
      f"max gap {gap:.4f}")
slope = MT.correlation_structure(test, cop, items)["slope"]
check("copula: correlation structure largely preserved (slope > 0.8)", slope > 0.8, f"{slope:.2f}")
ster = BL.stereotype(train, test, items, rng)
sp = MT.spread_ratio(test, ster, items).mean()
co = MT.coefficient_recovery(test, ster, items, BL.DEMOS)
big_coef = co["beta_real"].abs() > 0.1
ratio = co.loc[big_coef, "ratio"].median()
check("stereotype: too little spread and exaggerated gradients, right signs",
      sp < 0.85 and ratio > 1.5 and co["sign_agree"].mean() == 1.0,
      f"spread ratio {sp:.2f}, coefficient ratio {ratio:.2f}, signs {co['sign_agree'].mean():.2f}")

print("\nMetric plumbing")
masked = BL.apply_mask(cop.iloc[:len(test)].reset_index(drop=True), test, items)
check("masking copies the real missing pattern exactly",
      (masked[items].isna().to_numpy() == test[items].isna().to_numpy()).all(), "")
half = test.copy()
for c in items:
    half[c] = test[c].mean() + 0.5 * (test[c] - test[c].mean())
check("spread ratio: 1 for identical tables, 0.5 for halved deviations (closed form)",
      np.allclose(MT.spread_ratio(test, test, items), 1.0)
      and np.allclose(MT.spread_ratio(test, half, items), 0.5), "")
floor = MT.bootstrap_floor(test, items).mean()
w_half = MT.wasserstein_per_item(test, train, items).mean()
s_half = MT.correlation_structure(test, train, items)["slope"]
check("two real halves: W1 within 2.5 x floor and structure slope near 1",
      w_half < 2.5 * floor and 0.85 < s_half < 1.15,
      f"W1 {w_half:.4f} (floor {floor:.4f}), slope {s_half:.2f}")

print(f"\n{sum(checks)}/{len(checks)} checks passed in {time.time() - t0:.1f} s")
raise SystemExit(0 if all(checks) else 1)
