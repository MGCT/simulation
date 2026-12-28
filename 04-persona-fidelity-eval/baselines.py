"""Non-LLM baselines for synthetic survey respondents, on simulated populations.

Without survey microdata or language-model runs, the harness in `metrics.py`
has nothing realistic to score. This module supplies both halves offline:

1. ``simulate_population``: a "real" population with known structure: three
   demographics (age group, education group, gender), two correlated latent
   attitudes that depend on them, twelve 1-5 items loading on the attitudes
   (two reverse-keyed), item non-response that is more common with lower
   education, and a split ballot (items q9 to q11 asked of half the sample).

2. A ladder of synthetic-respondent generators, from crude to good, plus a
   deliberately bad one. Each is fitted on one half of the population and
   generates answers for the demographics of the other half:

   - ``independent_marginals``: every item drawn from its overall answer
     distribution, independently.
   - ``cell_marginals``: every item drawn from its answer distribution
     within the respondent's demographic cell (age x education x gender),
     independently across items.
   - ``gaussian_copula``: a small conditional model. Normal scores of each
     item are regressed on the demographics; the residuals' correlation
     matrix is estimated pairwise; new respondents get correlated normal
     draws around their demographic prediction, mapped back to 1-5 so each
     item's answer distribution matches the training data.
   - ``stereotype``: mimics the failure reported for LLM respondents. Each
     answer is the cell average pushed away from the overall average by a
     factor of two, plus a little noise: too little variance and
     exaggerated subgroup differences.

Plugging in real data (interface only; no microdata is downloaded or
committed): a loader must return a DataFrame with one row per respondent,
integer item columns (NaN for not asked or not answered) and the three
demographic columns ``age_group`` (0-2), ``educ_group`` (0-2) and
``female`` (0/1), plus the list of item names. ``run_ladder`` then accepts
that frame in place of ``simulate_population``'s output. A language-model
respondent is simply one more generator with the same signature:
``generate(train, target, items, rng) -> DataFrame`` indexed like target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

SCALE = 5
ITEMS = [f"q{i}" for i in range(12)]
DEMOS = ["age_group", "educ_group", "female"]


# --------------------------------------------------------------- population

def simulate_population(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.choice(3, n, p=[0.3, 0.4, 0.3])
    educ = rng.choice(3, n, p=[0.35, 0.4, 0.25])
    female = rng.integers(0, 2, n)
    e = rng.multivariate_normal([0, 0], [[1.0, 0.3], [0.3, 1.0]], n)
    t1 = 0.5 * (age - 1) - 0.4 * (educ - 1) + 0.2 * female + e[:, 0]
    t2 = -0.3 * (age - 1) + 0.5 * (educ - 1) - 0.3 * female + e[:, 1]
    load = np.zeros((12, 2))
    load[:6, 0] = rng.uniform(0.6, 1.0, 6)
    load[6:, 1] = rng.uniform(0.6, 1.0, 6)
    load[2, 1], load[8, 0] = 0.3, 0.3            # two cross-loadings
    load[[4, 10]] *= -1                          # two reverse-keyed items
    latent = np.column_stack([t1, t2]) @ load.T + rng.normal(0, 0.7, (n, 12))
    shift = rng.uniform(-0.5, 0.5, 12)
    sd = latent.std(0)
    cuts = np.array([-1.5, -0.5, 0.5, 1.5])
    ans = np.empty((n, 12))
    for j in range(12):
        ans[:, j] = 1 + np.searchsorted(cuts * sd[j] + shift[j] * sd[j], latent[:, j])
    p_miss = 0.05 + 0.10 * (educ == 0)
    miss = rng.random((n, 12)) < p_miss[:, None]
    ballot_b = rng.random(n) < 0.5
    miss[ballot_b, 9:] = True
    ans[miss] = np.nan
    df = pd.DataFrame(ans, columns=ITEMS)
    df["age_group"], df["educ_group"], df["female"] = age, educ, female
    return df


def split_halves(df, seed=0):
    rng = np.random.default_rng(seed + 1)
    idx = rng.permutation(len(df))
    h = len(df) // 2
    return (df.iloc[idx[:h]].reset_index(drop=True),
            df.iloc[idx[h:]].reset_index(drop=True))


def cell_id(df):
    return (df["age_group"] * 6 + df["educ_group"] * 2 + df["female"]).to_numpy().astype(int)


def _draw(probs, rng):
    """One category 1..SCALE per row of probs (n, SCALE)."""
    return 1 + (rng.random(len(probs))[:, None] > np.cumsum(probs, 1)[:, :-1]).sum(1)


def _marginal(x):
    x = x[~np.isnan(x)].astype(int)
    return np.bincount(x - 1, minlength=SCALE) / max(len(x), 1)


# --------------------------------------------------------------- generators

def independent_marginals(train, target, items, rng):
    out = target[DEMOS].copy()
    for c in items:
        p = _marginal(train[c].to_numpy())
        out[c] = _draw(np.tile(p, (len(target), 1)), rng)
    return out


def cell_marginals(train, target, items, rng):
    out = target[DEMOS].copy()
    ct, cg = cell_id(train), cell_id(target)
    for c in items:
        x = train[c].to_numpy()
        overall = _marginal(x)
        table = np.array([_marginal(x[ct == k]) if np.sum(~np.isnan(x[ct == k])) else overall
                          for k in range(18)])
        out[c] = _draw(table[cg], rng)
    return out


def _design(df):
    a, e = df["age_group"].to_numpy(), df["educ_group"].to_numpy()
    return np.column_stack([np.ones(len(df)), a == 1, a == 2, e == 1, e == 2,
                            df["female"].to_numpy()]).astype(float)


def _normal_scores(x):
    """Map observed categories to normal scores at their mid-CDF positions."""
    p = _marginal(x)
    cdf = np.cumsum(p)
    mid = np.clip(cdf - p / 2, 1e-6, 1 - 1e-6)
    z = np.full(len(x), np.nan)
    ok = ~np.isnan(x)
    z[ok] = norm.ppf(mid[x[ok].astype(int) - 1])
    return z


def gaussian_copula(train, target, items, rng):
    X = _design(train)
    Z = np.column_stack([_normal_scores(train[c].to_numpy()) for c in items])
    B = np.zeros((X.shape[1], len(items)))
    resid = np.full_like(Z, np.nan)
    for j in range(len(items)):
        ok = ~np.isnan(Z[:, j])
        B[:, j] = np.linalg.lstsq(X[ok], Z[ok, j], rcond=None)[0]
        resid[ok, j] = Z[ok, j] - X[ok] @ B[:, j]
    cov = pd.DataFrame(resid).cov(min_periods=30).to_numpy()
    w, v = np.linalg.eigh(cov)
    cov = (v * np.maximum(w, 1e-6)) @ v.T          # nearest positive-definite fix
    Xt = _design(target)
    # Cholesky rather than rng.multivariate_normal: the latter factorises with an
    # SVD whose signs depend on the LAPACK build, so draws would differ by platform.
    chol = np.linalg.cholesky(cov)
    Zt = Xt @ B + rng.standard_normal((len(target), len(items))) @ chol.T
    out = target[DEMOS].copy()
    for j, c in enumerate(items):
        # Quantile-map so each item's answer distribution matches training.
        cum = np.cumsum(_marginal(train[c].to_numpy()))[:-1]
        cuts = np.quantile(Zt[:, j], cum)
        out[c] = 1 + np.searchsorted(cuts, Zt[:, j])
    return out


def stereotype(train, target, items, rng, exaggeration=2.0, noise=0.25):
    out = target[DEMOS].copy()
    ct, cg = cell_id(train), cell_id(target)
    for c in items:
        x = train[c].to_numpy()
        m, sd = np.nanmean(x), np.nanstd(x)
        cell_mean = np.array([np.nanmean(x[ct == k]) if np.sum(~np.isnan(x[ct == k])) else m
                              for k in range(18)])
        val = m + exaggeration * (cell_mean[cg] - m) + rng.normal(0, noise * sd, len(target))
        out[c] = np.clip(np.rint(val), 1, SCALE)
    return out


GENERATORS = {
    "independent_marginals": independent_marginals,
    "cell_marginals": cell_marginals,
    "gaussian_copula": gaussian_copula,
    "stereotype": stereotype,
}
LABELS = {
    "real_other_half": "real respondents (other half of the population)",
    "independent_marginals": "independent item marginals",
    "cell_marginals": "item marginals within demographic cells",
    "gaussian_copula": "Gaussian copula with demographic regression",
    "stereotype": "over-confident stereotype (LLM-like failure)",
}


def apply_mask(synthetic, target, items):
    """Score only what the matched real respondent answered: copy the real
    table's missing pattern onto the synthetic table."""
    out = synthetic.copy()
    for c in items:
        out.loc[target[c].isna().to_numpy(), c] = np.nan
    return out
