"""The three distortion metrics (SPEC Part A), plus the Wasserstein machinery.

Everything operates on two "respondent tables" of identical shape:
    real:      DataFrame, rows = respondents, columns = items (ordinal ints) + demographics
    synthetic: same schema, same respondents (matched by index), answers from an LLM

All metrics must read ~zero distortion when fed two random halves of the REAL
data (validate_metrics.py enforces this) before they are trusted on synthetic
data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

# Real survey data has per-item missingness (GSS ballot design): every metric
# below drops NaNs item-wise / pair-wise rather than assuming complete tables.


# ---------------------------------------------------------------- A1: marginals

def positivity_shift(real: pd.DataFrame, synthetic: pd.DataFrame,
                     items: list[str]) -> pd.Series:
    """Mean signed shift per item (synthetic - real), in units of the response
    scale. Positive = synthetic answers higher/more agreeable. The headline
    positivity-bias number is the mean of this Series."""
    return pd.Series(
        {c: synthetic[c].mean() - real[c].mean() for c in items}, name="shift"
    )


def wasserstein_per_item(real: pd.DataFrame, synthetic: pd.DataFrame,
                         items: list[str]) -> pd.Series:
    """W1 distance per item between the two response distributions, after
    standardizing each item's scale to [0, 1] (the EMNLP SOCRATES recipe)."""
    out = {}
    for c in items:
        r, s = real[c].dropna().to_numpy(float), synthetic[c].dropna().to_numpy(float)
        lo, hi = min(r.min(), s.min()), max(r.max(), s.max())
        span = max(hi - lo, 1)
        out[c] = wasserstein_distance((r - lo) / span, (s - lo) / span)
    return pd.Series(out, name="wasserstein")


def bootstrap_floor(real: pd.DataFrame, items: list[str],
                    n_boot: int = 100, seed: int = 0) -> pd.Series:
    """The 'empirical best' noise floor: mean W1 between the real data and
    resamples of itself. A synthetic panel at or below this floor is
    indistinguishable from sampling noise — never claim a gap smaller than it."""
    rng = np.random.default_rng(seed)
    acc = {}
    for c in items:
        x = real[c].dropna().to_numpy(float)
        lo, hi = x.min(), x.max()
        span = max(hi - lo, 1)
        n = len(x)
        acc[c] = float(np.mean([
            wasserstein_distance((x - lo) / span, (x[rng.integers(0, n, n)] - lo) / span)
            for _ in range(n_boot)
        ]))
    return pd.Series(acc, name="floor")


def affirmation_shift(real: pd.DataFrame, synthetic: pd.DataFrame,
                      affirm_high: dict[str, int]) -> float:
    """Direction-keyed marginal shift: positive = synthetic answers lean more
    toward each item's 'affirmative' pole (trusting/approving/endorsing),
    normalized per item by scale span. Items without a defined affirmative
    pole are excluded (pass only keyed items in affirm_high)."""
    shifts = []
    for c, high in affirm_high.items():
        r, s = real[c].dropna(), synthetic[c].dropna()
        span = max(max(r.max(), s.max()) - min(r.min(), s.min()), 1)
        d = (s.mean() - r.mean()) / span
        shifts.append(d if high else -d)
    return float(np.mean(shifts)) if shifts else np.nan


def spread_ratio(real: pd.DataFrame, synthetic: pd.DataFrame, items: list[str]) -> pd.Series:
    """Standard deviation of each item's synthetic answers over that of the
    real answers (1.0 = same spread; below 1 = the variance collapse
    reported for LLM respondents, e.g. Bisbee et al. 2024)."""
    return pd.Series({c: synthetic[c].std() / real[c].std() for c in items}, name="spread_ratio")


# ------------------------------------------------- A2: correlational structure

def correlation_structure(real: pd.DataFrame, synthetic: pd.DataFrame,
                          items: list[str], min_periods: int | None = None) -> dict:
    """Compare item-by-item Spearman correlation matrices (pairwise-complete;
    pairs with < min_periods joint observations in EITHER table are dropped
    from the pair-level comparison and zero-imputed for the PC1/Frobenius
    matrix comparisons).

    Returns:
        pairs: DataFrame with one row per item pair — columns r_real, r_syn.
               The collapse figure is a scatter of r_syn vs r_real; structure
               preservation = points on the diagonal, collapse = a horizontal
               flattening toward 0.
        slope: OLS slope of r_syn on r_real (1.0 = preserved, 0 = collapsed).
        frobenius: ||C_real - C_syn||_F / ||C_real||_F (relative matrix error).
        pc1_congruence: Tucker congruence of the first principal component
               (does the dominant taste/attitude axis survive?).
    """
    if min_periods is None:
        # scale with the sparser table so pilot runs (few respondents, few
        # target items each) keep usable pairs instead of dropping them all
        n_eff = min(int(real[items].notna().sum().median()),
                    int(synthetic[items].notna().sum().median()))
        min_periods = int(np.clip(n_eff // 4, 20, 100))
    cr = real[items].corr(method="spearman", min_periods=min_periods).to_numpy()
    cs = synthetic[items].corr(method="spearman", min_periods=min_periods).to_numpy()
    iu = np.triu_indices(len(items), k=1)
    pairs = pd.DataFrame({
        "item_a": [items[i] for i in iu[0]],
        "item_b": [items[j] for j in iu[1]],
        "r_real": cr[iu], "r_syn": cs[iu],
    }).dropna()
    cr, cs = np.nan_to_num(cr), np.nan_to_num(cs)
    x, y = pairs["r_real"].to_numpy(), pairs["r_syn"].to_numpy()
    slope = (float(np.polyfit(x, y, 1)[0])
             if len(pairs) >= 10 and np.ptp(x) > 0 else np.nan)

    def _pc1(c):
        w, v = np.linalg.eigh(c)
        return v[:, -1]
    a, b = _pc1(cr), _pc1(cs)
    congruence = float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    return {
        "pairs": pairs,
        "slope": slope,
        "frobenius": float(np.linalg.norm(cr - cs) / np.linalg.norm(cr)),
        "pc1_congruence": congruence,
    }


# -------------------------------------------------- A3: demographic alignment

def coefficient_recovery(real: pd.DataFrame, synthetic: pd.DataFrame,
                         items: list[str], demographics: list[str]) -> pd.DataFrame:
    """OLS of each (z-scored) item on the demographic columns, fit separately
    on real and synthetic data. One row per (item, demographic) with both
    coefficients, their sign agreement, and the magnitude ratio.

    Demographic columns must already be numeric (dummy-code upstream) and
    complete; item NaNs are dropped row-wise per item.
    The paper-1 finding to look for: sign agreement well below 1.0 with no
    consistent magnitude ratio — i.e. distortion you cannot calibrate away.
    """
    def _fit(df: pd.DataFrame, c: str) -> np.ndarray:
        sub = df[[c] + demographics].dropna()
        X = np.column_stack([np.ones(len(sub))] +
                            [sub[d].to_numpy(float) for d in demographics])
        y = sub[c].to_numpy(float)
        sd = y.std()
        y = (y - y.mean()) / (sd if sd > 0 else 1.0)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return b

    rows = []
    for c in items:
        br, bs = _fit(real, c), _fit(synthetic, c)
        for k, d in enumerate(demographics, start=1):
            rows.append({
                "item": c, "demographic": d,
                "beta_real": br[k], "beta_syn": bs[k],
                "sign_agree": bool(np.sign(br[k]) == np.sign(bs[k])),
                "ratio": bs[k] / br[k] if abs(br[k]) > 1e-9 else np.nan,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- one-shot report

def distortion_report(real: pd.DataFrame, synthetic: pd.DataFrame,
                      items: list[str], demographics: list[str]) -> dict:
    """Run all three distortion metrics; returns a dict of the headline numbers
    (full detail objects included under 'detail')."""
    shift = positivity_shift(real, synthetic, items)
    wd = wasserstein_per_item(real, synthetic, items)
    floor = bootstrap_floor(real, items)
    struct = correlation_structure(real, synthetic, items)
    coefs = coefficient_recovery(real, synthetic, items, demographics)
    return {
        "mean_shift": float(shift.mean()),
        "mean_wasserstein": float(wd.mean()),
        "mean_floor": float(floor.mean()),
        "structure_slope": struct["slope"],
        "pc1_congruence": struct["pc1_congruence"],
        "sign_agreement": float(coefs["sign_agree"].mean()),
        "detail": {"shift": shift, "wasserstein": wd, "floor": floor,
                   "structure": struct, "coefficients": coefs},
    }
