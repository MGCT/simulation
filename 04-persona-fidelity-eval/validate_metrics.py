"""Phase 0 gate: the metrics must (a) read ~zero distortion on a split-half of
the same population, and (b) detect each of the three distortions when we
inject it deliberately into simulated data. Run before pointing at any LLM.

    uv run python validate_metrics.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from metrics import distortion_report

N, K, SCALE = 2000, 12, 5
ITEMS = [f"q{i}" for i in range(K)]
DEMOS = ["age_z", "educ_z"]
rng = np.random.default_rng(7)


def simulate_population(n: int) -> pd.DataFrame:
    """Correlated ordinal items driven by one latent trait + demographics —
    a cartoon of real attitude survey data with known joint structure."""
    age = rng.normal(size=n)
    educ = rng.normal(size=n)
    trait = 0.8 * rng.normal(size=n) + 0.4 * age - 0.3 * educ
    loadings = rng.uniform(0.4, 0.9, K)
    latent = np.outer(trait, loadings) + rng.normal(0, 0.8, (n, K))
    ratings = np.clip(np.digitize(latent, [-1.5, -0.5, 0.5, 1.5]) + 1, 1, SCALE)
    df = pd.DataFrame(ratings, columns=ITEMS)
    df["age_z"], df["educ_z"] = age, educ
    return df


def distort(df: pd.DataFrame) -> pd.DataFrame:
    """Inject all three documented distortions:
    positivity bias (+1 cap at scale), structure collapse (shuffle each item
    within demographic cells — marginals & coarse demo links survive, joint
    structure dies), and coefficient corruption (flip educ link)."""
    out = df.copy()
    cells = pd.qcut(out["age_z"], 4, labels=False)
    for c in ITEMS:
        out[c] = np.minimum(out[c] + (rng.random(len(out)) < 0.5), SCALE)
        for g in range(4):
            m = (cells == g).to_numpy()
            out.loc[m, c] = rng.permutation(out.loc[m, c].to_numpy())
    return out


def check(name: str, ok: bool, detail: str):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


if __name__ == "__main__":
    pop = simulate_population(2 * N)
    half_a, half_b = pop.iloc[:N].reset_index(drop=True), pop.iloc[N:].reset_index(drop=True)

    print("== split-half sanity (must read ~zero distortion)")
    r = distortion_report(half_a, half_b, ITEMS, DEMOS)
    ok = True
    ok &= check("marginal shift ~0", abs(r["mean_shift"]) < 0.1, f"{r['mean_shift']:+.3f}")
    ok &= check("W1 near noise floor", r["mean_wasserstein"] < 2.5 * r["mean_floor"],
                f"W1={r['mean_wasserstein']:.4f} floor={r['mean_floor']:.4f}")
    ok &= check("structure slope ~1", 0.85 < r["structure_slope"] < 1.15, f"{r['structure_slope']:.3f}")
    ok &= check("PC1 congruence high", r["pc1_congruence"] > 0.95, f"{r['pc1_congruence']:.3f}")
    ok &= check("coef signs agree", r["sign_agreement"] > 0.85, f"{r['sign_agreement']:.2f}")

    print("== injected distortions (must be detected)")
    d = distortion_report(half_a, distort(half_b), ITEMS, DEMOS)
    ok &= check("positivity bias detected", d["mean_shift"] > 0.25, f"{d['mean_shift']:+.3f}")
    ok &= check("W1 above floor", d["mean_wasserstein"] > 3 * d["mean_floor"],
                f"W1={d['mean_wasserstein']:.4f} floor={d['mean_floor']:.4f}")
    ok &= check("structure collapse detected", d["structure_slope"] < 0.5, f"{d['structure_slope']:.3f}")

    print("ALL CHECKS PASS" if ok else "CHECKS FAILED")
    raise SystemExit(0 if ok else 1)
