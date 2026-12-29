"""Regenerate the synthetic-respondent baseline ladder page numbers and chart.

Five simulated populations (seeds 0-4) of 4,000 respondents; each generator
is fitted on one half and scored against the other half with the metrics in
metrics.py. Offline, deterministic, a few seconds. No survey microdata and
no language-model output.

    uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/make_baselines_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import baselines as BL
import metrics as MT

OUT = Path(__file__).parent / "report"
SEEDS = [0, 1, 2, 3, 4]
ROWS = ["real_other_half", "independent_marginals", "cell_marginals", "gaussian_copula",
        "stereotype"]
# Illustrative "flag" bands for the chart: how far from a perfect score a
# metric must be before it is said to catch a failure. They are judgement
# calls, stated so the chart can be read; the table gives the raw numbers.
METRICS = {
    "w1_over_floor": ("W1 /\nfloor", lambda v: v > 2.0),
    "mean_abs_shift": ("mean\n|shift|", lambda v: v > 0.1),
    "spread_ratio": ("spread\nratio", lambda v: not 0.85 <= v <= 1.15),
    "structure_slope": ("structure\nslope", lambda v: not 0.8 <= v <= 1.2),
    "frobenius": ("correlation-\nmatrix error", lambda v: v > 0.3),
    "pc1_congruence": ("PC1\ncongruence", lambda v: v < 0.9),
    "sign_agreement": ("sign\nagreement", lambda v: v < 0.9),
    "coef_ratio": ("gradient\nsize ratio", lambda v: not 0.7 <= v <= 1.4),
}

INK, MUTED, RED, GREEN = "#191919", "#666666", "#f47230", "#00b894"
plt.rcParams.update({"svg.hashsalt": "simulation-results", "font.size": 10,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK})


def score(real, syn, items, floor):
    st = MT.correlation_structure(real, syn, items)
    co = MT.coefficient_recovery(real, syn, items, BL.DEMOS)
    big = co["beta_real"].abs() > 0.1
    return {
        "w1_over_floor": float(MT.wasserstein_per_item(real, syn, items).mean() / floor),
        "mean_abs_shift": float(MT.positivity_shift(real, syn, items).abs().mean()),
        "spread_ratio": float(MT.spread_ratio(real, syn, items).mean()),
        "structure_slope": float(st["slope"]),
        "frobenius": float(st["frobenius"]),
        "pc1_congruence": float(st["pc1_congruence"]),
        "sign_agreement": float(co["sign_agree"].mean()),
        "coef_ratio": float(co.loc[big, "ratio"].median()),
    }


def main():
    OUT.mkdir(exist_ok=True)
    per_seed, floors = [], []
    for seed in SEEDS:
        pop = BL.simulate_population(n=4000, seed=seed)
        train, test = BL.split_halves(pop, seed)
        floor = float(MT.bootstrap_floor(test, BL.ITEMS).mean())
        floors.append(floor)
        rng = np.random.default_rng(seed + 50)
        tables = {"real_other_half": train}
        for name, gen in BL.GENERATORS.items():
            tables[name] = BL.apply_mask(gen(train, test, BL.ITEMS, rng), test, BL.ITEMS)
        row = {name: score(test, tab, BL.ITEMS, floor) for name, tab in tables.items()}
        # Same copula fit and draws, scored without copying the missing pattern.
        unmasked = BL.gaussian_copula(train, test, BL.ITEMS, np.random.default_rng(seed + 60))
        row["gaussian_copula_masked_again"] = score(
            test, BL.apply_mask(unmasked, test, BL.ITEMS), BL.ITEMS, floor)
        row["gaussian_copula_unmasked"] = score(test, unmasked, BL.ITEMS, floor)
        per_seed.append(row)
    agg = {}
    for name in ROWS:
        agg[name] = {}
        for m in METRICS:
            v = np.array([s[name][m] for s in per_seed])
            agg[name][m] = {"mean": round(float(v.mean()), 4), "min": round(float(v.min()), 4),
                            "max": round(float(v.max()), 4)}
    for name in ("gaussian_copula_masked_again", "gaussian_copula_unmasked"):
        agg[name] = {m: {"mean": round(float(np.mean([s[name][m] for s in per_seed])), 4)}
                     for m in ("w1_over_floor", "mean_abs_shift", "structure_slope")}
    flags = {name: {m: bool(METRICS[m][1](agg[name][m]["mean"])) for m in METRICS}
             for name in ROWS}
    results = {
        "provenance": "Simulated populations with known structure and non-LLM generators; "
                      "no survey microdata and no language-model output.",
        "settings": {"seeds": SEEDS, "respondents": 4000, "items": len(BL.ITEMS),
                     "split": "generators fitted on one random half, scored on the other",
                     "coef_ratio": "median synthetic/real demographic coefficient over "
                                   "coefficients with |real| > 0.1",
                     "labels": BL.LABELS},
        "bootstrap_floor": {"mean": round(float(np.mean(floors)), 4)},
        "aggregate": agg,
        "flagged_by_illustrative_bands": flags,
        "per_seed": [{k: {m: round(x, 4) for m, x in v.items()} for k, v in s.items()}
                     for s in per_seed],
    }
    (OUT / "baselines_results.json").write_text(json.dumps(results, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, len(METRICS))
    ax.set_ylim(0, len(ROWS))
    ax.invert_yaxis()
    for i, name in enumerate(ROWS):
        for j, m in enumerate(METRICS):
            flagged = flags[name][m]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=RED if flagged else GREEN,
                                       alpha=0.75 if flagged else 0.25, lw=0))
            ax.text(j + 0.5, i + 0.5, f"{agg[name][m]['mean']:.2f}", ha="center", va="center",
                    color=INK, fontsize=10)
    ax.set_xticks(np.arange(len(METRICS)) + 0.5, [METRICS[m][0] for m in METRICS], fontsize=9)
    ax.set_yticks(np.arange(len(ROWS)) + 0.5, [BL.LABELS[r] for r in ROWS], fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    ax.set_title("Which metric catches which generator (orange = outside the stated band; "
                 "mean of 5 populations)", fontsize=10, pad=44)
    fig.tight_layout()
    fig.savefig(OUT / "baselines_ladder.svg", format="svg", metadata={"Date": None})
    plt.close(fig)

    print(f"floor {np.mean(floors):.4f}")
    for name in ROWS:
        print(f"{name:22s} " + " ".join(f"{m} {agg[name][m]['mean']:.3f}" for m in METRICS))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
