"""Regenerate the Project 4 results page numbers and charts.

No GSS microdata and no language-model output exist in this repository, so
every number here comes from SIMULATED respondents with a known structure.
That still answers two real questions about the harness:

1. Specificity: when one distortion is injected at increasing strength, does
   its own metric move, and do the other metrics stay quiet?
2. What do the metric curves look like for a simple STATISTICAL stand-in
   respondent model (linear regression plus resampled residuals, not an LLM)
   as it is conditioned on more of the person's real answers (k = 0..16)?
   This gives a reference shape for the planned LLM conditioning sweep.

Writes report/results.json and report/*.svg. Run from the repository root:

    uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/make_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import (bootstrap_floor, coefficient_recovery, correlation_structure,
                     positivity_shift, wasserstein_per_item)

OUT = Path(__file__).parent / "report"
SCALE = 5
DEMOS = ["age_z", "educ_z"]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "svg.hashsalt": "simulation-results",
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, format="svg", metadata={"Date": None})
    plt.close(fig)


def simulate_population(n, k_items, rng, loadings):
    """Ordinal 1-5 items driven by one latent trait plus two demographics.
    Same generative cartoon as validate_metrics.py, with more items."""
    age = rng.normal(size=n)
    educ = rng.normal(size=n)
    trait = 0.8 * rng.normal(size=n) + 0.4 * age - 0.3 * educ
    latent = np.outer(trait, loadings) + rng.normal(0, 0.8, (n, k_items))
    ratings = np.clip(np.digitize(latent, [-1.5, -0.5, 0.5, 1.5]) + 1, 1, SCALE)
    df = pd.DataFrame(ratings, columns=[f"q{i}" for i in range(k_items)])
    df["age_z"], df["educ_z"] = age, educ
    return df


# ----------------------------------------------------- part 1: specificity

def inject(df, items, kind, strength, rng):
    """Inject one distortion at strength in [0, 1]."""
    out = df.copy()
    if kind == "positivity":
        # each answer moves one step up with probability = strength
        for c in items:
            out[c] = np.minimum(out[c] + (rng.random(len(out)) < strength), SCALE)
    elif kind == "structure":
        # a share of respondents get each item drawn independently from the
        # item's marginal: marginals survive, within-person co-occurrence dies
        m = rng.random(len(out)) < strength
        for c in items:
            out.loc[m, c] = rng.permutation(out.loc[m, c].to_numpy())
    elif kind == "demographic":
        # reverse the education gradient for a share of items
        n_flip = int(round(strength * len(items)))
        for c in items[:n_flip]:
            resid = out[c] - out[c].mean()
            slope = np.polyfit(out["educ_z"], resid, 1)[0]
            out[c] = np.clip(np.rint(out[c] - 2 * slope * out["educ_z"]), 1, SCALE)
    return out


def headline(real, syn, items):
    shift = positivity_shift(real, syn, items).mean()
    wd = wasserstein_per_item(real, syn, items).mean()
    struct = correlation_structure(real, syn, items)
    coefs = coefficient_recovery(real, syn, items, DEMOS)
    return {
        "mean_shift": float(shift),
        "mean_w1": float(wd),
        "structure_slope": float(struct["slope"]),
        "sign_agreement": float(coefs["sign_agree"].mean()),
    }


def specificity(n=2000, k_items=12, reps=5):
    strengths = [0.0, 0.25, 0.5, 0.75, 1.0]
    kinds = ["positivity", "structure", "demographic"]
    table = {kind: {m: [] for m in ("mean_shift", "mean_w1", "structure_slope",
                                    "sign_agreement")} for kind in kinds}
    floor = None
    for kind in kinds:
        for s in strengths:
            vals = []
            for r in range(reps):
                rng = np.random.default_rng(100 + r)
                load = rng.uniform(0.4, 0.9, k_items)
                pop = simulate_population(2 * n, k_items, rng, load)
                items = [f"q{i}" for i in range(k_items)]
                a = pop.iloc[:n].reset_index(drop=True)
                b = pop.iloc[n:].reset_index(drop=True)
                if floor is None:
                    floor = float(bootstrap_floor(a, items, n_boot=50).mean())
                vals.append(headline(a, inject(b, items, kind, s, rng), items))
            for m in table[kind]:
                table[kind][m].append(round(float(np.mean([v[m] for v in vals])), 4))
    return strengths, table, floor


# ------------------------------------------- part 2: conditioning stand-in

def conditioned_predictions(train, test, target, cond_items, rng, sample=True):
    """Linear regression of the target on demographics + conditioning items,
    fitted on `train`. Sampled mode adds a residual drawn from the training
    residuals before rounding to the 1-5 scale; point mode rounds the mean."""
    cols = DEMOS + cond_items
    X = np.column_stack([np.ones(len(train))] + [train[c].to_numpy(float) for c in cols])
    y = train[target].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ b
    Xt = np.column_stack([np.ones(len(test))] + [test[c].to_numpy(float) for c in cols])
    pred = Xt @ b
    if sample:
        pred = pred + rng.choice(resid, size=len(test))
    return np.clip(np.rint(pred), 1, SCALE)


def conditioning_sweep(n_train=3000, n_test=1500, n_targets=8, n_pool=16, reps=10):
    ks = [0, 1, 2, 4, 8, 16]
    k_items = n_targets + n_pool
    targets = [f"q{i}" for i in range(n_targets)]
    pool = [f"q{i}" for i in range(n_targets, k_items)]
    res = {mode: {m: [] for m in ("w1_over_floor", "structure_slope",
                                  "sign_agreement", "exact_accuracy")}
           for mode in ("sampled", "point")}
    spread = {mode: [] for mode in res}
    for mode in res:
        per_k = {k: [] for k in ks}
        for r in range(reps):
            rng = np.random.default_rng(500 + r)
            load = rng.uniform(0.4, 0.9, k_items)
            pop = simulate_population(n_train + n_test, k_items, rng, load)
            train = pop.iloc[:n_train].reset_index(drop=True)
            test = pop.iloc[n_train:].reset_index(drop=True)
            floor = float(bootstrap_floor(test, targets, n_boot=30, seed=r).mean())
            for k in ks:
                syn = test.copy()
                for t in targets:
                    syn[t] = conditioned_predictions(train, test, t, pool[:k], rng,
                                                     sample=(mode == "sampled"))
                h = headline(test, syn, targets)
                acc = float(np.mean([(syn[t] == test[t]).mean() for t in targets]))
                per_k[k].append({
                    "w1_over_floor": h["mean_w1"] / floor,
                    "structure_slope": h["structure_slope"],
                    "sign_agreement": h["sign_agreement"],
                    "exact_accuracy": acc,
                })
        for m in res[mode]:
            vals = [[d[m] for d in per_k[k]] for k in ks]
            res[mode][m] = [round(float(np.mean(v)), 4) for v in vals]
        spread[mode] = {m: [[round(float(np.min([d[m] for d in per_k[k]])), 4),
                             round(float(np.max([d[m] for d in per_k[k]])), 4)]
                            for k in ks] for m in res[mode]}
    return ks, res, spread


def main():
    OUT.mkdir(exist_ok=True)
    print("1/2 specificity sweep ...")
    strengths, spec, floor = specificity()
    print("2/2 conditioning stand-in sweep ...")
    ks, cond, cond_range = conditioning_sweep()

    results = {
        "provenance": "Simulated respondents and a regression stand-in only. "
                      "No GSS microdata and no language-model output.",
        "specificity": {
            "settings": {"respondents_per_half": 2000, "items": 12, "scale": "1-5",
                         "replicates": 5},
            "strengths": strengths,
            "bootstrap_w1_floor": round(floor, 4),
            "by_injected_distortion": spec,
        },
        "conditioning_standin": {
            "settings": {"train_respondents": 3000, "test_respondents": 1500,
                         "target_items": 8, "conditioning_pool": 16,
                         "replicates": 10,
                         "model": "OLS on demographics + first k pool items; "
                                  "'sampled' adds a resampled training residual, "
                                  "'point' rounds the prediction"},
            "k": ks,
            "mean": cond,
            "min_max_over_replicates": cond_range,
        },
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # Chart 1: specificity small multiples (one panel per metric).
    metrics = [("mean_shift", "mean answer shift (scale points)"),
               ("structure_slope", "correlation-structure slope (1 = intact)"),
               ("sign_agreement", "demographic sign agreement")]
    labels = {"positivity": "positivity injected", "structure": "structure collapse injected",
              "demographic": "education gradient reversed"}
    colours = {"positivity": BLUE, "structure": ORANGE, "demographic": AQUA}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    for ax, (m, title) in zip(axes, metrics):
        for kind in ("positivity", "structure", "demographic"):
            ax.plot(strengths, spec[kind][m], "o-", ms=5, color=colours[kind],
                    label=labels[kind])
        ax.set(title=title, xlabel="injected strength (0 = none, 1 = full)")
        ax.title.set_fontsize(10)
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Each metric moves with its own distortion (simulated respondents, 5 replicates)",
                 fontsize=11)
    save(fig, "metric_specificity.svg")

    # Chart 2: conditioning stand-in, structure slope + W1/floor.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for mode, c, ls in (("sampled", BLUE, "-"), ("point", ORANGE, "--")):
        name = ("stand-in samples an answer" if mode == "sampled"
                else "stand-in gives its single best guess")
        for ax, m in zip(axes, ("structure_slope", "w1_over_floor")):
            if mode == "point" and m == "structure_slope":
                continue  # unstable for rounded point predictions; see RESULTS.md
            lo = [v[0] for v in cond_range[mode][m]]
            hi = [v[1] for v in cond_range[mode][m]]
            ax.fill_between(ks, lo, hi, color=c, alpha=0.15, lw=0)
            ax.plot(ks, cond[mode][m], "o" + ls, ms=5, color=c, label=name)
    axes[0].axhline(1.0, color=MUTED, lw=1, ls=":")
    axes[0].set(title="Correlation structure among held-out items (sampling stand-in)",
                xlabel="real answers given to the stand-in (k)",
                ylabel="slope of synthetic vs real correlations")
    axes[1].axhline(1.0, color=MUTED, lw=1, ls=":")
    axes[1].set(title="Distance from real answer distributions",
                xlabel="real answers given to the stand-in (k)",
                ylabel="Wasserstein distance / sampling floor")
    axes[1].set_yscale("log")
    axes[1].set_yticks([1, 2, 5, 10, 20])
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1].legend(loc="center right", fontsize=8.5)
    fig.suptitle("Statistical stand-in, not an LLM: conditioning depth vs distortion "
                 "(10 replicates, band = min-max)", fontsize=11)
    for ax in axes:
        ax.title.set_fontsize(10)
        ax.set_xticks(ks)
    save(fig, "conditioning_standin.svg")

    print(json.dumps(results["specificity"]["by_injected_distortion"], indent=None))
    print(json.dumps(results["conditioning_standin"]["mean"], indent=None))
    print(f"floor {floor:.4f}; wrote {OUT}")


if __name__ == "__main__":
    main()
