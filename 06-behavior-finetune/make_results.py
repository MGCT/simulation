"""Regenerate the Project 6 small-model results page numbers and charts.

Five simulated datasets (seeds 0-4), two held-out designs, nine models.
Every model is a small CPU-trained stand-in (NumPy), not a fine-tuned
language model. Datasets are processed in parallel worker processes; each
is seeded, so the numbers do not depend on the number of workers.

    uv run --locked --project 06-behavior-finetune python 06-behavior-finetune/make_results.py
"""

from __future__ import annotations

import json
import os

# One BLAS thread per worker process: the matrices are small, and several
# multi-threaded workers on one machine slow each other down badly.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

import behavior_sim as B
import eval_harness as H
import experiment as E

OUT = Path(__file__).parent / "report"
SEEDS = [0, 1, 2, 3, 4]
DESIGNS = ["participants", "conditions"]

BLUE, ORANGE, AQUA, PURPLE, INK, MUTED, GRIDC = (
    "#257de0", "#f47230", "#00b894", "#8e5cd9", "#191919", "#666666", "#e5e5e5")
plt.rcParams.update({
    "svg.hashsalt": "simulation-results", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 11,
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2,
})


def ci95(vals):
    a = np.asarray(vals, dtype=float)
    half = student_t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return {"mean": round(float(a.mean()), 4), "ci95": round(float(half), 4)}


def harness_floor(seed, design):
    """eval_harness.py's own bootstrap floor on the test set."""
    world, df = B.simulate(seed)
    _, _, te = E.split_masks(df, design)
    truth = df.loc[te, H.CELL + ["participant_id", "response"]]
    return H.distribution_alignment(truth, truth)["empirical_best"]


def job(args):
    seed, design = args
    out = E.evaluate(seed, design)
    out["harness_floor"] = harness_floor(seed, design)
    return out


def summarise(runs):
    res = {"realised": {}, "expected": {}, "test_cross_entropy": {}}
    for key in runs[0]["realised"]:
        res["realised"][key] = {m: ci95([r["realised"][key][m] for r in runs])
                                for m in ("accuracy", "wasserstein")}
    for key in runs[0]["expected"]:
        res["expected"][key] = {m: ci95([r["expected"][key][m] for r in runs])
                                for m in ("accuracy", "wasserstein")}
    for key in runs[0]["test_ce"]:
        res["test_cross_entropy"][key] = ci95([r["test_ce"][key] for r in runs])
    res["floor_resample"] = ci95([r["floor_resample"] for r in runs])
    res["harness_bootstrap_floor"] = ci95([r["harness_floor"] for r in runs])
    res["fitted_temperature"] = ci95([r["info"]["temperature"] for r in runs])
    res["mlp_early_stop_epoch"] = ci95([r["info"]["mlp_early_stop_epoch"] for r in runs])
    return res


def frontier_chart(res, design, ax):
    ex = res["expected"]
    styles = {"oracle": (INK, "true probabilities"), "softmax_ce": (BLUE, "logistic, cross-entropy"),
              "mlp_early_stop": (AQUA, "MLP, early-stopped")}
    for name, (colour, label) in styles.items():
        temps = sorted(E.TEMPS)
        xs = [res["realised"][f"{name}|best guess"]["wasserstein"]["mean"]]
        ys = [res["realised"][f"{name}|best guess"]["accuracy"]["mean"]]
        for T in temps:
            k = f"{name}|T={T}"
            xs.append(ex[k]["wasserstein"]["mean"])
            ys.append(ex[k]["accuracy"]["mean"])
        ax.plot(xs, ys, "o-", ms=4, color=colour, label=label + " (best guess, then T = 0.25 to 1.5)")
    points = {"ridge|best guess": (ORANGE, "s", "linear regression, squared error"),
              "softmax_hist|T=1.0": (PURPLE, "D", "logistic, cell-histogram objective"),
              "cell_marginal|T=1.0": (MUTED, "^", "cell histogram (no individual information)"),
              "mlp_overfit|T=1.0": (ORANGE, "v", "MLP, overfitted"),
              "mlp_overfit_temp|T=1.0": (ORANGE, "P", "overfitted MLP + temperature scaling")}
    for key, (colour, marker, label) in points.items():
        src = res["realised"] if key.endswith("best guess") else ex
        ax.plot(src[key]["wasserstein"]["mean"], src[key]["accuracy"]["mean"], marker,
                color=colour, ms=8, label=label, lw=0)
    ax.axvline(res["floor_resample"]["mean"], color=MUTED, lw=1, ls=":")
    ax.text(res["floor_resample"]["mean"], 0.655, " sampling floor",
            color=MUTED, fontsize=8)
    ax.set(xlabel="distance from the true response distribution (W1, lower is better)",
           ylabel="individual accuracy (higher is better)",
           title={"participants": "New participants, seen conditions",
                  "conditions": "Unseen condition in each study"}[design],
           ylim=(0.65, 0.81))


def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    jobs = [(s, d) for d in DESIGNS for s in SEEDS]
    workers = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(job, jobs))
    results = {
        "provenance": "Simulated behavioural data with known response distributions; small "
                      "NumPy models trained on CPU. Not a language model and not fine-tuning.",
        "settings": {"seeds": SEEDS, "studies": B.N_STUDIES, "conditions_per_study": B.N_CONDITIONS,
                     "participants_per_cell": 500, "split": "60% train, 20% validation, 20% test "
                     "per cell; 'conditions' design holds out the last condition of every study",
                     "temperatures": E.TEMPS, "interval": "95% t-interval over the 5 seeds",
                     "models": E.LABELS},
    }
    for d in DESIGNS:
        results[d] = summarise([r for (s, dd), r in zip(jobs, done) if dd == d])
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, d in zip(axes, DESIGNS):
        frontier_chart(results[d], d, ax)
    axes[1].set_ylabel("")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Accuracy against distributional fit, mean of 5 simulated datasets", fontsize=11)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(OUT / "frontier.svg", format="svg", metadata={"Date": None})
    plt.close(fig)

    for d in DESIGNS:
        r = results[d]
        print(f"== {d}: floor {r['floor_resample']['mean']:.4f} "
              f"(harness bootstrap {r['harness_bootstrap_floor']['mean']:.4f}), "
              f"T fitted {r['fitted_temperature']['mean']:.2f}")
        for k, v in r["realised"].items():
            print(f"  realised {k:32s} acc {v['accuracy']['mean']:.4f} ±{v['accuracy']['ci95']:.4f} "
                  f"W1 {v['wasserstein']['mean']:.4f} ±{v['wasserstein']['ci95']:.4f}")
        for k, v in r["expected"].items():
            print(f"  expected {k:32s} acc {v['accuracy']['mean']:.4f} ±{v['accuracy']['ci95']:.4f} "
                  f"W1 {v['wasserstein']['mean']:.4f} ±{v['wasserstein']['ci95']:.4f}")
        print("  test CE", {k: v["mean"] for k, v in r["test_cross_entropy"].items()})
    print(f"Wrote {OUT} in {time.time() - t0:.0f} s with {workers} worker processes")


if __name__ == "__main__":
    main()
