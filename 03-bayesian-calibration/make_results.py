"""Regenerate the Project 3 results page numbers and charts.

Five simulated panels (seeds 0-4), each 500 respondents x 15 contexts with a
median of about four ratings per respondent. Fits complete, no and partial
pooling on the training ratings and scores held-out ratings. Offline and
deterministic.

    uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/make_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pooling as P

OUT = Path(__file__).parent / "report"
SEEDS = [0, 1, 2, 3, 4]
LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
BUCKETS = [(0, 0, "0 (new)"), (1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"),
           (5, 8, "5-8"), (9, 99, "9+")]
NAMES = {"complete": "complete pooling", "none": "no pooling", "partial": "partial pooling"}

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
COLOURS = {"complete": AQUA, "none": ORANGE, "partial": BLUE}
plt.rcParams.update({
    "svg.hashsalt": "simulation-results", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 11,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, format="svg", metadata={"Date": None})
    plt.close(fig)


def summarise(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": round(float(a.mean()), 4), "min": round(float(a.min()), 4),
            "max": round(float(a.max()), 4)}


def main():
    OUT.mkdir(exist_ok=True)
    per_seed = []
    shrink = None
    for seed in SEEDS:
        panel, fits, train, calib, ev, n_train = P.run(seed)
        y_ev, y_cal = panel.y[ev], panel.y[calib]
        row = {"seed": seed, "ratings": int(len(panel.y)), "train": int(train.sum()),
               "calibration": int(calib.sum()), "evaluation": int(ev.sum()),
               "median_ratings_per_respondent": float(np.median(np.bincount(panel.resp))),
               "sigma_hat": fits["partial"].sigma,
               "beta_corr": float(np.corrcoef(fits["partial"].beta, panel.beta)[0, 1]),
               "models": {}}
        for name, fit in fits.items():
            pr = fit.predict(panel.resp[ev], panel.ctx[ev])
            m = {"rps": P.rps(pr, y_ev), "log_score": P.log_score(pr, y_ev),
                 "coverage": {}, "set_size": {}, "rps_by_bucket": {}}
            for lv in LEVELS:
                cov, size = P.expected_coverage(pr, y_ev, lv)
                m["coverage"][str(lv)], m["set_size"][str(lv)] = cov, size
            counts = n_train[panel.resp[ev]]
            for lo, hi, label in BUCKETS:
                sel = (counts >= lo) & (counts <= hi)
                m["rps_by_bucket"][label] = P.rps(pr[sel], y_ev[sel]) if sel.any() else None
            row["models"][name] = m
        # Conformal wrapper around the overconfident no-pooling model.
        none = fits["none"]
        cal_pr = none.predict(panel.resp[calib], panel.ctx[calib])
        ev_pr = none.predict(panel.resp[ev], panel.ctx[ev])
        row["conformal_none"] = {}
        for lv in LEVELS:
            cov, size = P.conformal_sets(cal_pr, y_cal, ev_pr, y_ev, lv)
            row["conformal_none"][str(lv)] = {"coverage": cov, "set_size": size}
        per_seed.append(row)
        if seed == 0:
            rated = n_train > 0
            shrink = {"true": panel.alpha[rated], "n": n_train[rated],
                      "none": fits["none"].alpha_hat[rated],
                      "partial": fits["partial"].post[rated] @ P.GRID}

    agg = {"sigma_hat": summarise([r["sigma_hat"] for r in per_seed]),
           "beta_corr": summarise([r["beta_corr"] for r in per_seed]),
           "evaluation_ratings_per_seed": summarise([r["evaluation"] for r in per_seed]),
           "models": {}}
    for name in NAMES:
        ms = [r["models"][name] for r in per_seed]
        agg["models"][name] = {
            "rps": summarise([m["rps"] for m in ms]),
            "log_score": summarise([m["log_score"] for m in ms]),
            "coverage": {lv: summarise([m["coverage"][lv] for m in ms]) for lv in map(str, LEVELS)},
            "set_size": {lv: summarise([m["set_size"][lv] for m in ms]) for lv in map(str, LEVELS)},
            "rps_by_bucket": {b[2]: summarise([m["rps_by_bucket"][b[2]] for m in ms
                                               if m["rps_by_bucket"][b[2]] is not None])
                              for b in BUCKETS},
        }
    agg["conformal_none"] = {
        lv: {"coverage": summarise([r["conformal_none"][lv]["coverage"] for r in per_seed]),
             "set_size": summarise([r["conformal_none"][lv]["set_size"] for r in per_seed])}
        for lv in map(str, LEVELS)}
    agg["partial_beats_both_on_rps_in_seeds"] = int(sum(
        r["models"]["partial"]["rps"] < min(r["models"]["none"]["rps"],
                                            r["models"]["complete"]["rps"])
        for r in per_seed))
    rmse = {k: float(np.sqrt(np.mean((shrink[k] - shrink["true"]) ** 2)))
            for k in ("none", "partial")}

    results = {
        "provenance": "Simulated panels with known parameters; no real respondents.",
        "settings": {"seeds": SEEDS, "respondents": 500, "contexts": 15,
                     "true_sigma": 1.2, "cold_start_respondents": 80,
                     "held_out": "all ratings of cold-start respondents plus the last "
                                 "rating of every other respondent with >= 2 ratings",
                     "coverage": "randomised highest-probability sets (exact under calibration)"},
        "aggregate": agg,
        "alpha_rmse_seed0": {k: round(v, 4) for k, v in rmse.items()},
        "per_seed": per_seed,
    }
    def rounded(v):
        if isinstance(v, dict):
            return {k: rounded(x) for k, x in v.items()}
        if isinstance(v, list):
            return [rounded(x) for x in v]
        return round(float(v), 4) if isinstance(v, (float, np.floating)) else v
    results = rounded(results)
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float) + "\n")

    # Chart 1: RPS by how many ratings the respondent contributed.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(BUCKETS))
    for name in NAMES:
        b = agg["models"][name]["rps_by_bucket"]
        ax.plot(x, [b[k[2]]["mean"] for k in BUCKETS], "o-", ms=6, color=COLOURS[name],
                label=NAMES[name])
    ax.set_xticks(x, [b[2] for b in BUCKETS])
    ax.set(xlabel="ratings this respondent contributed to training",
           ylabel="ranked probability score (lower is better)",
           title="Partial pooling wins most where data is sparse (mean of 5 panels)")
    ax.legend(loc="upper right")
    save(fig, "rps_by_ratings.svg")

    # Chart 2: calibration -- nominal versus achieved coverage.
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot([0.45, 1.0], [0.45, 1.0], color=MUTED, lw=1, ls=":", label="perfect calibration")
    for name in NAMES:
        c = agg["models"][name]["coverage"]
        ax.plot(LEVELS, [c[str(lv)]["mean"] for lv in LEVELS], "o-", ms=6,
                color=COLOURS[name], label=NAMES[name])
    cc = agg["conformal_none"]
    ax.plot(LEVELS, [cc[str(lv)]["coverage"]["mean"] for lv in LEVELS], "s--", ms=6,
            color=INK, lw=1.5, label="no pooling + split conformal")
    ax.set(xlabel="stated coverage of the prediction set", ylabel="achieved coverage on held-out ratings",
           title="Does a stated 80% set hold the truth 80% of the time?", xlim=(0.45, 1.0),
           ylim=(0.35, 1.0))
    ax.legend(loc="upper left", fontsize=9)
    save(fig, "calibration.svg")

    # Chart 3: shrinkage of respondent effects (seed 0).
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for ax, key in zip(axes, ("none", "partial")):
        sizes = 8 + 3 * np.minimum(shrink["n"], 15)
        ax.scatter(shrink["true"], shrink[key], s=sizes, color=COLOURS[key], alpha=0.35, lw=0)
        ax.plot([-4, 4], [-4, 4], color=MUTED, lw=1, ls=":")
        ax.set(xlabel="true respondent effect", xlim=(-4.2, 4.2), ylim=(-6.5, 6.5),
               title=f"{NAMES[key]} (RMSE {rmse[key]:.2f})")
    axes[0].set_ylabel("estimated respondent effect")
    fig.suptitle("Estimates of each person's tendency, panel 0 (dot size = ratings given)",
                 fontsize=11)
    save(fig, "shrinkage.svg")

    print(json.dumps({k: agg[k] for k in ("sigma_hat", "beta_corr",
                                          "partial_beats_both_on_rps_in_seeds")}))
    for name in NAMES:
        m = agg["models"][name]
        print(f"{name:9s} rps {m['rps']['mean']:.4f} log {m['log_score']['mean']:.3f} "
              f"cov80 {m['coverage']['0.8']['mean']:.3f} cov90 {m['coverage']['0.9']['mean']:.3f} "
              f"size90 {m['set_size']['0.9']['mean']:.2f}")
    print("conformal(none) cov80/90", cc["0.8"]["coverage"]["mean"], cc["0.9"]["coverage"]["mean"],
          "size90", cc["0.9"]["set_size"]["mean"])
    print("rmse", rmse)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
