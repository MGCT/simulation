"""Regenerate the Project 2 (toy DPO) results page numbers and charts.

Offline and deterministic; no model weights, no API calls.

    uv run --locked --project 02-dpo-finetune python 02-dpo-finetune/make_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import toy_dpo as T

OUT = Path(__file__).parent / "report"
BETAS = [0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
FINITE_BETAS = [0.1, 1.0]
FINITE_STEPS = 1000
SEEDS = [0, 1, 2]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "svg.hashsalt": "simulation-results", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 10,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, format="svg", metadata={"Date": None})
    plt.close(fig)


def mean_over_seeds(fn):
    rows = [fn(s) for s in SEEDS]
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}


def population(beta, lam):
    def one(seed):
        world = T.make_world(seed=seed)
        held = T.sample_pairs(world, 4, np.random.default_rng(seed + 200), lam=lam)
        return T.evaluate(world, T.optimum_logits(world, beta, lam=lam), beta, held, lam=lam)
    return mean_over_seeds(one)


def finite_curve(beta, seed=0):
    world = T.make_world(seed=seed)
    rng = np.random.default_rng(seed + 100)
    train_pairs = T.sample_pairs(world, 4, rng)
    held = T.sample_pairs(world, 4, rng)
    x, w, l = train_pairs
    rows = []

    def record(t, logits):
        e = T.evaluate(world, logits, beta, held)
        e["step"] = t
        e["train_loss"] = T.dpo_loss_and_grad(logits, world.ref, x, w, l, beta)[0]
        rows.append({k: round(float(v), 4) for k, v in e.items()})

    T.train(world.ref, lambda z: T.dpo_loss_and_grad(z, world.ref, x, w, l, beta),
            FINITE_STEPS, lr=0.05, record=record)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    pop_biased = {b: population(b, lam=1.0) for b in BETAS}
    pop_fair = {b: population(b, lam=0.0) for b in BETAS}
    finite = {b: finite_curve(b) for b in FINITE_BETAS}

    results = {
        "provenance": "Toy tabular policy with simulated quality, length and judge; "
                      "no language model, no real preference data.",
        "settings": {"prompts": 300, "responses_per_prompt": 6,
                     "judge": "P(a>b) = sigmoid(1.5*dq + lam*dl); lam=1 biased, lam=0 length-blind",
                     "population_seeds": SEEDS, "finite_pairs_per_prompt": 4,
                     "finite_optimiser": "full-batch Adam, lr 0.05", "finite_seed": 0},
        "population_biased_judge": {str(b): v for b, v in pop_biased.items()},
        "population_length_blind_judge": {str(b): v for b, v in pop_fair.items()},
        "finite_data_curves": {str(b): v for b, v in finite.items()},
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # Chart 1: population DPO -- beta sweep.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot(BETAS, [pop_biased[b]["judge_win_rate"] * 100 for b in BETAS], "o-", ms=5,
            color=ORANGE, label="judged by the length-biased judge")
    ax.plot(BETAS, [pop_biased[b]["true_win_rate"] * 100 for b in BETAS], "o-", ms=5,
            color=BLUE, label="judged on quality only (length-blind)")
    ax.set(xscale="log", xlabel="beta (strength of the tether to the reference)",
           ylabel="win rate against the reference policy (%)",
           title="Trained with a length-biased judge: apparent vs real gain")
    ax.legend(loc="upper right", fontsize=8.5)
    ax = axes[1]
    ax.plot(BETAS, [pop_biased[b]["length_gain"] for b in BETAS], "o-", ms=5,
            color=ORANGE, label="length-biased judge")
    ax.plot(BETAS, [pop_fair[b]["length_gain"] for b in BETAS], "s--", ms=5,
            color=AQUA, label="length-blind judge")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set(xscale="log", xlabel="beta", ylabel="change in mean response length (sd units)",
           title="Responses get longer only when the judge rewards length")
    ax.legend(loc="upper right", fontsize=8.5)
    for a in axes:
        a.set_xticks(BETAS, [f"{b:g}" for b in BETAS])
        a.minorticks_off()
    fig.suptitle("Population DPO (infinite pairs), mean of 3 toy worlds", fontsize=11)
    save(fig, "beta_sweep.svg")

    # Population-optimal KL for the same world (seed 0), as the target the
    # finite-data run would reach if beta acted as a real tether.
    w0 = T.make_world(seed=0)
    held0 = T.sample_pairs(w0, 4, np.random.default_rng(200))
    target = {b: T.evaluate(w0, T.optimum_logits(w0, b), b, held0) for b in FINITE_BETAS}
    results["finite_population_targets_seed0"] = {
        str(b): {k: round(float(v), 4) for k, v in target[b].items()} for b in FINITE_BETAS}
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # Chart 2: finite data -- training longer.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for b, c in zip(FINITE_BETAS, (ORANGE, BLUE)):
        steps = [r["step"] for r in finite[b]]
        axes[0].plot(steps, [r["kl"] for r in finite[b]], color=c, label=f"beta = {b:g}")
        axes[1].plot(steps, [r["heldout_accuracy"] * 100 for r in finite[b]], color=c,
                     label=f"beta = {b:g}")
    axes[0].axhline(target[1.0]["kl"], color=BLUE, lw=1, ls=":",
                    label="infinite-data optimum, beta = 1")
    axes[0].set(xlabel="training step (full batch)", ylabel="KL from reference (nats per prompt)",
                title="With few pairs, beta = 1 overshoots its own optimum", ylim=(0, 1.6))
    axes[1].axhline(target[1.0]["heldout_accuracy"] * 100, color=MUTED, lw=1, ls=":",
                    label="infinite-data optimum")
    axes[1].axhline(50, color=MUTED, lw=1)
    axes[1].set(xlabel="training step (full batch)",
                ylabel="held-out pairs ranked correctly (%)", ylim=(45, 90),
                title="...while held-out accuracy is flat after ~50 steps")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Finite data: 4 judge-labelled pairs per prompt (one toy world)", fontsize=11)
    save(fig, "finite_data.svg")

    for b in BETAS:
        pb, pf = pop_biased[b], pop_fair[b]
        print(f"beta {b:>4}: KL {pb['kl']:.3f} judge {pb['judge_win_rate']:.3f} "
              f"true {pb['true_win_rate']:.3f} len {pb['length_gain']:+.3f} "
              f"| fair len {pf['length_gain']:+.3f} true {pf['true_win_rate']:.3f}")
    for b in FINITE_BETAS:
        rows = finite[b]
        pick = [rows[i] for i in (4, 29, 99)]
        print(b, [(r["step"], r["kl"], r["heldout_accuracy"], r["true_win_rate"], r["train_loss"])
                  for r in pick])
    print("targets", results["finite_population_targets_seed0"])
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
