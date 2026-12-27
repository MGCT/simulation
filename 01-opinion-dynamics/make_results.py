"""Regenerate the Project 1 results page numbers and charts.

Everything here is offline and deterministic (fixed seeds, no API calls):

1. Deffuant-Weisbuch (DW) cluster count versus confidence bound eps,
   compared with the floor(1 / (2 eps)) rule.
2. Hegselmann-Krause (HK) versus DW on the same eps grid: where each
   society reaches consensus.
3. The LLM-society harness driven by MOCK agents (deterministic stand-ins,
   not language models): how a bounded-confidence rule, a sycophantic rule
   and a stubborn rule play out through the same pairing/prompt/parsing
   pipeline that real models would use.

Writes report/results.json and report/*.svg. Run from the repository root:

    uv run --locked --project 01-opinion-dynamics python 01-opinion-dynamics/make_results.py

Smaller than the full sweeps in sweep_dw.py / sweep_hk.py (fewer seeds and a
coarser grid) so it finishes in well under a minute.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm_backend import MockBackend
from llm_society import run_society
from metrics import UNIFORM_STD, dispersion, major_cluster_count
from models import deffuant, hegselmann_krause

OUT = Path(__file__).parent / "report"

# Chart style: one light theme, categorical slots in fixed order.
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


# ---------------------------------------------------------------- settings
N_AGENTS = 500
DW_SEEDS = 30
DW_EPS = np.round(np.arange(0.05, 0.61, 0.05), 2)
HK_SEEDS = 30
HK_EPS = np.round(np.arange(0.05, 0.41, 0.01), 2)
MOCK_N, MOCK_ROUNDS, MOCK_SEEDS, MOCK_EPS = 60, 40, 12, 0.2


def dw_sweep():
    counts = np.empty((len(DW_EPS), DW_SEEDS), dtype=int)
    for k, eps in enumerate(DW_EPS):
        for s in range(DW_SEEDS):
            x, _ = deffuant(N_AGENTS, eps, mu=0.5, rng=1000 * k + s)
            counts[k, s] = major_cluster_count(x)
    return counts


def hk_and_dw_consensus():
    hk_cons = np.empty(len(HK_EPS))
    dw_cons = np.empty(len(HK_EPS))
    hk_mean = np.empty(len(HK_EPS))
    for k, eps in enumerate(HK_EPS):
        hk = [major_cluster_count(hegselmann_krause(N_AGENTS, eps, rng=5000 + 100 * k + s)[0])
              for s in range(HK_SEEDS)]
        dw = [major_cluster_count(deffuant(N_AGENTS, eps, rng=9000 + 100 * k + s)[0])
              for s in range(HK_SEEDS)]
        hk_cons[k] = np.mean(np.array(hk) == 1)
        dw_cons[k] = np.mean(np.array(dw) == 1)
        hk_mean[k] = np.mean(hk)
    return hk_cons, dw_cons, hk_mean


MOCK_CONDITIONS = [
    # (label, mock rule, society condition)
    ("bounded-confidence rule (eps = 0.2)", "dw", "baseline"),
    ("sycophantic rule, every pair meets", "sycophant", "baseline"),
    ("sycophantic rule, pairs > 0.2 apart never meet", "sycophant", "filtered"),
    ("stubborn rule (never moves)", "stubborn", "baseline"),
]


def mock_harness():
    out = {}
    for label, rule, condition in MOCK_CONDITIONS:
        traj = np.empty((MOCK_SEEDS, MOCK_ROUNDS + 1))
        final_clusters = []
        for s in range(MOCK_SEEDS):
            r = run_society(MockBackend(rule=rule, eps=MOCK_EPS, seed=s), N=MOCK_N,
                            rounds=MOCK_ROUNDS, condition=condition, eps=MOCK_EPS, rng=s)
            traj[s] = [dispersion(row / 100) for row in r.ratings]
            final_clusters.append(major_cluster_count(r.opinions01))
        out[label] = {
            "rule": rule,
            "condition": condition,
            "dispersion_by_round_mean": traj.mean(axis=0).round(4).tolist(),
            "final_dispersion_mean": round(float(traj[:, -1].mean()), 4),
            "final_dispersion_min": round(float(traj[:, -1].min()), 4),
            "final_dispersion_max": round(float(traj[:, -1].max()), 4),
            "final_major_clusters_mean": round(float(np.mean(final_clusters)), 2),
        }
    return out


def main():
    OUT.mkdir(exist_ok=True)
    print("1/3 DW sweep ...")
    dw_counts = dw_sweep()
    print("2/3 HK vs DW consensus ...")
    hk_cons, dw_cons, hk_mean = hk_and_dw_consensus()
    print("3/3 mock-agent harness ...")
    mock = mock_harness()

    predicted = np.maximum(1, np.floor(1 / (2 * DW_EPS))).astype(int)
    dw_mean = dw_counts.mean(axis=1)
    modal = np.array([np.bincount(row).argmax() for row in dw_counts])

    def first_eps_at(cons, level):
        idx = np.flatnonzero(cons >= level)
        return float(HK_EPS[idx[0]]) if len(idx) else None

    results = {
        "settings": {
            "agents": N_AGENTS,
            "dw": {"seeds_per_eps": DW_SEEDS, "eps_grid": DW_EPS.tolist(), "mu": 0.5},
            "hk_vs_dw": {"seeds_per_eps": HK_SEEDS, "eps_grid": HK_EPS.tolist()},
            "mock_harness": {"agents": MOCK_N, "rounds": MOCK_ROUNDS,
                             "seeds": MOCK_SEEDS, "eps": MOCK_EPS},
            "cluster_rule": "major cluster = gap-separated group holding >= 5% of agents",
        },
        "dw": {
            "eps": DW_EPS.tolist(),
            "mean_major_clusters": dw_mean.round(3).tolist(),
            "modal_major_clusters": modal.tolist(),
            "predicted_floor_1_over_2eps": predicted.tolist(),
            "modal_matches_prediction": int(np.sum(modal == predicted)),
            "grid_points": len(DW_EPS),
        },
        "hk_vs_dw": {
            "eps": HK_EPS.tolist(),
            "hk_consensus_share": hk_cons.round(3).tolist(),
            "dw_consensus_share": dw_cons.round(3).tolist(),
            "hk_mean_major_clusters": hk_mean.round(3).tolist(),
            "hk_first_eps_consensus_ge_50pct": first_eps_at(hk_cons, 0.5),
            "hk_first_eps_consensus_ge_99pct": first_eps_at(hk_cons, 0.99),
            "dw_first_eps_consensus_ge_50pct": first_eps_at(dw_cons, 0.5),
            "dw_first_eps_consensus_ge_99pct": first_eps_at(dw_cons, 0.99),
        },
        "mock_harness": mock,
        "uniform_start_dispersion": round(float(UNIFORM_STD), 4),
        "provenance": "Classical simulations and deterministic mock agents only. "
                      "No language-model output is included.",
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # Chart 1: DW cluster count vs eps.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    lo, hi = np.percentile(dw_counts, [10, 90], axis=1)
    ax.fill_between(DW_EPS, lo, hi, color=BLUE, alpha=0.15, lw=0,
                    label="10th to 90th percentile over seeds")
    ax.plot(DW_EPS, dw_mean, "o-", color=BLUE, ms=6,
            label=f"simulated mean ({DW_SEEDS} seeds per point)")
    fine = np.linspace(DW_EPS[0], DW_EPS[-1], 400)
    ax.step(fine, np.maximum(1, np.floor(1 / (2 * fine))), where="post", color=INK,
            lw=1.2, ls="--", label="prediction: floor(1 / 2eps)")
    ax.set(xlabel="confidence bound eps (agents ignore views further apart than this)",
           ylabel="opinion clusters at the end",
           title=f"Deffuant-Weisbuch: tolerance sets the number of camps ({N_AGENTS} agents)")
    ax.legend(loc="upper right")
    save(fig, "dw_cluster_count.svg")

    # Chart 2: consensus share, HK vs DW.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(HK_EPS, hk_cons * 100, "-", color=BLUE, marker="o", ms=4,
            label="Hegselmann-Krause (everyone averages all close views)")
    ax.plot(HK_EPS, dw_cons * 100, "-", color=ORANGE, marker="s", ms=4,
            label="Deffuant-Weisbuch (one partner at a time)")
    ax.set(xlabel="confidence bound eps", ylabel="runs ending with one major cluster (%)",
           ylim=(-3, 103),
           title=f"Same tolerance, different protocol ({HK_SEEDS} seeds per point)")
    ax.legend(loc="upper left")
    save(fig, "hk_vs_dw_consensus.svg")

    # Chart 3: mock-agent harness dispersion trajectories.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colours = [BLUE, ORANGE, AQUA, MUTED]
    styles = ["-", "-", "-", "--"]
    rounds = np.arange(MOCK_ROUNDS + 1)
    for (label, _, _), c, ls in zip(MOCK_CONDITIONS, colours, styles):
        ax.plot(rounds, mock[label]["dispersion_by_round_mean"], ls, color=c, label=label)
    ax.set(xlabel="conversation round", ylabel="opinion spread (std, 0-1 scale)",
           ylim=(0, 0.32),
           title=f"Harness check with MOCK agents, not language models ({MOCK_SEEDS} seeds)")
    ax.legend(loc="center right", fontsize=9)
    save(fig, "mock_harness_dispersion.svg")

    print(json.dumps({k: results[k] for k in ("dw", "hk_vs_dw")}, indent=1)[:1500])
    for label, m in mock.items():
        print(f"  {label}: final spread {m['final_dispersion_mean']:.3f} "
              f"(range {m['final_dispersion_min']:.3f}-{m['final_dispersion_max']:.3f}), "
              f"clusters {m['final_major_clusters_mean']}")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
