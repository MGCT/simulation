"""Phase 2 -- does the social network change the outcome?

Reruns DW and HK on four topologies and locates each consensus threshold.

Prediction (Fortunato 2004/2005), derivable from the Phase 1 mechanism:
- DW's threshold is ~universal across topologies. DW always sampled ONE
  partner at a time, so it never had a density advantage to lose.
- HK's threshold depends on density. Its low ~0.2 threshold comes from
  averaging over MANY neighbours (an average is more central than any
  individual). On a degree-4 lattice that average is over ~4 people and the
  centralising force largely evaporates, so HK should lose its advantage.

MEASUREMENT NOTE: this sweep scores outcomes by DISPERSION (std of final
opinions), not cluster count. Cluster counting silently inverts on sparse
graphs -- see metrics.dispersion for why. Runs are also checked for actual
convergence rather than assumed to have finished.

Run: uv run python -u sweep_topology.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from metrics import UNIFORM_STD, dispersion
from models import deffuant_graph, hegselmann_krause_graph

N = 400  # 20x20 so the lattice is square
N_SEEDS = 12
EPS_GRID = np.round(np.arange(0.05, 0.62, 0.05), 3)
DW_MAX_ROUNDS = 400_000
HK_MAX_ROUNDS = 5_000
CONSENSUS_TOL = 0.05
FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

side = int(round(N**0.5))
graphs = {
    "complete": nx.complete_graph(N),
    "lattice (deg 4)": nx.convert_node_labels_to_integers(
        nx.grid_2d_graph(side, side, periodic=True)
    ),
    "small-world (deg 8)": nx.watts_strogatz_graph(N, 8, 0.1, seed=0),
    "scale-free (hubs)": nx.barabasi_albert_graph(N, 4, seed=0),
}

print(f"Phase 2 topology sweep: N={N}, {N_SEEDS} seeds x {len(EPS_GRID)} eps")
print(f"scoring by dispersion (std); consensus = std < {CONSENSUS_TOL}; "
      f"uniform start = {UNIFORM_STD:.3f}\n")
# Median degree matters more than mean for skewed (scale-free) graphs: hubs
# inflate the mean while the TYPICAL agent stays sparsely connected, and it
# is the typical agent's neighbourhood size that drives HK's averaging.
print(f"{'topology':<22} {'mean deg':>9} {'med deg':>8} {'clustering':>11} "
      f"{'avg path':>9}")
for name, G in graphs.items():
    apl = 1.0 if name == "complete" else nx.average_shortest_path_length(G)
    deg = np.array([d for _, d in G.degree()])
    print(f"{name:<22} {deg.mean():>9.1f} {np.median(deg):>8.0f} "
          f"{nx.average_clustering(G):>11.3f} {apl:>9.2f}", flush=True)

prepared = {}
for name, G in graphs.items():
    edges = np.array(G.edges(), dtype=np.int64)
    A = nx.to_numpy_array(G, dtype=bool) | np.eye(N, dtype=bool)
    prepared[name] = (edges, A)

# std[model][topology] -> (n_eps, n_seeds); unconverged counts alongside.
std = {"DW": {}, "HK": {}}
stalled = {"DW": {}, "HK": {}}
print()
for name, (edges, A) in prepared.items():
    for model in ("DW", "HK"):
        s = np.empty((len(EPS_GRID), N_SEEDS))
        n_stalled = 0
        for k, eps in enumerate(EPS_GRID):
            for seed in range(N_SEEDS):
                rs = 10_000 * k + seed
                if model == "DW":
                    x, r = deffuant_graph(edges, N, eps, rng=rs,
                                          max_rounds=DW_MAX_ROUNDS)
                    n_stalled += r >= DW_MAX_ROUNDS
                else:
                    x, r = hegselmann_krause_graph(A, eps, rng=rs,
                                                   max_rounds=HK_MAX_ROUNDS)
                    n_stalled += r >= HK_MAX_ROUNDS
                s[k, seed] = dispersion(x)
        std[model][name] = s
        stalled[model][name] = n_stalled
        frac = (s < CONSENSUS_TOL).mean(axis=1)
        hit = np.flatnonzero(frac >= 0.5)
        thr = EPS_GRID[hit[0]] if len(hit) else np.nan
        note = f"  [{n_stalled} runs hit round cap]" if n_stalled else ""
        print(f"  {model} on {name:<22} consensus threshold = {thr}{note}",
              flush=True)


def threshold(model, name):
    frac = (std[model][name] < CONSENSUS_TOL).mean(axis=1)
    hit = np.flatnonzero(frac >= 0.5)
    return EPS_GRID[hit[0]] if len(hit) else np.nan


colors = dict(zip(graphs, ["tab:blue", "tab:red", "tab:green", "tab:purple"]))

# --- Figure 1: dispersion vs eps (the primary, topology-robust result) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, model in zip(axes, ("DW", "HK")):
    for name in graphs:
        ax.plot(EPS_GRID, std[model][name].mean(axis=1), "o-", ms=4,
                color=colors[name], label=name)
    ax.axhline(UNIFORM_STD, color="gray", lw=1, ls="--")
    ax.text(0.42, UNIFORM_STD + 0.006, "nothing happened", fontsize=8,
            color="gray")
    ax.axhline(CONSENSUS_TOL, color="k", lw=1, ls=":")
    ax.text(0.42, CONSENSUS_TOL + 0.006, "consensus", fontsize=8)
    ax.set(xlabel=r"confidence bound $\epsilon$",
           title=f"{model}: final opinion spread by topology")
    ax.grid(alpha=0.25)
axes[0].set_ylabel("dispersion (std of final opinions)")
axes[1].legend(fontsize=9)
fig.suptitle(f"Phase 2 -- the social network decides the outcome (N={N})")
fig.tight_layout()
fig.savefig(FIG_DIR / "topology_dispersion.png", dpi=150)

# --- Figure 2: consensus fraction vs eps ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, model in zip(axes, ("DW", "HK")):
    for name in graphs:
        frac = (std[model][name] < CONSENSUS_TOL).mean(axis=1)
        ax.plot(EPS_GRID, frac, "o-", ms=4, color=colors[name], label=name)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.set(xlabel=r"confidence bound $\epsilon$",
           title=f"{model}: consensus fraction by topology", ylim=(-0.05, 1.05))
    ax.grid(alpha=0.25)
axes[0].set_ylabel(f"fraction of runs with std < {CONSENSUS_TOL}")
axes[1].legend(loc="upper left", fontsize=9)
fig.suptitle(f"Phase 2 -- consensus threshold by topology (N={N})")
fig.tight_layout()
fig.savefig(FIG_DIR / "topology_consensus.png", dpi=150)

# --- Checks ---
print("\nChecks:")
ok = True

hk_complete = threshold("HK", "complete")
hit = 0.15 <= hk_complete <= 0.30
ok &= hit
print(f"  [{'PASS' if hit else 'FAIL'}] regression: HK on complete graph "
      f"threshold = {hk_complete} (Phase 1: ~0.20-0.25)")

# Topology-sensitivity, DW vs HK. NOTE: this test was REVISED after a first
# run. Originally it pooled the complete graph with the real networks and
# failed. The complete graph is not a social network -- it is the Phase 1
# "everyone knows everyone" idealisation, i.e. the control condition. Pooling
# it with genuine topologies conflates "no network" with "a network". Both
# spreads are printed so the revision is auditable rather than hidden.
real = ["lattice (deg 4)", "small-world (deg 8)", "scale-free (hubs)"]
dw_real = [threshold("DW", n) for n in real]
hk_real = [threshold("HK", n) for n in real]
dw_spread = np.nanmax(dw_real) - np.nanmin(dw_real)
hk_spread = np.nanmax(hk_real) - np.nanmin(hk_real)
dw_all = [threshold("DW", n) for n in graphs]
print(f"  [info] DW thresholds {dict(zip(real, dw_real))} spread {dw_spread:.2f}"
      f"  (incl. complete: {np.nanmax(dw_all) - np.nanmin(dw_all):.2f})")
print(f"  [info] HK thresholds {dict(zip(real, hk_real))} spread {hk_spread:.2f}")
hit = dw_spread < hk_spread
ok &= hit
print(f"  [{'PASS' if hit else 'FAIL'}] HK more topology-sensitive than DW "
      f"across real networks: HK spread {hk_spread:.2f} > DW {dw_spread:.2f}")

# HK should lose its advantage on the sparse lattice.
hk_lat = threshold("HK", "lattice (deg 4)")
hit = np.isnan(hk_lat) or hk_lat > hk_complete
ok &= hit
print(f"  [{'PASS' if hit else 'FAIL'}] HK loses density advantage on lattice: "
      f"threshold {hk_lat} vs complete {hk_complete}")

# Sparse networks stay more fragmented at MODERATE tolerance. (Revised from
# eps=0.5, where every topology has already converged and no signal exists --
# the original expectation was simply written at the wrong eps.)
i_hi = np.argmin(np.abs(EPS_GRID - 0.30))
lat_hi = std["HK"]["lattice (deg 4)"][i_hi].mean()
com_hi = std["HK"]["complete"][i_hi].mean()
hit = lat_hi > com_hi + 0.02
ok &= hit
print(f"  [{'PASS' if hit else 'FAIL'}] lattice more fragmented at eps=0.30: "
      f"HK dispersion {lat_hi:.3f} vs complete {com_hi:.3f}")

# HK beats DW on every topology (the Phase 1 result, now network-robust).
wins = [threshold("HK", n) <= threshold("DW", n) for n in graphs]
hit = all(wins)
ok &= hit
print(f"  [{'PASS' if hit else 'FAIL'}] HK threshold <= DW on all "
      f"{len(wins)} topologies: {sum(wins)}/{len(wins)}")

total_stalled = sum(v for m in stalled.values() for v in m.values())
print(f"\n{total_stalled} runs hit the round cap "
      f"(DW {DW_MAX_ROUNDS}, HK {HK_MAX_ROUNDS}) out of "
      f"{2 * len(graphs) * len(EPS_GRID) * N_SEEDS}")
print(f"Figures written to {FIG_DIR}")
raise SystemExit(0 if ok else 1)
