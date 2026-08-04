"""Deffuant-Weisbuch eps sweep: the two signature figures + known-answer checks.

Targets from the literature:
- major-cluster count ~ floor(1 / (2 * eps))   (Deffuant et al. 2000)
- consensus for eps > 0.5                       (Fortunato 2004, universal)
- small extremist "wing" clusters at intermediate eps, visible in the
  bifurcation diagram of final opinion positions vs eps

Run: uv run sweep_dw.py   (writes figures/ and prints spot checks)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import clusters, major_cluster_count
from models import deffuant

N = 500
N_SEEDS = 50
EPS_GRID = np.round(np.arange(0.02, 0.62, 0.02), 2)
FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

print(f"DW sweep: N={N}, {N_SEEDS} seeds x {len(EPS_GRID)} eps values")

counts = np.empty((len(EPS_GRID), N_SEEDS), dtype=int)
# Bifurcation data: (eps, cluster center, cluster size) across all seeds.
bif_eps, bif_pos, bif_size = [], [], []

for k, eps in enumerate(EPS_GRID):
    for s in range(N_SEEDS):
        x, _ = deffuant(N, eps, mu=0.5, rng=1000 * k + s)
        counts[k, s] = major_cluster_count(x)
        centers, sizes = clusters(x)
        bif_eps.extend([eps] * len(centers))
        bif_pos.extend(centers)
        bif_size.extend(sizes)
    print(f"  eps={eps:.2f}: major clusters mean {counts[k].mean():.2f} "
          f"(predicted {max(1, int(1 / (2 * eps)))})")

bif_eps, bif_pos, bif_size = map(np.array, (bif_eps, bif_pos, bif_size))

# --- Figure 1: cluster count vs eps, with the 1/(2 eps) prediction ---
fig, ax = plt.subplots(figsize=(7, 4.5))
mean = counts.mean(axis=1)
lo, hi = np.percentile(counts, [10, 90], axis=1)
ax.fill_between(EPS_GRID, lo, hi, alpha=0.25, label="10-90% over seeds")
ax.plot(EPS_GRID, mean, "o-", ms=4, label=f"mean of {N_SEEDS} seeds")
eps_fine = np.linspace(EPS_GRID[0], EPS_GRID[-1], 400)
ax.step(eps_fine, np.maximum(1, np.floor(1 / (2 * eps_fine))), "k--",
        lw=1, label=r"$\lfloor 1/(2\epsilon) \rfloor$ prediction")
ax.axvline(0.5, color="gray", lw=0.8, ls=":", label=r"$\epsilon_c = 0.5$")
ax.set(xlabel=r"confidence bound $\epsilon$", ylabel="major clusters",
       title=f"Deffuant-Weisbuch: cluster count vs $\\epsilon$ (N={N})",
       ylim=(0, 12))
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "dw_cluster_count.png", dpi=150)

# --- Figure 2: bifurcation diagram of final cluster positions ---
fig, ax = plt.subplots(figsize=(7, 4.5))
major = bif_size >= 0.05 * N
ax.scatter(bif_eps[~major], bif_pos[~major], s=2, alpha=0.15, color="tab:red",
           label="wing clusters (<5% of agents)")
ax.scatter(bif_eps[major], bif_pos[major], s=bif_size[major] * 0.06,
           alpha=0.1, color="tab:blue", label="major clusters (size ~ area)")
ax.axvline(0.5, color="gray", lw=0.8, ls=":")
ax.set(xlabel=r"confidence bound $\epsilon$", ylabel="final opinion positions",
       title=f"Deffuant-Weisbuch bifurcation diagram ({N_SEEDS} seeds/$\\epsilon$)")
ax.legend(loc="upper right", framealpha=0.9)
fig.tight_layout()
fig.savefig(FIG_DIR / "dw_bifurcation.png", dpi=150)

# --- Known-answer spot checks ---
print("\nSpot checks:")
ok = True
for eps, want in [(0.50, {1}), (0.20, {2}), (0.10, {4, 5, 6})]:
    got = np.bincount(counts[np.flatnonzero(EPS_GRID == eps)[0]]).argmax()
    hit = got in want
    ok &= hit
    print(f"  [{'PASS' if hit else 'FAIL'}] eps={eps}: modal cluster count "
          f"{got}, expected in {sorted(want)}")
above = counts[EPS_GRID > 0.5]
hit = np.all(above == 1)
ok &= hit
print(f"  [{'PASS' if hit else 'FAIL'}] eps > 0.5: consensus in "
      f"{np.mean(above == 1):.0%} of runs")
print(f"\nFigures written to {FIG_DIR}")
raise SystemExit(0 if ok else 1)
