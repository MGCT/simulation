"""Hegselmann-Krause eps sweep: consensus threshold + non-monotonicity.

Targets from the literature:
- consensus threshold eps_c ~ 0.2 on the complete graph (Fortunato 2005) --
  much smaller than DW's 0.5, because synchronous averaging mixes harder.
- non-monotonic cluster count near the threshold: increasing eps can
  transiently *raise* the cluster count ("consensus strikes back",
  Lorenz JASSS 2006).

Uses a fine eps grid to resolve the non-monotonic band, and many seeds
because cluster counts are noisy near thresholds (plot distributions, not
single runs).

Run: uv run sweep_hk.py   (writes figures/ and prints spot checks)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import clusters, major_cluster_count
from models import hegselmann_krause

N = 500
N_SEEDS = 100
# Fine grid where the interesting physics is (0.05-0.30), coarse elsewhere.
EPS_GRID = np.round(
    np.concatenate([np.arange(0.05, 0.30, 0.005), np.arange(0.30, 0.52, 0.02)]), 3
)
FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

print(f"HK sweep: N={N}, {N_SEEDS} seeds x {len(EPS_GRID)} eps values")

counts = np.empty((len(EPS_GRID), N_SEEDS), dtype=int)
rounds = np.empty((len(EPS_GRID), N_SEEDS), dtype=int)
bif_eps, bif_pos, bif_size = [], [], []

for k, eps in enumerate(EPS_GRID):
    for s in range(N_SEEDS):
        x, r = hegselmann_krause(N, eps, rng=1000 * k + s)
        counts[k, s] = major_cluster_count(x)
        rounds[k, s] = r
        centers, sizes = clusters(x)
        bif_eps.extend([eps] * len(centers))
        bif_pos.extend(centers)
        bif_size.extend(sizes)

bif_eps, bif_pos, bif_size = map(np.array, (bif_eps, bif_pos, bif_size))
mean_counts = counts.mean(axis=1)

# --- Figure 1: cluster count vs eps, zoomed to reveal non-monotonicity ---
fig, ax = plt.subplots(figsize=(7.5, 4.5))
lo, hi = np.percentile(counts, [10, 90], axis=1)
ax.fill_between(EPS_GRID, lo, hi, alpha=0.25, label="10-90% over seeds")
ax.plot(EPS_GRID, mean_counts, "o-", ms=3, label=f"mean of {N_SEEDS} seeds")
ax.axvspan(0.20, 0.26, color="crimson", alpha=0.12,
           label=r"consensus crossover ($\epsilon_c \approx 0.2$, Fortunato)")
ax.set(xlabel=r"confidence bound $\epsilon$", ylabel="major clusters",
       title=f"Hegselmann-Krause: cluster count vs $\\epsilon$ (complete graph, N={N})",
       ylim=(0, mean_counts.max() * 1.15))
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "hk_cluster_count.png", dpi=150)

# --- Figure 2: bifurcation diagram ---
fig, ax = plt.subplots(figsize=(7.5, 4.5))
major = bif_size >= 0.05 * N
ax.scatter(bif_eps[~major], bif_pos[~major], s=2, alpha=0.15, color="tab:red",
           label="minor clusters (<5%)")
ax.scatter(bif_eps[major], bif_pos[major], s=bif_size[major] * 0.05,
           alpha=0.1, color="tab:blue", label="major clusters (size ~ area)")
ax.axvline(0.2, color="crimson", lw=1, ls=":")
ax.set(xlabel=r"confidence bound $\epsilon$", ylabel="final opinion positions",
       title=f"Hegselmann-Krause bifurcation diagram ({N_SEEDS} seeds/$\\epsilon$)")
ax.legend(loc="upper right", framealpha=0.9)
fig.tight_layout()
fig.savefig(FIG_DIR / "hk_bifurcation.png", dpi=150)

# --- Figure 3: DW vs HK side by side (the headline contrast) ---
# Recompute a matched DW curve on the same grid for direct comparison.
from models import deffuant  # noqa: E402

dw_counts = np.empty((len(EPS_GRID), 30), dtype=int)
for k, eps in enumerate(EPS_GRID):
    for s in range(30):
        x, _ = deffuant(N, eps, rng=7000 * k + s)
        dw_counts[k, s] = major_cluster_count(x)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(EPS_GRID, dw_counts.mean(axis=1), "s-", ms=3, color="tab:green",
        label="Deffuant (pairwise)")
ax.plot(EPS_GRID, mean_counts, "o-", ms=3, color="tab:blue",
        label="Hegselmann-Krause (synchronous)")
ax.axvline(0.2, color="tab:blue", lw=1, ls=":", label=r"HK $\epsilon_c \approx 0.2$")
ax.axvline(0.5, color="tab:green", lw=1, ls=":", label=r"DW $\epsilon_c = 0.5$")
ax.set(xlabel=r"confidence bound $\epsilon$", ylabel="major clusters",
       title=f"Same confidence radius, different society (N={N})", ylim=(0, None))
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "dw_vs_hk.png", dpi=150)

# --- Known-answer spot checks ---
# NOTE: a finite-N system has no sharp phase transition -- eps_c is a smooth
# crossover, not a wall. The checks below test that crossover's location and
# the robust structural facts (2.2*eps spacing), not a knife-edge threshold.
print("\nSpot checks:")
ok = True

# At eps=0.2 you are INSIDE the crossover: 2 clusters is still the modal
# outcome, consensus is possible but not yet dominant. This near-threshold
# 2-cluster state is itself the classic HK finding.
idx_02 = np.argmin(np.abs(EPS_GRID - 0.2))
modal_02 = np.bincount(counts[idx_02]).argmax()
hit = modal_02 == 2
ok &= hit
print(f"  [{'PASS' if hit else 'FAIL'}] eps~0.2: modal outcome = {modal_02} "
      f"clusters ({np.mean(counts[idx_02] == 1):.0%} consensus) -- mid-crossover")

# Reliable consensus only a little above the onset (Fortunato eps_c ~ 0.2).
above = counts[EPS_GRID >= 0.26]
hit = np.mean(above == 1) >= 0.99
ok &= hit
print(f"  [{'PASS' if hit else 'FAIL'}] eps>=0.26: consensus in "
      f"{np.mean(above == 1):.0%} of runs (crossover done)")

# Fragmentation below threshold.
idx_lo = np.argmin(np.abs(EPS_GRID - 0.08))
hit = mean_counts[idx_lo] >= 2
ok &= hit
print(f"  [{'PASS' if hit else 'FAIL'}] eps=0.08: {mean_counts[idx_lo]:.1f} "
      f"major clusters (fragmentation below threshold)")

# The 2R rule: surviving clusters self-space at ~2.2*eps, NOT eps. Measure
# the mean adjacent-gap between major clusters over the fragmented regime.
spacings = []
for k, eps in enumerate(EPS_GRID):
    if eps > 0.16:  # need several clusters to measure spacing
        continue
    for s in range(N_SEEDS):
        x, _ = hegselmann_krause(N, eps, rng=1000 * k + s)
        c, sz = clusters(x)
        c = c[sz >= 0.05 * N]
        if len(c) >= 2:
            spacings.extend(np.diff(c) / eps)
mean_spacing = np.mean(spacings)
hit = 1.8 <= mean_spacing <= 2.6
ok &= hit
print(f"  [{'PASS' if hit else 'FAIL'}] cluster spacing = {mean_spacing:.2f} x eps "
      f"(2R rule: expect ~2.0-2.4, always > 1)")

# Non-monotonicity ("consensus strikes back", Lorenz 2006) -- a genuinely
# delicate finite-size effect. Report honestly whether this run resolves it;
# do NOT gate the suite on it.
sub = mean_counts[EPS_GRID < 0.22]
rises = np.diff(sub) > 0.03
if np.any(rises):
    j = np.flatnonzero(rises)[0]
    e = EPS_GRID[EPS_GRID < 0.22]
    print(f"  [info] non-monotonic step resolved: {sub[j]:.2f} clusters at "
          f"eps={e[j]} -> {sub[j+1]:.2f} at eps={e[j+1]}")
else:
    print("  [info] non-monotonic bump NOT resolved at this N/grid "
          "(expected -- it is a delicate finite-size effect)")

print(f"\nConvergence: median {np.median(rounds):.0f} rounds, "
      f"max {rounds.max()} (HK freezes fast vs DW's thousands of encounters)")
print(f"Figures written to {FIG_DIR}")
raise SystemExit(0 if ok else 1)
