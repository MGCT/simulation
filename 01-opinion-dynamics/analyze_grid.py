"""Look at what the Phase 3 grid actually did -- distributions, not summaries.

Loads the newest results/grid_*.json and produces:
  - dispersion trajectories per condition (are runs at equilibrium?)
  - final opinion strip plot per condition (WHERE did agents end up? are the
    "2 clusters" in the bias condition polarized extremes or nearby lumps?)
and prints representative final statements per condition.

Run: uv run python -u analyze_grid.py [path/to/grid.json]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import UNIFORM_STD

FIG_DIR = Path(__file__).parent / "figures"
RES_DIR = Path(__file__).parent / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
if len(sys.argv) > 1:
    path = Path(sys.argv[1])
else:
    candidates = sorted(RES_DIR.glob("grid_*.json"))
    if not candidates:
        raise SystemExit(
            "No grid result found. Pass a result path or run run_grid_llm.py first."
        )
    path = candidates[-1]
data = json.loads(path.read_text())
meta = data["meta"]
runs = data["runs"]
order_key = ["baseline", "bias", "filtered"]
conditions = sorted({r["condition"] for r in runs}, key=order_key.index)
colors = {"baseline": "tab:blue", "bias": "tab:red", "filtered": "tab:green"}
print(f"Loaded {path.name}: {meta['model']} N={meta['N']} rounds={meta['rounds']} "
      f"seeds={meta['seeds']}")

# --- Figure 1: dispersion trajectories ---
fig, ax = plt.subplots(figsize=(8, 5))
for c in conditions:
    trajs = np.array([r["dispersion_trajectory"] for r in runs if r["condition"] == c])
    x = np.arange(trajs.shape[1])
    for row in trajs:
        ax.plot(x, row, color=colors[c], alpha=0.3, lw=1)
    ax.plot(x, trajs.mean(0), color=colors[c], lw=2.5, label=f"{c} (mean of {len(trajs)})")
ax.axhline(UNIFORM_STD, color="gray", ls="--", lw=1)
ax.text(0.2, UNIFORM_STD + 0.004, "uniform / nothing happened", fontsize=8, color="gray")
if "classical_matched" in data:
    ax.axhline(data["classical_matched"]["dw_matched"], color="k", ls=":", lw=1.2)
    ax.text(0.2, data["classical_matched"]["dw_matched"] + 0.004,
            f"classical DW @ {meta['rounds']} rounds", fontsize=8)
ax.set(xlabel="round", ylabel="dispersion (std of opinions)",
       title=f"Phase 3: opinion spread over time ({meta['model']}, N={meta['N']})")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "llm_trajectories.png", dpi=150)

# --- Figure 2: final opinion strip plot ---
fig, ax = plt.subplots(figsize=(8, 4.6))
for row, c in enumerate(conditions):
    finals = np.concatenate([r["final_opinions01"] for r in runs if r["condition"] == c])
    jitter = row + np.random.default_rng(0).uniform(-0.18, 0.18, len(finals))
    ax.scatter(finals, jitter, s=14, alpha=0.4, color=colors[c])
ax.set_yticks(range(len(conditions)))
ax.set_yticklabels(conditions)
ax.set(xlabel="final opinion (0=against, 1=for four-day week)",
       title=f"Phase 3: where agents ended up ({meta['model']}, all seeds pooled)",
       xlim=(-0.02, 1.02))
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(FIG_DIR / "llm_final_distribution.png", dpi=150)

# --- What are the bias agents actually saying? ---
for c in conditions:
    print(f"\n=== {c}: sample final statements ===")
    r = next(r for r in runs if r["condition"] == c)
    finals = np.array(r["final_opinions01"])
    order = np.argsort(finals)
    for idx in [order[0], order[len(order) // 2], order[-1]]:
        print(f"  [{finals[idx] * 100:.0f}/100] {r['final_statements'][idx][:150]}")

print(f"\nFigures: llm_trajectories.png, llm_final_distribution.png")
