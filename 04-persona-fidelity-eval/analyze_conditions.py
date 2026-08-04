"""Compare every synthetic run in results/ against the real extract on the
distortion metrics; aggregate over seeds; print the table and draw the
k-sweep money chart (with min-max seed bars for the main model).

    uv run python analyze_conditions.py

Comparison is restricted to each run's TARGET responses (the parquet only
contains target items per respondent) and the real table is subset to the
same respondents. `affirm` is the direction-keyed marginal shift over the
16 keyed items (positive = leans toward the trusting/approving/affirmative
pole); `shift` is the raw unkeyed mean shift kept for continuity.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

import data_gss
from metrics import affirmation_shift, distortion_report

RESULTS = Path(__file__).parent / "results"
FIGS = Path(__file__).parent / "figures"
PAT = re.compile(
    r"synthetic_L(\d+)_k(\d+)_(api|mock)_([a-z0-9.\-]+)_n(\d+|all)_s(\d+)(?:_([a-z0-9]+))?$")


def main():
    real = data_gss.load().set_index("rid", drop=False)
    meta = data_gss.item_meta(real)
    affirm_key = {r.item_id: int(r.affirm_high) for r in meta.itertuples()
                  if pd.notna(r.affirm_high)}
    rows = []
    for p in sorted(RESULTS.glob("synthetic_*.parquet")):
        mt = PAT.match(p.stem)
        if not mt:
            print(f"skipping unrecognized file name: {p.name}")
            continue
        level, k, backend, model, n_label, seed, suffix = mt.groups()
        syn = pd.read_parquet(p)
        items = [c for c in data_gss.items(real) if c in syn.columns]
        sub = real.loc[real["rid"].isin(syn["rid"]), :]
        r = distortion_report(sub, syn, items, data_gss.DEMOGRAPHIC_COLUMNS)
        rows.append({"model": model, "n": n_label, "w": suffix or "v1",
                     "level": int(level), "k": int(k), "seed": int(seed),
                     "affirm": affirmation_shift(
                         sub, syn, {c: v for c, v in affirm_key.items() if c in items}),
                     "shift": r["mean_shift"], "w1": r["mean_wasserstein"],
                     "floor": r["mean_floor"], "slope": r["structure_slope"],
                     "pc1": r["pc1_congruence"], "sign_agree": r["sign_agreement"]})
    if not rows:
        print("no synthetic runs in results/ yet")
        return
    per_run = pd.DataFrame(rows).sort_values(["model", "n", "w", "level", "k", "seed"])
    metrics_cols = ["affirm", "shift", "w1", "floor", "slope", "pc1", "sign_agree"]
    agg = (per_run.groupby(["model", "n", "w", "level", "k"])
           .agg(seeds=("seed", "size"),
                **{c: (c, "mean") for c in metrics_cols})
           .reset_index())
    print("== per-cell means over seeds")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n== per-run detail")
    print(per_run.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    main_cell = per_run[(per_run["model"] == "qwen2.5-7b") & (per_run["n"] == "300")
                        & (per_run["w"] == "v1")]
    if len(main_cell) >= 2:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        FIGS.mkdir(exist_ok=True)
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
        panels = [("affirm", "affirmation shift (keyed)", 0.0),
                  ("w1", "distribution W1", None),
                  ("slope", "structure slope", 1.0),
                  ("pc1", "PC1 congruence", None)]
        for ax, (col, title, ref) in zip(axes, panels):
            for lv, g in main_cell.groupby("level"):
                gg = g.groupby("k")[col].agg(["mean", "min", "max"]).reset_index()
                style = {1: ":^", 2: "-o", 3: "--s"}[lv]
                ax.errorbar(gg["k"], gg["mean"],
                            yerr=[gg["mean"] - gg["min"], gg["max"] - gg["mean"]],
                            fmt=style, capsize=3, label=f"level {lv}")
            if ref is not None:
                ax.axhline(ref, color="gray", lw=0.8, ls=":")
            if col == "w1":
                ax.axhline(main_cell["floor"].mean(), color="gray", lw=0.8,
                           ls=":", label="noise floor")
            ax.set_xlabel("conditioning depth k")
            ax.set_title(title)
            ax.legend(fontsize=8)
        fig.tight_layout()
        out = FIGS / "conditioning_sweep.png"
        fig.savefig(out, dpi=150)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
