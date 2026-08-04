"""Analyse a multi-model opinion-dynamics experiment.

Outputs a CSV summary, paired model contrasts, a Markdown report, and three
figures. Inferences use whole societies as observations; the agent updates are
used only for the descriptive empirical update curves.

Usage:
  uv run python -u analyze_model_comparison.py results/model_comparison_....json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
METRICS = [
    "final_dispersion", "final_pairwise_disagreement", "dispersion_auc",
    "final_cluster_count", "largest_cluster_share", "final_mean", "mean_shift",
]


def ci_mean(values, rng, reps=4000):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    mean = float(values.mean())
    if len(values) == 1:
        return mean, mean, mean
    indices = rng.integers(0, len(values), size=(reps, len(values)))
    boot = values[indices].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return mean, float(low), float(high)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def paired_differences(runs, models, rng):
    baseline = [r for r in runs if r["condition"] == "baseline"]
    lookup = {(r["model"], r["topic"], r["direction"], r["seed"]): r
              for r in baseline}
    rows = []
    for a, b in combinations(models, 2):
        blocks = sorted(set((r["topic"], r["direction"], r["seed"])
                            for r in baseline if r["model"] == a))
        diffs = []
        for block in blocks:
            ra, rb = lookup.get((a, *block)), lookup.get((b, *block))
            if ra and rb:
                diffs.append(ra["final_dispersion"] - rb["final_dispersion"])
        mean, low, high = ci_mean(diffs, rng)
        rows.append({
            "model_a": a, "model_b": b, "paired_blocks": len(diffs),
            "dispersion_difference_a_minus_b": mean,
            "ci_low": low, "ci_high": high,
        })
    return rows


def summary_rows(runs, models, conditions, rng):
    rows = []
    for condition in conditions:
        for model in models:
            group = [r for r in runs if r["model"] == model and
                     r["condition"] == condition]
            if not group:
                continue
            row = {"model": model, "condition": condition, "societies": len(group)}
            for metric in METRICS:
                mean, low, high = ci_mean([r[metric] for r in group], rng)
                row[f"{metric}_mean"] = mean
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
            row["consensus_rate"] = float(np.mean([r["sustained_consensus"] for r in group]))
            row["error_rate"] = sum(r.get("errors", 0) for r in group) / max(
                sum(r.get("calls", 0) + r.get("errors", 0) for r in group), 1
            )
            row["parse_failure_rate"] = sum(r.get("parse_failures", 0) for r in group) / max(
                sum(r.get("calls", 0) for r in group), 1
            )
            rows.append(row)
    return rows


REFERENCE_LABELS = {
    "dw_bounded_pairwise": "bounded DW (pairwise, protocol-matched)",
    "degroot_gossip_unbounded": "unbounded DeGroot-like gossip (pairwise)",
    "hk_complete_bounded": "HK (synchronous complete graph)",
}


def classical_references(data):
    if data.get("classical_references"):
        return data["classical_references"]
    if data.get("classical_matched"):
        return {"dw_bounded_pairwise": data["classical_matched"]}
    return {}


def trajectory_figure(runs, models, references, path, rng):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for model in models:
        group = [r for r in runs if r["model"] == model and
                 r["condition"] == "baseline"]
        if not group:
            continue
        trajectories = np.asarray([r["dispersion_trajectory"] for r in group])
        means, lows, highs = [], [], []
        for t in range(trajectories.shape[1]):
            mean, low, high = ci_mean(trajectories[:, t], rng, reps=1500)
            means.append(mean); lows.append(low); highs.append(high)
        x = np.arange(len(means))
        line, = ax.plot(x, means, lw=2.2, label=model)
        ax.fill_between(x, lows, highs, color=line.get_color(), alpha=0.13)
    reference_styles = {
        "dw_bounded_pairwise": ("black", "--"),
        "degroot_gossip_unbounded": ("dimgray", ":"),
        "hk_complete_bounded": ("purple", "-."),
    }
    for name, reference_runs in references.items():
        if not reference_runs:
            continue
        d = np.asarray([r["dispersion_trajectory"] for r in reference_runs])
        color, linestyle = reference_styles.get(name, ("gray", ":"))
        ax.plot(np.arange(d.shape[1]), d.mean(axis=0), color=color, ls=linestyle,
                lw=1.8, label=REFERENCE_LABELS.get(name, name))
    ax.set(xlabel="round", ylabel="opinion dispersion (standard deviation)",
           title="Baseline societies: disagreement over time")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def outcome_figure(summary, models, conditions, path):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    width = 0.8 / max(len(conditions), 1)
    x = np.arange(len(models))
    for c_idx, condition in enumerate(conditions):
        rows = {r["model"]: r for r in summary if r["condition"] == condition}
        means = [rows[m]["final_dispersion_mean"] if m in rows else np.nan for m in models]
        lows = [rows[m]["final_dispersion_ci_low"] if m in rows else np.nan for m in models]
        highs = [rows[m]["final_dispersion_ci_high"] if m in rows else np.nan for m in models]
        offset = (c_idx - (len(conditions) - 1) / 2) * width
        error = np.array([np.array(means) - np.array(lows),
                          np.array(highs) - np.array(means)])
        ax.bar(x + offset, means, width=width, label=condition, yerr=error,
               capsize=3, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set(ylabel="final opinion dispersion", title="Final disagreement by model and condition")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def update_figure(runs, models, path):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    bins = np.array([0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01])
    centers = (bins[:-1] + bins[1:]) / 2
    for model in models:
        grouped = defaultdict(list)
        for run in runs:
            if run["model"] != model or run["condition"] != "baseline":
                continue
            for update in run["updates"]:
                other = update["other_before"]
                if other is None:
                    continue
                own, after = update["own_before"] / 100, update["after"] / 100
                other = other / 100
                gap = abs(other - own)
                if gap == 0:
                    continue
                bin_idx = min(np.searchsorted(bins, gap, side="right") - 1,
                              len(centers) - 1)
                movement_toward = (after - own) * np.sign(other - own)
                grouped[bin_idx].append(movement_toward)
        values = [np.mean(grouped[i]) if grouped[i] else np.nan
                  for i in range(len(centers))]
        ax.plot(centers, values, marker="o", lw=2, label=model)
    ax.axhline(0, color="black", lw=1)
    ax.set(xlabel="distance from conversation partner before exchange",
           ylabel="mean signed movement toward partner",
           title="Empirical opinion-update function (descriptive)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def build_report(data, summary, paired, paths, models, conditions):
    meta, runs = data["meta"], data["runs"]
    baseline = {r["model"]: r for r in summary if r["condition"] == "baseline"}
    ranked = sorted(baseline, key=lambda m: baseline[m]["final_dispersion_mean"])
    expected = (len(meta.get("model_ids", models)) * len(meta.get("topic_ids", [])) *
                len(meta.get("conditions", conditions)) * len(meta.get("directions", [])) *
                len(meta["society"]["seeds"]))
    calls = sum(r.get("calls", 0) for r in runs)
    errors = sum(r.get("errors", 0) for r in runs)
    parse_failures = sum(r.get("parse_failures", 0) for r in runs)
    lines = [
        f"# Model consensus comparison: {meta['experiment']}", "",
        f"**Status:** {len(runs)}/{expected} design cells complete. "
        f"{'Diagnostic mock data—not substantive model evidence.' if meta.get('mock') else 'Real model inference.'}", "",
        f"Societies use N={meta['society']['N']} agents for {meta['society']['rounds']} rounds. "
        "All comparisons are paired by topic, scale direction, and seed.", "",
        "## Headline baseline results", "",
    ]
    baseline_rows = []
    for model in ranked:
        r = baseline[model]
        baseline_rows.append([
            model,
            f"{r['final_dispersion_mean']:.3f} [{r['final_dispersion_ci_low']:.3f}, {r['final_dispersion_ci_high']:.3f}]",
            f"{r['consensus_rate']:.0%}",
            f"{r['final_cluster_count_mean']:.2f}",
            f"{r['final_mean_mean']:.3f}",
        ])
    lines += [md_table(["model", "final dispersion (95% CI)", "sustained consensus", "clusters", "final mean"],
                       baseline_rows), ""]
    if ranked:
        lines += [
            f"Lowest residual disagreement: **{ranked[0]}**. Highest residual disagreement: "
            f"**{ranked[-1]}**. This ordering should only be interpreted after checking the "
            "trajectory, scale-direction sensitivity, solo control, and data-quality diagnostics.", "",
        ]
    references = classical_references(data)
    if references:
        reference_rows = []
        for name, reference_runs in references.items():
            reference_rows.append([
                REFERENCE_LABELS.get(name, name),
                f"{np.mean([r['final_dispersion'] for r in reference_runs]):.3f}",
                "yes" if name in {"dw_bounded_pairwise", "degroot_gossip_unbounded"}
                else "no — different choreography",
            ])
        lines += [
            "## Classical reference panel", "",
            md_table(["reference", "final dispersion", "pairwise protocol matched"],
                     reference_rows), "",
            "DW and DeGroot-like gossip use the exact frozen pairings seen by the LLM "
            "societies. HK is contextual: it synchronously exposes each agent to every "
            "opinion within epsilon, so differences include interaction structure.", "",
        ]

    lines += ["## Condition comparison", ""]
    condition_rows = []
    by_key = {(r["model"], r["condition"]): r for r in summary}
    for model in models:
        cells = [model]
        for condition in conditions:
            r = by_key.get((model, condition))
            cells.append("—" if r is None else f"{r['final_dispersion_mean']:.3f}")
        condition_rows.append(cells)
    lines += [md_table(["model", *conditions], condition_rows), ""]

    if "baseline" in conditions and "solo" in conditions:
        social_rows = []
        for model in models:
            lookup = {(r["topic"], r["direction"], r["seed"], r["condition"]): r
                      for r in runs if r["model"] == model and
                      r["condition"] in {"baseline", "solo"}}
            blocks = sorted(set(key[:3] for key in lookup))
            disp_effect, mean_effect, solo_shift = [], [], []
            for block in blocks:
                baseline_run = lookup.get((*block, "baseline"))
                solo_run = lookup.get((*block, "solo"))
                if baseline_run and solo_run:
                    disp_effect.append(baseline_run["final_dispersion"] -
                                       solo_run["final_dispersion"])
                    mean_effect.append(baseline_run["final_mean"] -
                                       solo_run["final_mean"])
                    solo_shift.append(solo_run["mean_shift"])
            if disp_effect:
                social_rows.append([
                    model, len(disp_effect), f"{np.mean(disp_effect):+.3f}",
                    f"{np.mean(mean_effect):+.3f}", f"{np.mean(solo_shift):+.3f}",
                ])
        lines += [
            "## Social interaction versus model drift", "",
            "Negative dispersion effects mean that conversation produced more convergence than "
            "repeated self-reconsideration. Positive mean effects mean that conversation moved the "
            "group further toward the canonical high end of the scale.", "",
            md_table(["model", "paired cells", "baseline − solo dispersion",
                      "baseline − solo final mean", "solo mean shift"], social_rows), "",
        ]

        mechanism_rows = []
        for model in models:
            values = {}
            for condition in ("baseline", "solo"):
                group = [r for r in runs if r["model"] == model and
                         r["condition"] == condition]
                updates = [u for r in group for u in r["updates"]]
                finals = [rating for r in group for rating in r["rating_trajectory"][-1]]
                values[condition] = {
                    "unchanged": np.mean([u["after"] == u["own_before"]
                                          for u in updates]),
                    "extreme": np.mean([rating <= 5 or rating >= 95 for rating in finals]),
                }
            mechanism_rows.append([
                model, f"{values['baseline']['unchanged']:.0%}",
                f"{values['solo']['unchanged']:.0%}",
                f"{values['baseline']['extreme']:.0%}",
                f"{values['solo']['extreme']:.0%}",
            ])
        lines += [
            "## Mechanism diagnostics", "",
            "The unchanged-turn rate distinguishes resistance from active movement. The extreme "
            "share is the fraction of final ratings at 0–5 or 95–100; high values can signal "
            "polarisation or endpoint attraction even when a dispersion summary looks similar.", "",
            md_table(["model", "baseline unchanged", "solo unchanged",
                      "baseline extremes", "solo extremes"], mechanism_rows), "",
        ]

    scale_rows = []
    for model in models:
        normal = [r["final_dispersion"] for r in runs if r["model"] == model and
                  r["condition"] == "baseline" and r["direction"] == "normal"]
        reversed_ = [r["final_dispersion"] for r in runs if r["model"] == model and
                     r["condition"] == "baseline" and r["direction"] == "reversed"]
        if normal and reversed_:
            scale_rows.append([model, f"{np.mean(normal):.3f}", f"{np.mean(reversed_):.3f}",
                               f"{np.mean(reversed_) - np.mean(normal):+.3f}"])
    if scale_rows:
        lines += ["## Scale-direction sensitivity", "",
                  md_table(["model", "normal", "reversed", "reversed − normal"], scale_rows), ""]

    lines += ["## Paired baseline contrasts", ""]
    pair_rows = [[r["model_a"], r["model_b"], r["paired_blocks"],
                  f"{r['dispersion_difference_a_minus_b']:+.3f} "
                  f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"] for r in paired]
    lines += [md_table(["model A", "model B", "paired blocks", "dispersion A − B (95% CI)"],
                       pair_rows), ""]

    lines += [
        "## Data quality", "",
        f"The dataset contains {calls:,} successful calls, {errors:,} exhausted API errors, "
        f"and {parse_failures:,} non-clean responses. Any API error is important because the "
        "fallback is an unchanged opinion and can look like substantive stubbornness.", "",
        "## Figures", "",
        f"- [Disagreement trajectories]({paths['trajectory'].as_posix()})",
        f"- [Final outcomes]({paths['outcome'].as_posix()})",
        f"- [Empirical update functions]({paths['updates'].as_posix()})", "",
        "## Interpretation discipline", "",
        "Final cluster count is secondary: finite-round societies may contain nearby lumps that "
        "have not equilibrated. The primary endpoints are final dispersion, pairwise disagreement, "
        "sustained consensus, and the dispersion trajectory. Agent-level turns are socially "
        "dependent, so inferential comparisons use whole societies as observations.", "",
    ]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    runs, meta = data["runs"], data["meta"]
    if not runs:
        raise SystemExit("no completed runs to analyse")
    models = meta.get("model_ids") or list(dict.fromkeys(r["model"] for r in runs))
    conditions = [c for c in meta.get("conditions", [])
                  if any(r["condition"] == c for r in runs)]
    rng = np.random.default_rng(20260802)
    summary = summary_rows(runs, models, conditions, rng)
    paired = paired_differences(runs, models, rng)

    artifact_dir = args.output_dir or HERE / "figures" / args.input.stem
    artifact_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "trajectory": artifact_dir / "dispersion_trajectories.png",
        "outcome": artifact_dir / "final_disagreement.png",
        "updates": artifact_dir / "empirical_update_functions.png",
    }
    trajectory_figure(runs, models, classical_references(data),
                      paths["trajectory"], rng)
    outcome_figure(summary, models, conditions, paths["outcome"])
    update_figure(runs, models, paths["updates"])

    summary_path = args.input.with_name(args.input.stem + "_summary.csv")
    paired_path = args.input.with_name(args.input.stem + "_paired.csv")
    report_path = args.input.with_name(args.input.stem + "_report.md")
    write_csv(summary_path, summary)
    write_csv(paired_path, paired)
    relative_paths = {k: Path(os.path.relpath(v, report_path.parent))
                      for k, v in paths.items()}
    report = build_report(data, summary, paired, relative_paths, models, conditions)
    report_path.write_text(report, encoding="utf-8")
    print(f"Analysed {len(runs)} societies")
    print(f"  summary : {summary_path}")
    print(f"  contrasts: {paired_path}")
    print(f"  report  : {report_path}")
    print(f"  figures : {artifact_dir}")


if __name__ == "__main__":
    main()
