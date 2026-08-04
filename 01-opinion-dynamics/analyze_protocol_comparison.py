"""Compare pairwise LLM conversations with HK-like group exposure.

Usage:
  python analyze_protocol_comparison.py PAIRWISE_JSON HK_JSON --filtered FILTERED_JSON
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_model_comparison import ci_mean, md_table


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairwise", type=Path)
    parser.add_argument("hk", type=Path)
    parser.add_argument("--filtered", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path)
    return parser.parse_args()


def load_runs(path, condition):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, [run for run in data["runs"] if run["condition"] == condition]


def endpoint_score(run):
    """Final mean expressed toward the endpoint displayed as 100."""
    return run["final_mean"] if run["direction"] == "normal" else 1 - run["final_mean"]


def summarize(protocol_runs, models, rng):
    rows = []
    for model in models:
        for protocol, runs in protocol_runs.items():
            group = [run for run in runs if run["model"] == model]
            dispersion, low, high = ci_mean(
                [run["final_dispersion"] for run in group], rng
            )
            rows.append({
                "model": model,
                "protocol": protocol,
                "societies": len(group),
                "final_dispersion": dispersion,
                "ci_low": low,
                "ci_high": high,
                "final_clusters": float(np.mean([
                    run["final_cluster_count"] for run in group
                ])),
                "displayed_100_endpoint_score": float(np.mean([
                    endpoint_score(run) for run in group
                ])),
                "sustained_consensus_rate": float(np.mean([
                    run["sustained_consensus"] for run in group
                ])),
                "mean_peer_exposures_per_turn": (
                    1.0 if protocol == "natural_pairwise" else float(np.mean([
                        run["encounters"] / max(run["calls"], 1) for run in group
                    ])) if protocol == "hk_group" else float(np.mean([
                        run["calls"] / max(
                            run["calls"] + 2 * run["blocked_pairs"], 1
                        ) for run in group
                    ]))
                ),
            })
    return rows


def paired_rows(protocol_runs, models, rng):
    lookups = {
        protocol: {
            (run["model"], run["topic"], run["direction"], run["seed"]): run
            for run in runs
        }
        for protocol, runs in protocol_runs.items()
    }
    contrasts = [
        ("dw_filtered_minus_natural", "dw_filtered_pairwise", "natural_pairwise"),
        ("hk_minus_dw_filtered", "hk_group", "dw_filtered_pairwise"),
        ("hk_minus_natural", "hk_group", "natural_pairwise"),
    ]
    rows = []
    for model in models:
        for direction in ["pooled", "normal", "reversed"]:
            for name, left, right in contrasts:
                left_lookup, right_lookup = lookups[left], lookups[right]
                keys = sorted(
                    key for key in right_lookup
                    if key[0] == model
                    and (direction == "pooled" or key[2] == direction)
                    and key in left_lookup
                )
                dispersion_diffs = [
                    left_lookup[key]["final_dispersion"]
                    - right_lookup[key]["final_dispersion"] for key in keys
                ]
                endpoint_diffs = [
                    endpoint_score(left_lookup[key]) - endpoint_score(right_lookup[key])
                    for key in keys
                ]
                mean, low, high = ci_mean(dispersion_diffs, rng)
                rows.append({
                    "model": model,
                    "direction": direction,
                    "contrast": name,
                    "paired_societies": len(keys),
                    "dispersion_difference": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "endpoint_score_difference": float(np.mean(endpoint_diffs))
                    if endpoint_diffs else np.nan,
                })
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trajectory_plot(protocol_runs, models, path, rng):
    if len(models) <= 3:
        rows, columns = 1, len(models)
    else:
        rows, columns = 2, int(np.ceil(len(models) / 2))
    fig, axes = plt.subplots(
        rows, columns, figsize=(5 * columns, 4.6 * rows),
        sharex=True, sharey=True, squeeze=False,
    )
    flat_axes = list(axes.flat)
    for ax, model in zip(flat_axes, models):
        for label, runs, linestyle in [
            ("natural pairwise", protocol_runs["natural_pairwise"], "-"),
            ("DW-filtered pairwise", protocol_runs["dw_filtered_pairwise"], ":"),
            ("HK-like group", protocol_runs["hk_group"], "--"),
        ]:
            group = [run for run in runs if run["model"] == model]
            trajectories = np.asarray([
                run["dispersion_trajectory"] for run in group
            ])
            means, lows, highs = [], [], []
            for index in range(trajectories.shape[1]):
                mean, low, high = ci_mean(trajectories[:, index], rng, reps=1500)
                means.append(mean); lows.append(low); highs.append(high)
            x = np.arange(len(means))
            line, = ax.plot(x, means, linestyle, lw=2, label=label)
            ax.fill_between(x, lows, highs, color=line.get_color(), alpha=0.12)
        ax.set_title(model)
        ax.grid(alpha=0.2)
        ax.set_ylim(bottom=0)
    for ax in flat_axes[len(models):]:
        ax.set_visible(False)
    axes[0, 0].legend()
    fig.supxlabel("round")
    fig.supylabel("opinion dispersion")
    fig.suptitle("Natural pairwise, DW-filtered pairwise, and HK-like exposure")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def outcome_plot(summary, models, path):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    width = 0.25
    x = np.arange(len(models))
    for offset, protocol, label in [
        (-width, "natural_pairwise", "natural pairwise"),
        (0, "dw_filtered_pairwise", "DW-filtered pairwise"),
        (width, "hk_group", "HK-like group"),
    ]:
        lookup = {
            row["model"]: row for row in summary if row["protocol"] == protocol
        }
        means = np.asarray([lookup[model]["final_dispersion"] for model in models])
        lows = np.asarray([lookup[model]["ci_low"] for model in models])
        highs = np.asarray([lookup[model]["ci_high"] for model in models])
        ax.bar(x + offset, means, width, label=label,
               yerr=np.vstack([means - lows, highs - means]), capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("final opinion dispersion")
    ax.set_title("Interaction protocol changes final disagreement")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    args = parse_args()
    pair_data, pairwise = load_runs(args.pairwise.resolve(), "baseline")
    hk_data, hk = load_runs(args.hk.resolve(), "hk_group")
    filtered_data, filtered = load_runs(args.filtered.resolve(), "filtered")
    if not (pair_data["meta"]["society"] == hk_data["meta"]["society"]
            == filtered_data["meta"]["society"]):
        raise SystemExit("society designs differ; refusing an unmatched comparison")
    models = pair_data["meta"]["model_ids"]
    expected = len(models) * len(pair_data["meta"]["directions"]) * len(
        pair_data["meta"]["society"]["seeds"]
    ) * len(pair_data["meta"]["topic_ids"])
    if len(pairwise) != expected or len(hk) != expected or len(filtered) != expected:
        raise SystemExit(
            f"incomplete protocol data: expected {expected} cells each, "
            f"found pairwise={len(pairwise)}, filtered={len(filtered)}, hk={len(hk)}"
        )

    prefix = args.output_prefix or args.hk.with_name(args.hk.stem + "_vs_pairwise")
    prefix = prefix.resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    figure_dir = prefix.parent.parent / "figures" / prefix.name
    figure_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260803)
    protocol_runs = {
        "natural_pairwise": pairwise,
        "dw_filtered_pairwise": filtered,
        "hk_group": hk,
    }
    summary = summarize(protocol_runs, models, rng)
    paired = paired_rows(protocol_runs, models, rng)
    write_csv(prefix.with_name(prefix.name + "_summary.csv"), summary)
    write_csv(prefix.with_name(prefix.name + "_paired.csv"), paired)
    trajectory_plot(protocol_runs, models, figure_dir / "protocol_trajectories.png", rng)
    outcome_plot(summary, models, figure_dir / "protocol_outcomes.png")

    summary_lookup = {(row["model"], row["protocol"]): row for row in summary}
    pooled = {(row["model"], row["contrast"]): row for row in paired
              if row["direction"] == "pooled"}
    report_rows = []
    for model in models:
        pair = summary_lookup[(model, "natural_pairwise")]
        filtered_row = summary_lookup[(model, "dw_filtered_pairwise")]
        group = summary_lookup[(model, "hk_group")]
        filter_diff = pooled[(model, "dw_filtered_minus_natural")]
        group_diff = pooled[(model, "hk_minus_dw_filtered")]
        report_rows.append([
            model,
            f"{pair['final_dispersion']:.3f}",
            f"{filtered_row['final_dispersion']:.3f}",
            f"{group['final_dispersion']:.3f}",
            f"{filter_diff['dispersion_difference']:+.3f} "
            f"[{filter_diff['ci_low']:+.3f}, {filter_diff['ci_high']:+.3f}]",
            f"{group_diff['dispersion_difference']:+.3f} "
            f"[{group_diff['ci_low']:+.3f}, {group_diff['ci_high']:+.3f}]",
            f"{group['mean_peer_exposures_per_turn']:.1f}",
            f"{pair['displayed_100_endpoint_score']:.3f} → "
            f"{filtered_row['displayed_100_endpoint_score']:.3f} → "
            f"{group['displayed_100_endpoint_score']:.3f}",
        ])

    total_calls = sum(run.get("calls", 0) for run in hk)
    total_errors = sum(run.get("errors", 0) for run in hk)
    total_cost = sum(run.get("estimated_cost_usd", 0) for run in hk)
    report = [
        "# LLM interaction protocol comparison",
        "",
        f"**Status:** three complete, paired cohorts of {expected} societies each.",
        "",
        f"All cells use the same model, topic, {pair_data['meta']['society']['N']} "
        "agents, balanced initial opinions, frozen seeds, "
        f"{pair_data['meta']['society']['rounds']} rounds, generation settings, and normal/"
        "reversed scales. Natural pairwise has no confidence filter; DW-like "
        "pairwise and HK-like group exposure both use "
        f"ε = {pair_data['meta']['society']['eps']:.2f}.",
        "",
        md_table(
            ["model", "natural", "DW-filtered", "HK-like",
             "DW-filtered − natural (95% CI)",
             "HK − DW-filtered (95% CI)", "HK peers/turn",
             "toward displayed 100: natural → filtered → HK"],
            report_rows,
        ),
        "",
        "The first contrast estimates the effect of imposing bounded confidence "
        "while retaining one-to-one conversation. The second estimates the "
        "additional effect of showing every eligible neighbour synchronously. "
        "Negative values mean more convergence.",
        "",
        "## Scale-direction diagnostics",
        "",
        md_table(
            ["model", "direction", "contrast", "paired cells", "dispersion difference"],
            [[row["model"], row["direction"], row["contrast"],
              row["paired_societies"], f"{row['dispersion_difference']:+.3f}"]
             for row in paired if row["direction"] != "pooled"
             and row["contrast"] != "hk_minus_natural"],
        ),
        "",
        "## Data quality",
        "",
        f"The HK-like cohort contains {total_calls:,} successful calls, "
        f"{total_errors} exhausted errors, and estimated cost ${total_cost:.3f}. "
        f"The filtered cohort contains {sum(r.get('calls', 0) for r in filtered):,} "
        f"successful calls and costs ${sum(r.get('estimated_cost_usd', 0) for r in filtered):.3f}.",
        "",
        "## Figures",
        "",
        f"- [Protocol trajectories](../figures/{prefix.name}/protocol_trajectories.png)",
        f"- [Protocol outcomes](../figures/{prefix.name}/protocol_outcomes.png)",
    ]
    report_path = prefix.with_name(prefix.name + "_report.md")
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Compared three paired cohorts of {expected} societies")
    print(f"  report  : {report_path}")
    print(f"  figures : {figure_dir}")


if __name__ == "__main__":
    main()
