"""Run a paired multi-model opinion-dynamics experiment.

Every model sees the same initial opinions and pairings within a seed block.
The output is append-safe and resumable because real experiments can involve
many thousands of API calls and may be run one locally served model at a time.

Mock validation (no network):
  uv run python -u run_model_comparison.py --mock --quick

Real inference, one locally served model at a time:
  uv run python -u run_model_comparison.py --models qwen3-8b --output results/comparison_real.json --resume
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np

from llm_backend import MockBackend, OpenAICompatBackend, Turn
from llm_society import make_schedule, run_society
from metrics import (
    dispersion,
    largest_cluster_share,
    major_cluster_count,
    mean_pairwise_disagreement,
)

HERE = Path(__file__).parent
DEFAULT_CONFIG = HERE / "model_comparison.json"
RESULT_DIR = HERE / "results"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--output", type=Path)
    p.add_argument("--mock", action="store_true", help="use diagnostic mock behaviours")
    p.add_argument("--quick", action="store_true",
                   help="small end-to-end run: N=12, rounds=8, seeds=0..2, two topics")
    p.add_argument("--resume", action="store_true", help="skip run keys already in output")
    p.add_argument("--models", nargs="+")
    p.add_argument("--topics", nargs="+")
    p.add_argument("--conditions", nargs="+",
                   choices=["baseline", "bias", "filtered", "solo", "hk_group"])
    p.add_argument("--directions", nargs="+", choices=["normal", "reversed"])
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--n", type=int)
    p.add_argument("--rounds", type=int)
    p.add_argument("--concurrency", type=int)
    p.add_argument("--limit", type=int, help="run only the first N unfinished cells")
    p.add_argument("--skip-preflight", action="store_true",
                   help="do not make one direct connectivity call per selected real model")
    return p.parse_args()


def select(items, wanted, kind):
    if not wanted:
        return items
    by_id = {item["id"] if isinstance(item, dict) else item: item for item in items}
    missing = sorted(set(wanted) - set(by_id))
    if missing:
        raise SystemExit(f"unknown {kind}: {', '.join(missing)}")
    return [by_id[x] for x in wanted]


def stable_run_key(model_id, topic_id, condition, direction, seed):
    return "|".join(map(str, (model_id, topic_id, condition, direction, seed)))


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    # Windows search/antivirus processes can transiently hold the destination
    # open. Retrying retains atomicity and prevents a long experiment failing
    # after hundreds of otherwise successful cells.
    for attempt in range(20):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05 * (attempt + 1))


def backend_for(model, generation, mock, seed):
    if mock:
        return MockBackend(seed=seed, **model.get("mock", {"rule": "dw"}))
    base_url = os.environ.get(model.get("base_url_env", ""),
                              model.get("base_url_default"))
    env_var = model.get("api_key_env", "OPENAI_COMPAT_API_KEY")
    api_key = os.environ.get(env_var)
    if not api_key and model.get("requires_api_key", True):
        raise SystemExit(
            f"No API key for {model['id']}. Set {env_var} in the current shell."
        )
    # The OpenAI client requires a non-empty value even when a local endpoint
    # has authentication disabled. Keep that placeholder in code, never config.
    api_key = api_key or "UNAUTHENTICATED_LOCAL_ENDPOINT"
    return OpenAICompatBackend(
        model=model["model"], api_key=api_key, base_url=base_url,
        env_var=env_var, max_tokens=generation["max_tokens"],
        temperature=generation["temperature"], top_p=generation["top_p"],
        json_mode=generation.get("json_mode", False),
        response_format=model.get("response_format"),
        seed=seed if generation.get("send_seed", False) else None,
        extra_body=model.get("extra_body"),
        max_retries=generation.get("max_retries", 3),
        backoff=generation.get("backoff", 1.0),
        request_timeout=generation.get("request_timeout", 90.0),
    )


def run_metrics(result, threshold):
    return trajectory_metrics(result.ratings, threshold)


def trajectory_metrics(ratings, threshold):
    """Metrics for either an LLM rating matrix or a numerical reference."""
    rating_array = np.asarray(ratings, dtype=float)
    trajectories = rating_array / 100
    d = [dispersion(row) for row in trajectories]
    final = trajectories[-1]
    stable_window = d[-min(3, len(d)):]
    return {
        "rating_trajectory": rating_array.tolist(),
        "dispersion_trajectory": d,
        "dispersion_auc": float(np.trapezoid(d) / max(len(d) - 1, 1)),
        "initial_dispersion": d[0],
        "final_dispersion": d[-1],
        "final_pairwise_disagreement": mean_pairwise_disagreement(final),
        "final_cluster_count": major_cluster_count(final),
        "largest_cluster_share": largest_cluster_share(final),
        "final_consensus": bool(d[-1] < threshold),
        "sustained_consensus": bool(all(x < threshold for x in stable_window)),
        "initial_mean": float(trajectories[0].mean()),
        "final_mean": float(final.mean()),
        "mean_shift": float(final.mean() - trajectories[0].mean()),
    }


def pairwise_reference_trajectory(schedule, rounds, eps):
    """Continuous pairwise averaging on the exact frozen LLM schedule.

    eps <= 1 gives bounded-confidence DW. eps > 1 removes the confidence
    bound and yields randomized DeGroot/gossip averaging while retaining the
    same one-partner-per-round choreography as the LLM society.
    """
    x = np.asarray(schedule.initial_ratings, dtype=float) / 100
    trajectory = [x.copy()]
    for round_pairs in schedule.pairings[:rounds]:
        new = x.copy()
        for a, b in round_pairs:
            if abs(x[a] - x[b]) < eps:
                midpoint = 0.5 * (x[a] + x[b])
                new[a] = midpoint
                new[b] = midpoint
        x = new
        trajectory.append(x.copy())
    return np.asarray(trajectory) * 100


def hk_reference_trajectory(schedule, rounds, eps):
    """Complete-graph synchronous HK from the same initial opinion vector.

    This is a structural benchmark, not a protocol-matched control: each agent
    averages over every opinion within eps rather than one paired partner.
    """
    x = np.asarray(schedule.initial_ratings, dtype=float) / 100
    trajectory = [x.copy()]
    for _ in range(rounds):
        within = np.abs(x[:, None] - x[None, :]) <= eps
        x = (within @ x) / within.sum(axis=1)
        trajectory.append(x.copy())
    return np.asarray(trajectory) * 100


def main():
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    society = dict(config["society"])
    if args.quick:
        society.update(N=12, rounds=8, seeds=[0, 1, 2], concurrency=1)
    for key, value in (("N", args.n), ("rounds", args.rounds),
                       ("concurrency", args.concurrency), ("seeds", args.seeds)):
        if value is not None:
            society[key] = value

    design_models = config["models"]
    design_topics = config["topics"][:2] if args.quick else config["topics"]
    design_topics = select(design_topics, args.topics, "topics")
    design_conditions = select(config["conditions"], args.conditions, "conditions")
    design_directions = select(config["directions"], args.directions, "directions")
    models = select(design_models, args.models, "models")
    topics = design_topics
    conditions = design_conditions
    directions = design_directions
    seeds = society["seeds"]
    n, rounds = society["N"], society["rounds"]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.output:
        output = args.output
        if not output.is_absolute():
            output = HERE / output
    else:
        tag = "mock" if args.mock else "real"
        output = RESULT_DIR / f"model_comparison_{tag}_{stamp}.json"

    if output.exists():
        if not args.resume:
            raise SystemExit(f"{output} exists; pass --resume or choose another output")
        record = json.loads(output.read_text(encoding="utf-8"))
        if bool(record["meta"].get("mock")) != args.mock:
            raise SystemExit("refusing to mix mock and real runs in one output")
        stored = record["meta"]["society"]
        identity_fields = ["N", "rounds", "seeds", "memory_depth", "eps",
                           "consensus_threshold", "balanced_initial_opinions"]
        changed = [key for key in identity_fields if stored.get(key) != society.get(key)]
        if changed:
            raise SystemExit("resume design mismatch in: " + ", ".join(changed))
    else:
        schedule_objects = {
            seed: make_schedule(
                N=n, rounds=rounds, seed=seed,
                balanced_initial=society.get("balanced_initial_opinions", True),
            )
            for seed in seeds
        }
        schedules = {str(seed): schedule.as_dict()
                     for seed, schedule in schedule_objects.items()}
        classical_references = {
            "dw_bounded_pairwise": [],
            "degroot_gossip_unbounded": [],
            "hk_complete_bounded": [],
        }
        for seed, schedule in schedule_objects.items():
            numeric = {
                "dw_bounded_pairwise": pairwise_reference_trajectory(
                    schedule, rounds, society["eps"]),
                "degroot_gossip_unbounded": pairwise_reference_trajectory(
                    schedule, rounds, 2.0),
                "hk_complete_bounded": hk_reference_trajectory(
                    schedule, rounds, society["eps"]),
            }
            for name, trajectory in numeric.items():
                classical_references[name].append({
                    "seed": seed,
                    **trajectory_metrics(trajectory, society["consensus_threshold"]),
                })
        # Legacy alias retained so older analysis scripts still find DW.
        classical_matched = classical_references["dw_bounded_pairwise"]
        record = {
            "meta": {
                "experiment": config["experiment"], "created": stamp,
                "mock": args.mock, "config_path": args.config.name,
                "society": society, "generation": config["generation"],
                "model_ids": [m["id"] for m in design_models],
                "topic_ids": [t["id"] for t in design_topics],
                "conditions": design_conditions, "directions": design_directions,
                "canonical_scale": "0=scale_low, 100=scale_high",
            },
            "models": [
                {k: v for k, v in m.items() if k != "mock"}
                for m in design_models
            ],
            "topics": design_topics,
            "schedules": schedules,
            "classical_matched": classical_matched,
            "classical_references": classical_references,
            "runs": [],
        }
        atomic_write(output, record)

    from llm_society import SocietySchedule

    schedules = {}
    for seed, raw in record["schedules"].items():
        schedules[int(seed)] = SocietySchedule(
            initial_ratings=tuple(raw["initial_ratings"]),
            pairings=tuple(tuple(tuple(pair) for pair in round_pairs)
                           for round_pairs in raw["pairings"]),
            seed=int(seed),
        )

    # A run containing even one exhausted API error is substantively invalid:
    # the fallback is "opinion unchanged", which looks like stubbornness.
    # On resume, discard and regenerate those cells rather than silently skip.
    failed_keys = {run["run_key"] for run in record["runs"]
                   if run.get("errors", 0) > 0}
    if failed_keys:
        record["runs"] = [run for run in record["runs"]
                          if run["run_key"] not in failed_keys]
        atomic_write(output, record)
        print(f"Will retry {len(failed_keys)} previously failed cells.")
    done = {run["run_key"] for run in record["runs"]}
    jobs = list(product(models, topics, conditions, directions, seeds))
    jobs = [job for job in jobs if stable_run_key(
        job[0]["id"], job[1]["id"], job[2], job[3], job[4]) not in done]
    if args.limit is not None:
        jobs = jobs[:args.limit]

    calls_per_run = n * rounds
    print(f"Experiment: {config['experiment']} ({'MOCK' if args.mock else 'REAL'})")
    design_cells = len(list(product(design_models, design_topics, design_conditions,
                                    design_directions, seeds)))
    print(f"Full design: {len(design_models)} models x {len(design_topics)} topics x "
          f"{len(design_conditions)} conditions x {len(design_directions)} directions x "
          f"{len(seeds)} seeds = {design_cells} cells")
    print(f"Society: N={n}, rounds={rounds}, up to {calls_per_run} calls/cell")
    print(f"Remaining this invocation: {len(jobs)} cells; output: {output}\n")

    if not args.mock and jobs and not args.skip_preflight:
        seen_models = set()
        for model, *_ in jobs:
            if model["id"] in seen_models:
                continue
            seen_models.add(model["id"])
            print(f"Preflight: {model['id']} ... ", end="", flush=True)
            probe = backend_for(model, config["generation"], False, seed=0)
            probe.respond(Turn(
                persona="a participant", own_rating=50,
                own_statement="I am currently neutral.", other_rating=55,
                other_statement="I lean slightly in favour.", condition="baseline",
            ))
            if probe.errors or not probe.calls:
                raise SystemExit(
                    f"FAILED ({probe.last_error}). No experiment cells were started."
                )
            print(f"ok (clean JSON: {probe.parse_failures == 0})")

    started = time.perf_counter()
    for index, (model, topic, condition, direction, seed) in enumerate(jobs, 1):
        run_key = stable_run_key(model["id"], topic["id"], condition, direction, seed)
        backend = backend_for(model, config["generation"], args.mock, seed)
        run_started = time.perf_counter()
        result = run_society(
            backend, N=n, rounds=rounds, condition=condition,
            eps=society["eps"], memory_depth=society["memory_depth"],
            concurrency=society["concurrency"], schedule=schedules[seed],
            topic=topic["prompt"], scale_low=topic["scale_low"],
            scale_high=topic["scale_high"], reverse_scale=direction == "reversed",
        )
        metrics = run_metrics(result, society["consensus_threshold"])
        in_tokens = getattr(backend, "in_tokens", 0)
        out_tokens = getattr(backend, "out_tokens", 0)
        input_price = model.get("input_price_per_mtok", 0)
        output_price = model.get("output_price_per_mtok", input_price)
        run = {
            "run_key": run_key, "model": model["id"], "model_name": model["model"],
            "topic": topic["id"], "condition": condition,
            "direction": direction, "seed": seed,
            **metrics,
            "final_statements": result.statements[-1],
            "updates": result.extras["updates"],
            "encounters": result.encounters, "blocked_pairs": result.blocked_pairs,
            "unmoved_far_pairs": result.unmoved_far_pairs,
            "calls": getattr(backend, "calls", result.calls),
            "errors": getattr(backend, "errors", 0),
            "retries": getattr(backend, "retries", 0),
            "parse_failures": getattr(backend, "parse_failures", 0),
            "embedded_json_recoveries": getattr(
                backend, "embedded_json_recoveries", 0
            ),
            "numeric_fallbacks": getattr(backend, "numeric_fallbacks", 0),
            "unchanged_fallbacks": getattr(backend, "unchanged_fallbacks", 0),
            "malformed_samples": getattr(backend, "malformed_samples", []),
            "in_tokens": in_tokens, "out_tokens": out_tokens,
            "estimated_cost_usd": (in_tokens * input_price + out_tokens * output_price) / 1e6,
            "seconds": round(time.perf_counter() - run_started, 3),
        }
        record["runs"].append(run)
        record["meta"]["updated"] = datetime.now(timezone.utc).isoformat()
        record["meta"]["completed_cells"] = len(record["runs"])
        atomic_write(output, record)
        print(f"[{index:>3}/{len(jobs)}] {run_key}: "
              f"disp {metrics['initial_dispersion']:.3f}->{metrics['final_dispersion']:.3f}, "
              f"clusters {metrics['final_cluster_count']}, "
              f"mean {metrics['final_mean']:.2f}, err {run['errors']}", flush=True)
        if run["errors"]:
            raise SystemExit(
                "Stopped after an exhausted API error. The invalid cell was saved for "
                "diagnosis and will be regenerated automatically on --resume."
            )

    record["meta"]["last_invocation_seconds"] = round(time.perf_counter() - started, 2)
    record["meta"]["total_tokens"] = sum(
        r.get("in_tokens", 0) + r.get("out_tokens", 0) for r in record["runs"]
    )
    record["meta"]["estimated_cost_usd"] = sum(
        r.get("estimated_cost_usd", 0) for r in record["runs"]
    )
    record["meta"]["total_errors"] = sum(r.get("errors", 0) for r in record["runs"])
    atomic_write(output, record)
    print(f"\nSaved {len(record['runs'])} completed cells to {output}")


if __name__ == "__main__":
    main()
