"""Phase 3 grid -- LLM societies across the three conditions.

Runs baseline / bias / filtered, several seeds each, and saves EVERYTHING to
results/ as JSON (trajectories, final opinions, statements, token counts,
error counts). This data costs money and wall-clock time; never hold it only
in memory.

Also computes matched-round classical DW baselines (free) so Phase 4 can
compare LLM societies against classical runs stopped at the SAME round count
-- never against converged classical results (see NOTES Session 4).

Usage:
  uv run python -u run_grid_llm.py --n 50 --rounds 15 --seeds 3 --concurrency 16
  uv run python -u run_grid_llm.py --dry-run          # mock backend, no cost
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from llm_backend import MockBackend, OpenAICompatBackend
from llm_society import run_society
from metrics import UNIFORM_STD, dispersion, major_cluster_count
from models import deffuant

CONDITIONS = ["baseline", "bias", "filtered"]
PRICE_PER_MTOK = 0.30  # Qwen2.5-7B Turbo

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-Turbo")
p.add_argument("--env-var", default="TOGETHER_API_KEY")
p.add_argument("--n", type=int, default=50)
p.add_argument("--rounds", type=int, default=15)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--eps", type=float, default=0.2)
p.add_argument("--concurrency", type=int, default=16)
p.add_argument("--conditions", nargs="+", default=CONDITIONS)
p.add_argument("--dry-run", action="store_true",
               help="use a DW mock backend instead of the API (no cost)")
args = p.parse_args()

RESULT_DIR = Path(__file__).parent / "results"
RESULT_DIR.mkdir(exist_ok=True)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
tag = "dryrun" if args.dry_run else args.model.split("/")[-1]
out_path = RESULT_DIR / f"grid_{tag}_{stamp}.json"


def make_backend():
    if args.dry_run:
        return MockBackend(rule="dw", eps=args.eps, noise=0.03)
    return OpenAICompatBackend(model=args.model, env_var=args.env_var,
                               temperature=1.0)


def matched_classical(N, rounds, eps, seeds):
    """DW dispersion at the SAME round budget as the LLM run.

    One LLM round = one pairwise encounter per agent. `deffuant` counts a
    round as N/2 simultaneous pairs, i.e. also one encounter per agent, so
    the round budgets line up directly.
    """
    ds = []
    for s in range(seeds):
        x, _ = deffuant(N, eps, rng=1234 + s, max_rounds=rounds,
                        tol=0, patience=10**9)  # force exactly `rounds` rounds
        ds.append(dispersion(x))
    return float(np.mean(ds))

print(f"Grid: model={tag} N={args.n} rounds={args.rounds} seeds={args.seeds} "
      f"conditions={args.conditions} concurrency={args.concurrency}")
print(f"Writing to {out_path.name}\n")

record = {
    "meta": {
        "model": tag, "N": args.n, "rounds": args.rounds, "seeds": args.seeds,
        "eps": args.eps, "concurrency": args.concurrency,
        "started": stamp, "dry_run": args.dry_run,
        "uniform_std": UNIFORM_STD,
    },
    "runs": [],
}

t0 = time.perf_counter()
for condition in args.conditions:
    for seed in range(args.seeds):
        backend = make_backend()
        rt = time.perf_counter()
        res = run_society(backend, N=args.n, rounds=args.rounds,
                          condition=condition, eps=args.eps, rng=seed,
                          concurrency=args.concurrency)
        elapsed = time.perf_counter() - rt
        traj = [dispersion(res.ratings[t] / 100) for t in range(args.rounds + 1)]
        run = {
            "condition": condition, "seed": seed,
            "final_opinions01": res.opinions01.tolist(),
            "dispersion_trajectory": traj,
            "final_dispersion": traj[-1],
            "final_clusters": major_cluster_count(res.opinions01),
            "final_statements": res.statements[-1],
            "encounters": res.encounters, "blocked_pairs": res.blocked_pairs,
            "unmoved_far_pairs": res.unmoved_far_pairs,
            "calls": getattr(backend, "calls", 0),
            "errors": getattr(backend, "errors", 0),
            "retries": getattr(backend, "retries", 0),
            "parse_failures": getattr(backend, "parse_failures", 0),
            "last_error": getattr(backend, "last_error", None),
            "in_tokens": getattr(backend, "in_tokens", 0),
            "out_tokens": getattr(backend, "out_tokens", 0),
            "seconds": round(elapsed, 1),
        }
        record["runs"].append(run)
        # Save after every run so a crash never loses completed work.
        out_path.write_text(json.dumps(record, indent=2))
        flat = "->".join(f"{d:.2f}" for d in traj[:: max(1, args.rounds // 6)])
        print(f"  {condition:<9} seed {seed}: disp {traj[0]:.2f}->{traj[-1]:.2f} "
              f"[{flat}] clusters {run['final_clusters']} "
              f"err {run['errors']} pf {run['parse_failures']} {elapsed:.0f}s",
              flush=True)

# Matched-round classical baseline for context.
classical = {c: matched_classical(args.n, args.rounds, args.eps, args.seeds)
             for c in ["dw_matched"]}
record["classical_matched"] = classical
tot_tok = sum(r["in_tokens"] + r["out_tokens"] for r in record["runs"])
tot_err = sum(r["errors"] for r in record["runs"])
record["meta"]["total_tokens"] = tot_tok
record["meta"]["total_cost_usd"] = round(tot_tok * PRICE_PER_MTOK / 1e6, 4)
record["meta"]["total_errors"] = tot_err
record["meta"]["wall_seconds"] = round(time.perf_counter() - t0, 1)
out_path.write_text(json.dumps(record, indent=2))

print(f"\nMatched-round classical DW (rounds={args.rounds}): "
      f"dispersion {classical['dw_matched']:.3f}  "
      f"(uniform {UNIFORM_STD:.3f}, converged DW at eps={args.eps} ~0.20)")
print("\nMean final dispersion by condition:")
for c in args.conditions:
    ds = [r["final_dispersion"] for r in record["runs"] if r["condition"] == c]
    cl = [r["final_clusters"] for r in record["runs"] if r["condition"] == c]
    print(f"  {c:<9}: dispersion {np.mean(ds):.3f}  clusters {np.mean(cl):.1f}")
print(f"\ntokens {tot_tok}  cost ~${record['meta']['total_cost_usd']}  "
      f"errors {tot_err}  wall {record['meta']['wall_seconds']}s")
print(f"Saved: {out_path}")
