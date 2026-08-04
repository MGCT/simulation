"""Probe every real endpoint in a model-comparison config without running cells."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from llm_backend import Turn
from run_model_comparison import backend_for


HERE = Path(__file__).parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", nargs="+", help="optional study IDs to probe")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else HERE / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    results = []
    failed = False

    models = config["models"]
    if args.models:
        requested = set(args.models)
        models = [model for model in models if model["id"] in requested]
        missing = requested - {model["id"] for model in models}
        if missing:
            raise SystemExit("Unknown model IDs: " + ", ".join(sorted(missing)))

    for model in models:
        started = time.perf_counter()
        status = {
            "id": model["id"],
            "model": model["model"],
            "ok": False,
        }
        try:
            backend = backend_for(model, config["generation"], False, seed=0)
            rating, statement = backend.respond(Turn(
                persona="a participant",
                own_rating=50,
                own_statement="I am currently neutral.",
                other_rating=55,
                other_statement="I lean slightly in favour.",
                condition="baseline",
            ))
            status.update(
                ok=backend.errors == 0 and backend.calls == 1,
                clean_json=backend.calls == 1 and backend.parse_failures == 0,
                rating=rating,
                statement=statement,
                input_tokens=backend.in_tokens,
                output_tokens=backend.out_tokens,
                estimated_cost_usd=(
                    backend.in_tokens * model.get("input_price_per_mtok", 0)
                    + backend.out_tokens * model.get(
                        "output_price_per_mtok",
                        model.get("input_price_per_mtok", 0),
                    )
                ) / 1e6,
                retries=backend.retries,
                error=backend.last_error,
            )
        except Exception as exc:  # noqa: BLE001 -- this is a diagnostic probe
            status["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        status["seconds"] = round(time.perf_counter() - started, 3)
        failed |= not status["ok"] or not status.get("clean_json", False)
        results.append(status)
        label = "ok" if status["ok"] and status.get("clean_json") else "FAILED"
        print(f"{model['id']}: {label} ({status['seconds']:.1f}s)", flush=True)

    record = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "config": config_path.name,
        "provider": "Together AI serverless",
        "results": results,
    }
    output = args.output
    if output:
        output = output if output.is_absolute() else HERE / output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"Saved {output}")
    if failed:
        raise SystemExit("One or more endpoint probes failed.")


if __name__ == "__main__":
    main()
