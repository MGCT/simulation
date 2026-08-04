"""Replace one model's invalid cohort with a validated rerun."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


HERE = Path(__file__).parent


def path(value: str) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else HERE / candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("replacement")
    parser.add_argument("output")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    base_path, replacement_path, output_path = map(
        path, (args.base, args.replacement, args.output)
    )
    base = json.loads(base_path.read_text(encoding="utf-8"))
    replacement = json.loads(replacement_path.read_text(encoding="utf-8"))

    if base["schedules"] != replacement["schedules"]:
        raise SystemExit("Schedule mismatch: refusing to assemble unpaired cohorts")
    for field in ("N", "rounds", "seeds", "memory_depth", "eps"):
        if base["meta"]["society"].get(field) != replacement["meta"]["society"].get(field):
            raise SystemExit(f"Society mismatch in {field}")

    replacement_runs = [
        run for run in replacement["runs"] if run["model"] == args.model
    ]
    if not replacement_runs:
        raise SystemExit(f"No replacement runs found for {args.model}")
    invalid = [
        run["run_key"] for run in replacement_runs
        if run.get("errors", 0)
        or run.get("numeric_fallbacks", 0)
        or run.get("unchanged_fallbacks", 0)
    ]
    if invalid:
        raise SystemExit("Invalid replacement cells: " + ", ".join(invalid))

    assembled = deepcopy(base)
    assembled["runs"] = [
        run for run in base["runs"] if run["model"] != args.model
    ] + replacement_runs
    replacement_models = [
        model for model in replacement["models"] if model["id"] == args.model
    ]
    if len(replacement_models) != 1:
        raise SystemExit(f"Expected one metadata entry for {args.model}")
    assembled["models"] = [
        model for model in base["models"] if model["id"] != args.model
    ] + replacement_models
    assembled["runs"].sort(key=lambda run: run["run_key"])
    keys = [run["run_key"] for run in assembled["runs"]]
    if len(keys) != len(set(keys)):
        raise SystemExit("Duplicate run keys after assembly")
    if any(run.get("errors", 0) for run in assembled["runs"]):
        raise SystemExit("Assembled cohort contains an exhausted API error")

    model_ids = sorted({run["model"] for run in assembled["runs"]})
    adherence = {}
    for model_id in model_ids:
        runs = [run for run in assembled["runs"] if run["model"] == model_id]
        calls = sum(run.get("calls", 0) for run in runs)
        failures = sum(run.get("parse_failures", 0) for run in runs)
        rate = (calls - failures) / calls if calls else 0.0
        adherence[model_id] = {
            "calls": calls,
            "non_exact_json": failures,
            "exact_json_rate": rate,
        }
        if rate < 0.99:
            raise SystemExit(f"{model_id} exact-JSON rate below 99%: {rate:.3%}")

    assembled["meta"]["model_ids"] = model_ids
    assembled["meta"]["deferred_model_ids"] = ["glm-5.1"]
    assembled["meta"]["assembly"] = {
        "validated": True,
        "base": base_path.name,
        "replacement": replacement_path.name,
        "replaced_model": args.model,
        "exact_json_adherence": adherence,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(assembled, indent=2), encoding="utf-8")
    temporary.replace(output_path)
    print(
        f"Wrote {len(assembled['runs'])} validated cells for "
        f"{', '.join(model_ids)} to {output_path}"
    )


if __name__ == "__main__":
    main()
