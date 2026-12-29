"""Compare regenerated report/results.json files with the committed copies.

Numbers may differ in the last digits between platforms (BLAS and optimiser
round-off), so numeric leaves are compared with an absolute tolerance;
everything else must match exactly.

Markov chain Monte Carlo output is the exception. A Hamiltonian trajectory
amplifies last-digit round-off, so on another platform (a different maths
library) the same seed gives different, equally valid draws. Files listed in
MONTE_CARLO are therefore compared with a Monte Carlo tolerance, and leaves
that are properties of one particular chain (per-seed values, ESS, R-hat,
acceptance, step counts, counts of intervals or fits) are not compared. On
the platform that produced the committed file they still match to 0.002.

One kind of number is looser still. Where every rating of a context sits at
the top of the scale, the empirical Bayes fit for that context has no finite
optimum, so the reported estimate is wherever the optimiser stopped, and that
moves with the maths library (a worst error of 9.31 on one machine was 8.81 on
another). Leaves listed under "runaway" record such an estimate or a summary
dominated by it, and are compared with their own relative tolerance.

    python3 tools/compare_results.py [--tol 0.002] PATH...
"""

import json
import subprocess
import sys

MONTE_CARLO = {
    "03-bayesian-calibration/report/mcmc_results.json": {
        "abs": 0.02, "rel": 0.05,
        "skip": ("per_seed", "diagnostics", "ess_", "rhat", "accept", "leapfrog",
                 "divergent", "sigma_points", "_count", "fits_rhat", "fb_posterior_mean"),
        "runaway": {
            "rel": 0.25,
            "paths": ("C_rare_contexts.models.eb.11-30.beta_max_abs_error",
                      "C_rare_contexts.models.eb.11-30.beta_rmse",
                      "C_rare_contexts.eb_worst_context.eb_estimate"),
        },
    },
}


def limit_for(path, committed, tol, rule):
    """The largest difference allowed for one numeric leaf."""
    if rule is None:
        return tol
    runaway = rule.get("runaway")
    if runaway and any(path.endswith(p) for p in runaway["paths"]):
        return max(tol, rule["abs"], runaway["rel"] * abs(committed))
    return max(tol, rule["abs"], rule["rel"] * abs(committed))


def walk(a, b, path, tol, problems, rule=None):
    if rule and any(s in path for s in rule["skip"]):
        return
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            problems.append(f"{path}: keys differ")
            return
        for k in a:
            walk(a[k], b[k], f"{path}.{k}", tol, problems, rule)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", tol, problems, rule)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        if abs(a - b) > limit_for(path, a, tol, rule):
            problems.append(f"{path}: committed {a} vs regenerated {b}")
    elif a != b:
        problems.append(f"{path}: committed {a!r} vs regenerated {b!r}")


def main(argv):
    tol = 0.002
    if argv[:1] == ["--tol"]:
        tol, argv = float(argv[1]), argv[2:]
    failed = False
    for path in argv:
        committed = json.loads(subprocess.run(["git", "show", f"HEAD:{path}"], check=True,
                                              capture_output=True, text=True).stdout)
        with open(path) as f:
            regenerated = json.load(f)
        problems = []
        rule = MONTE_CARLO.get(path)
        walk(committed, regenerated, "$", tol, problems, rule)
        label = f"{tol}" if rule is None else "the Monte Carlo tolerance"
        status = "ok" if not problems else f"{len(problems)} difference(s) above {label}"
        if rule is not None and not problems:
            status = "ok (Monte Carlo tolerance)"
        print(f"{path}: {status}")
        for p in problems[:60]:
            print("  " + p)
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
