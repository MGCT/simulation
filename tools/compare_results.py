"""Compare regenerated report/results.json files with the committed copies.

Numbers may differ in the last digits between platforms (BLAS and optimiser
round-off), so numeric leaves are compared with an absolute tolerance;
everything else must match exactly.

    python3 tools/compare_results.py [--tol 0.002] PATH...
"""

import json
import subprocess
import sys


def walk(a, b, path, tol, problems):
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            problems.append(f"{path}: keys differ")
            return
        for k in a:
            walk(a[k], b[k], f"{path}.{k}", tol, problems)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", tol, problems)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        if abs(a - b) > tol:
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
        walk(committed, regenerated, "$", tol, problems)
        status = "ok" if not problems else f"{len(problems)} difference(s) above {tol}"
        print(f"{path}: {status}")
        for p in problems[:20]:
            print("  " + p)
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
