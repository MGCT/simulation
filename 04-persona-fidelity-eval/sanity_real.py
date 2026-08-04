"""Phase 0 gate #2: run the distortion metrics on a random split-half of the
REAL GSS extract. Two halves of the same population must read ~zero
distortion; these numbers are also the empirical reference band to quote
next to every synthetic result.

    uv run python sanity_real.py
"""

from __future__ import annotations

import numpy as np

import data_gss
from metrics import distortion_report

if __name__ == "__main__":
    df = data_gss.load()
    items = data_gss.items(df)
    rng = np.random.default_rng(11)
    idx = rng.permutation(len(df))
    a = df.iloc[idx[: len(df) // 2]].reset_index(drop=True)
    b = df.iloc[idx[len(df) // 2:]].reset_index(drop=True)

    r = distortion_report(a, b, items, data_gss.DEMOGRAPHIC_COLUMNS)
    print(f"n = {len(a)} vs {len(b)} respondents, {len(items)} items, "
          f"{len(r['detail']['structure']['pairs'])} usable item pairs")
    print(f"mean shift            {r['mean_shift']:+.4f}   (expect ~0)")
    print(f"mean W1               {r['mean_wasserstein']:.4f}   "
          f"(floor {r['mean_floor']:.4f}; expect same order)")
    print(f"structure slope       {r['structure_slope']:.3f}    (expect ~1)")
    print(f"PC1 congruence        {r['pc1_congruence']:.3f}    (expect >0.95)")
    print(f"coef sign agreement   {r['sign_agreement']:.2f}     (expect high)")

    ok = (abs(r["mean_shift"]) < 0.1
          and r["mean_wasserstein"] < 3 * r["mean_floor"]
          and 0.8 < r["structure_slope"] < 1.2
          and r["pc1_congruence"] > 0.95)
    print("REAL-DATA SPLIT-HALF: PASS" if ok else "REAL-DATA SPLIT-HALF: FAIL")
    raise SystemExit(0 if ok else 1)
