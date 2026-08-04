"""SOCSCI210 download + subsample — STUB until Phase 0.

Source: stanfordhci.github.io/socrates (dataset, models, finetuning code).

Plan (SPEC Part B):
1. Download SOCSCI210; explore 3-4 studies end to end BY HAND first (what a
   persona / condition / outcome actually look like) — social-science
   literacy is half the point of Phase 0.
2. Subsample deterministically from a seed:
   - ~40-60 train studies + 10 held-out studies (study-level split, Phase 2)
   - 5-8 studies with >=4 conditions reserved for the 75/25 condition split
     (Phase 3 — the run most likely to show the big effect)
   - cap ~100-200k total responses
3. Emit two artifact families:
   - eval tables in eval_harness.py's long format
     (study_id, condition_id, outcome_id, participant_id, response)
   - training JSONL for Colab: prompt = persona demographics + condition text
     + outcome question (paper Appx D template), completion = response token
4. Splits saved as explicit ID lists in splits/*.json — never recomputed on
   the fly.

Rule from the SPEC: build and validate eval_harness.py BEFORE reading the
SOCRATES repo's own eval code; then diff conventions and reconcile.
"""


def prepare(seed: int = 0):
    raise NotImplementedError("Phase 0: see module docstring")
