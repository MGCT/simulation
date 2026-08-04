"""Phase 0: GSS 2022 -> data/gss_extract.parquet in the schema metrics.py expects.

    uv run python build_extract.py

Item wordings in items_meta.csv are drafted from standard GSS phrasings —
verify against data/2022/GSS 2022 Codebook.pdf before the paid LLM runs.

Recodes applied here (and only here):
- tolerance col* items: GSS codes 4=allowed, 5=not allowed -> 1/0
- cappun/gunlaw: 1=favor, 2=oppose -> 1/0
- homosex: code 5 ('other') -> NaN
- partyid: 7 ('other party') -> NaN
Filters: respondents answering >=70% of items, with complete core demographics.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
DTA = HERE / "data" / "2022" / "GSS2022.dta"
OUT = HERE / "data" / "gss_extract.parquet"

ITEMS = pd.read_csv(HERE / "items_meta.csv")["item_id"].tolist()
CORE_DEMOS = ["age", "sex", "race", "degree", "polviews", "partyid",
              "income16", "region"]

SEX = {1: "male", 2: "female"}
RACE = {1: "white", 2: "Black", 3: "another race"}
DEGREE = {0: "less than high school", 1: "high school", 2: "associate degree",
          3: "bachelor's degree", 4: "graduate degree"}
POLVIEWS = {1: "extremely liberal", 2: "liberal", 3: "slightly liberal",
            4: "moderate", 5: "slightly conservative", 6: "conservative",
            7: "extremely conservative"}
PARTYID = {0: "strong Democrat", 1: "Democrat", 2: "independent, leaning Democrat",
           3: "independent", 4: "independent, leaning Republican",
           5: "Republican", 6: "strong Republican"}
REGION = {1: "New England", 2: "Middle Atlantic", 3: "East North Central",
          4: "West North Central", 5: "South Atlantic", 6: "East South Central",
          7: "West South Central", 8: "Mountain West", 9: "Pacific"}


def build() -> pd.DataFrame:
    df = pd.read_stata(DTA, convert_categoricals=False,
                       columns=[c for c in ITEMS + CORE_DEMOS]).copy()

    for c in ["colath", "colrac", "colcom"]:
        df[c] = df[c].map({4: 1, 5: 0})
    for c in ["cappun", "gunlaw"]:
        df[c] = df[c].map({1: 1, 2: 0})
    df.loc[df["homosex"] == 5, "homosex"] = pd.NA
    df.loc[df["partyid"] == 7, "partyid"] = pd.NA

    answered = df[ITEMS].notna().mean(axis=1)
    keep = (answered >= 0.7) & df[["age", "sex", "race", "degree", "polviews"]].notna().all(axis=1)
    df = df[keep].reset_index(drop=True)

    # drop items too thinly covered among kept respondents (ballot design)
    coverage = df[ITEMS].notna().mean()
    dropped = coverage[coverage < 0.5].index.tolist()
    if dropped:
        print(f"dropping low-coverage items (<50%): {dropped}")
        ITEMS[:] = [c for c in ITEMS if c not in dropped]
        df = df.drop(columns=dropped)

    # numeric demographic predictors for coefficient_recovery
    df["age_z"] = (df["age"] - df["age"].mean()) / df["age"].std()
    df["educ"] = df["degree"].astype(float)          # 0-4 ordinal
    df["female"] = (df["sex"] == 2).astype(int)
    df["black"] = (df["race"] == 2).astype(int)
    df["conservative"] = df["polviews"].astype(float)  # 1-7

    # persona-readable strings for conditioning.py
    df["p_age"] = df["age"].astype(int).astype(str)
    df["p_sex"] = df["sex"].map(SEX)
    df["p_race"] = df["race"].map(RACE)
    df["p_degree"] = df["degree"].map(DEGREE)
    df["p_polviews"] = df["polviews"].map(POLVIEWS)
    df["p_partyid"] = df["partyid"].map(PARTYID).fillna("no party affiliation")
    df["p_region"] = df["region"].map(REGION)

    df.insert(0, "rid", [f"r{i:04d}" for i in range(len(df))])
    return df


if __name__ == "__main__":
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT)
    n_items = df[ITEMS].notna().sum(axis=1)
    print(f"respondents: {len(df)}  items: {len(ITEMS)}")
    print(f"items answered per respondent: median {n_items.median():.0f}, min {n_items.min()}")
    print(f"item coverage: min {df[ITEMS].notna().mean().min():.2f} "
          f"({df[ITEMS].notna().mean().idxmin()})")
    print(f"wrote {OUT}")
