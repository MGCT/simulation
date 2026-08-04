"""GSS 2022 extract loader. Build the extract first: `uv run python build_extract.py`
(downloads live in data/2022/; see build_extract.py for recodes and filters).

Schema: one row per respondent —
    rid, ordinal item columns (see items()), numeric demographic predictors
    (DEMOGRAPHIC_COLUMNS, complete by construction), persona-readable p_*
    string columns for prompt building.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
EXTRACT = HERE / "data" / "gss_extract.parquet"

DEMOGRAPHIC_COLUMNS = ["age_z", "educ", "female", "black", "conservative"]
PERSONA_COLUMNS = ["p_age", "p_sex", "p_race", "p_degree", "p_polviews",
                   "p_partyid", "p_region"]


def load(path: Path = EXTRACT) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run build_extract.py first")
    return pd.read_parquet(path)


def items(df: pd.DataFrame) -> list[str]:
    """Item columns present in the extract, in items_meta.csv order (items
    dropped for low coverage at build time are absent from the extract)."""
    meta = pd.read_csv(HERE / "items_meta.csv")
    return [c for c in meta["item_id"] if c in df.columns]


def item_meta(df: pd.DataFrame) -> pd.DataFrame:
    """items_meta.csv rows for the items actually in the extract, with options
    and codes split into lists (for prompt construction + answer mapping)."""
    meta = pd.read_csv(HERE / "items_meta.csv")
    meta = meta[meta["item_id"].isin(df.columns)].reset_index(drop=True)
    meta["options"] = meta["options"].str.split("|")
    meta["codes"] = meta["codes"].apply(lambda s: [float(x) for x in s.split("|")])
    return meta
