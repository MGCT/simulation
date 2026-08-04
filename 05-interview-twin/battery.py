"""Survey battery: item bank + sitting administration + storage.

Item bank lives in battery_items.csv with columns:
    item_id, source (gss|bfi44), category, question_text, options (|-separated),
    reverse_keyed (0/1)

~60 GSS attitude items (SHARE the item selection with Project 4's extract so
analysis code transfers) + the 44 BFI items. Two sittings per participant,
10-14 days apart; responses stored one row per (participant, item, sitting)
in responses.csv — append-only, written after every item.

STUB: administration UI undecided (CLI is fine for n=5; a Google Form with a
CSV import path is the zero-code fallback). Decide in Phase 1.
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).parent
ITEMS_FILE = HERE / "battery_items.csv"
RESPONSES_FILE = HERE / "responses.csv"
RESPONSE_FIELDS = ["participant_id", "item_id", "sitting", "response", "iso_time"]


def load_items() -> list[dict]:
    with open(ITEMS_FILE, encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    for it in items:
        it["options"] = it["options"].split("|")
    return items


def append_response(row: dict) -> None:
    new = not RESPONSES_FILE.exists()
    with open(RESPONSES_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESPONSE_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def administer(participant_id: str, sitting: int) -> None:
    """CLI administration of the full battery. TODO(Phase 1)."""
    raise NotImplementedError("Phase 1: build after the item bank is populated")
