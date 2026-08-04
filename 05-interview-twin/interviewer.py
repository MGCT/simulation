"""AI interviewer — text-chat CLI, one participant per run.

STUB: structure in place, API wiring + protocol text pending (Phase 0).
Voice is a stretch goal; text chat is the committed path (SPEC Part A).

Design:
- system prompt = interviewer behaviour spec + full protocol (protocol.md)
  + running per-block time budget injected each turn
- transcript saved incrementally after EVERY turn (never memory-only) to
  transcripts/{participant_id}/{iso_timestamp}.jsonl — one Turn per line
- target transcript: >= 4k words, all 10 blocks covered (validation criterion)

Backend: reuse the OpenAICompatBackend pattern from
01-opinion-dynamics/llm_backend.py (retry/backoff, cost tracking) — or the
anthropic SDK; decide in Phase 0.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

TRANSCRIPT_DIR = Path(__file__).parent / "transcripts"


@dataclass
class Turn:
    role: str          # "interviewer" | "participant"
    text: str
    block: int         # protocol block 1-10 active when spoken
    t: float           # unix time


def save_turn(participant_id: str, session: str, turn: Turn) -> None:
    d = TRANSCRIPT_DIR / participant_id
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{session}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(turn), ensure_ascii=False) + "\n")


def load_transcript(participant_id: str) -> list[Turn]:
    d = TRANSCRIPT_DIR / participant_id
    turns = []
    for p in sorted(d.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            turns.append(Turn(**json.loads(line)))
    return turns


def transcript_text(turns: list[Turn]) -> str:
    """Render for injection into the twin agent's prompt (agents.py)."""
    who = {"interviewer": "Interviewer", "participant": "Participant"}
    return "\n".join(f"{who[t.role]}: {t.text}" for t in turns)


def run_interview(participant_id: str) -> None:
    """Main loop. TODO(Phase 0): system prompt assembly from protocol.md,
    block/time tracking, LLM call, CLI I/O. Pilot on self before recruiting."""
    raise NotImplementedError("Phase 0: wire the LLM backend and protocol")


if __name__ == "__main__":
    import sys
    run_interview(sys.argv[1] if len(sys.argv) > 1 else "pilot-self")
