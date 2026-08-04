"""Phase 3 -- run a society of LLM persona agents on the DW protocol.

Keeps Deffuant's PAIRWISE interaction structure deliberately:
- cost. Showing every agent the full transcript makes context grow each
  round, so total tokens grow quadratically. Pairwise stays linear.
  (SPEC Part C: ~$0.25-0.70 per run on a small model.)
- comparability. Phases 1-2 measured pairwise societies, so any divergence
  is attributable to the agents rather than to the interaction structure --
  which, given the Phase 1 finding that structure dominates, is the only way
  the comparison means anything.

Conditions testing what plays the role of eps for a language model include:
  "baseline" -- no tolerance mechanism at all. Predicted: over-convergence.
  "bias"     -- confirmation-bias system prompt (Chuang et al. 2024). The
                agent is asked to discount distant views. Predicted: restores
                classical fragmentation. This is the headline experiment.
  "filtered" -- mechanical eps filter on pairing: far-apart agents never
                meet. Imposes the classical mechanism externally, as a
                control for what "working" looks like.
  "hk_group" -- synchronous Hegselmann-Krause-like exposure: each agent sees
                every other current opinion within eps before updating.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from llm_backend import SCALE, Turn


def _run_turns(backend, indexed_turns, concurrency):
    """Resolve [(agent_index, Turn), ...] -> {agent_index: (rating, statement)}.

    All turns in a round depend only on the pre-round snapshot, so they are
    independent and safe to run in parallel. ThreadPoolExecutor (not
    processes) because the work is I/O-bound network calls. concurrency=1
    stays fully sequential -- used by the deterministic mock tests.
    """
    if concurrency <= 1:
        return {i: backend.respond(t) for i, t in indexed_turns}
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = ex.map(lambda it: (it[0], backend.respond(it[1])), indexed_turns)
        return dict(results)

TOPIC_PERSONAS = [
    "a 34-year-old nurse working rotating shifts",
    "a small business owner with six employees",
    "a software engineer at a large company",
    "a secondary school teacher",
    "a retired civil servant",
    "a freelance graphic designer",
    "a warehouse supervisor",
    "a hospital administrator",
    "a self-employed plumber",
    "a university researcher on a fixed-term contract",
    "a call-centre team leader",
    "a farmer running a family dairy",
    "a junior doctor in a busy hospital",
    "a single parent working part-time in retail",
    "an accountant at a mid-size firm",
    "a construction site foreman",
    "a chef who owns a small restaurant",
    "a long-haul lorry driver",
    "a startup founder who has never turned a profit",
    "a local government social worker",
    "a supermarket cashier on minimum wage",
    "a corporate HR manager",
    "a semi-retired consultant working three days a week",
    "a factory line worker in manufacturing",
    "a primary school headteacher",
]


@dataclass(frozen=True)
class SocietySchedule:
    """Model-independent starting opinions and conversation pairings.

    Freezing these before inference implements a paired/block design: every
    model sees the same society for a given seed. Ratings are always stored in
    the canonical substantive direction, irrespective of prompt scale order.
    """

    initial_ratings: tuple[int, ...]
    pairings: tuple[tuple[tuple[int, int], ...], ...]
    seed: int

    def as_dict(self):
        return {
            "seed": self.seed,
            "initial_ratings": list(self.initial_ratings),
            "pairings": [[list(pair) for pair in round_pairs]
                         for round_pairs in self.pairings],
        }


def make_schedule(N=20, rounds=10, seed=0, balanced_initial=True):
    """Create a reproducible schedule shared by every model in a block."""
    if N < 2 or N % 2:
        raise ValueError("N must be an even integer of at least 2")
    rng = np.random.default_rng(seed)
    if balanced_initial:
        # Fixed uniform quantiles remove accidental differences in the initial
        # mean/variance while their assignment to personas still varies by seed.
        initial = np.rint((np.arange(N) + 0.5) * SCALE / N).astype(int)
        initial = initial[rng.permutation(N)]
    else:
        initial = rng.integers(0, SCALE + 1, size=N)
    all_pairings = []
    for _ in range(rounds):
        perm = rng.permutation(N)
        all_pairings.append(tuple(
            (int(perm[k]), int(perm[k + 1])) for k in range(0, N, 2)
        ))
    return SocietySchedule(
        initial_ratings=tuple(int(x) for x in initial),
        pairings=tuple(all_pairings),
        seed=int(seed),
    )


@dataclass
class SocietyResult:
    ratings: np.ndarray  # (rounds + 1, N), on the 0-100 scale
    statements: list[list[str]]
    calls: int
    unmoved_far_pairs: int = 0
    blocked_pairs: int = 0
    encounters: int = 0
    memory_depth: int = 0
    extras: dict = field(default_factory=dict)

    @property
    def opinions01(self) -> np.ndarray:
        """Final opinions on [0, 1], directly comparable to Phases 1-2."""
        return self.ratings[-1] / SCALE


def run_society(backend, N=20, rounds=10, condition="baseline", eps=0.2,
                rng=None, memory_depth=3, personas=None, concurrency=1,
                schedule=None, topic="whether employers should adopt a four-day work week",
                scale_low="strongly opposed", scale_high="strongly in favour",
                reverse_scale=False):
    """Run one society. Returns a SocietyResult.

    Each round pairs agents into N/2 disjoint couples (the same "everyone
    converses once per round" time unit as Phases 1-2) and asks each member
    of each pair for an updated position, shown their partner's current
    statement and rating. `concurrency` runs a round's independent LLM calls
    in parallel (I/O-bound); it does not change the dynamics because every
    call in a round reads only the pre-round snapshot.
    """
    if condition not in {"baseline", "bias", "filtered", "solo", "hk_group"}:
        raise ValueError(f"unknown condition {condition!r}")
    if schedule is None:
        # Preserve the original random-initialisation behaviour for legacy
        # scripts. The comparison runner always supplies a balanced schedule.
        legacy_rng = np.random.default_rng(rng)
        initial = legacy_rng.integers(0, SCALE + 1, size=N)
        pairings = []
        for _ in range(rounds):
            perm = legacy_rng.permutation(N)
            half = N // 2
            pairings.append(tuple(
                (int(a), int(b)) for a, b in zip(perm[:half], perm[half:2 * half])
            ))
    else:
        if len(schedule.initial_ratings) != N or len(schedule.pairings) < rounds:
            raise ValueError("schedule dimensions do not match N and rounds")
        initial = np.asarray(schedule.initial_ratings, dtype=int)
        pairings = schedule.pairings
    personas = personas or TOPIC_PERSONAS
    persona = [personas[i % len(personas)] for i in range(N)]

    ratings = np.empty((rounds + 1, N), dtype=int)
    # Uniform initial opinions, matching the classical initial condition.
    ratings[0] = initial
    displayed_initial = SCALE - ratings[0] if reverse_scale else ratings[0]
    statement = [f"I would rate this {r}/100." for r in displayed_initial]
    statements = [list(statement)]

    blocked = unmoved_far = encounters = 0
    updates = []
    for t in range(rounds):
        cur = ratings[t].copy()
        new = cur.copy()
        partner = {}
        indexed_turns = []
        if condition == "solo":
            for i in range(N):
                indexed_turns.append((i, Turn(
                    persona=persona[i], own_rating=int(cur[i]),
                    own_statement=statement[i], other_rating=None,
                    other_statement=None, condition=condition,
                    memory=[s[i] for s in statements[-memory_depth:]],
                    topic=topic, scale_low=scale_low, scale_high=scale_high,
                    reverse_scale=reverse_scale,
                )))
        elif condition == "hk_group":
            for i in range(N):
                peers = [
                    j for j in range(N)
                    if j != i and abs(int(cur[i]) - int(cur[j])) / SCALE <= eps
                ]
                encounters += len(peers)
                partner[i] = peers
                indexed_turns.append((i, Turn(
                    persona=persona[i], own_rating=int(cur[i]),
                    own_statement=statement[i], other_rating=None,
                    other_statement=None, condition=condition,
                    group_opinions=[
                        (int(cur[j]), statement[j]) for j in peers
                    ],
                    memory=[s[i] for s in statements[-memory_depth:]],
                    topic=topic, scale_low=scale_low, scale_high=scale_high,
                    reverse_scale=reverse_scale,
                )))
        else:
            for a, b in pairings[t]:
                # The "filtered" condition imposes bounded confidence mechanically:
                # agents too far apart in opinion simply never meet.
                if condition == "filtered" and abs(cur[a] - cur[b]) / SCALE >= eps:
                    blocked += 1
                    continue
                encounters += 1
                for i, j in ((a, b), (b, a)):
                    partner[i] = j
                    indexed_turns.append((i, Turn(
                        persona=persona[i], own_rating=int(cur[i]),
                        own_statement=statement[i], other_rating=int(cur[j]),
                        other_statement=statement[j], condition=condition,
                        memory=[s[i] for s in statements[-memory_depth:]],
                        topic=topic, scale_low=scale_low, scale_high=scale_high,
                        reverse_scale=reverse_scale,
                    )))

        replies = _run_turns(backend, indexed_turns, concurrency)
        for i, (r, s) in replies.items():
            j = partner.get(i)
            if isinstance(j, int) and abs(cur[i] - cur[j]) / SCALE >= eps and r == cur[i]:
                unmoved_far += 1
            new[i] = r
            statement[i] = s
            updates.append({
                "round": t + 1,
                "agent": i,
                "partner": j if isinstance(j, int) else None,
                "partners": j if isinstance(j, list) else None,
                "own_before": int(cur[i]),
                "other_before": None if not isinstance(j, int) else int(cur[j]),
                "group_before": (
                    [int(cur[k]) for k in j] if isinstance(j, list) else None
                ),
                "after": int(r),
            })
        ratings[t + 1] = new
        statements.append(list(statement))

    return SocietyResult(
        ratings=ratings,
        statements=statements,
        calls=getattr(backend, "calls", 0),
        unmoved_far_pairs=unmoved_far,
        blocked_pairs=blocked,
        encounters=encounters,
        memory_depth=memory_depth,
        extras={"updates": updates, "reverse_scale": reverse_scale},
    )
