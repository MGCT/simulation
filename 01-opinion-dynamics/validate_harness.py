"""Phase 3 -- validate the LLM harness against known answers, for free.

The pipeline (personas -> prompts -> pairing -> parsing -> metrics) is a lot
of machinery sitting between the agent rule and the measured outcome. Before
paying for tokens, drive it with mock agents whose behaviour we already know
and check the harness recovers what Phases 1-2 established.

If a mock DW agent does not produce DW results here, the bug is in the
harness. Discovering that from paid runs would look exactly like "a finding
about language models".

Run: uv run python -u validate_harness.py
"""

import numpy as np

from llm_backend import SCALE, MockBackend, Turn, parse_reply, render_prompt
from llm_society import run_society
from metrics import UNIFORM_STD, dispersion, major_cluster_count

N, ROUNDS, SEEDS = 60, 40, 12
checks = []


def check(name, ok, detail):
    checks.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def sweep(rule, condition, eps=0.2, **kw):
    """Run SEEDS societies, return (mean dispersion, mean cluster count)."""
    d, c = [], []
    for s in range(SEEDS):
        r = run_society(MockBackend(rule=rule, eps=eps, seed=s), N=N,
                        rounds=ROUNDS, condition=condition, eps=eps, rng=s, **kw)
        d.append(dispersion(r.opinions01))
        c.append(major_cluster_count(r.opinions01))
    return float(np.mean(d)), float(np.mean(c))


print("Prompt rendering")
t = Turn(persona="a nurse", own_rating=30, own_statement="I lean against.",
         other_rating=70, other_statement="I lean for.", condition="bias",
         memory=["Earlier I said 25."])
sys_p, user_p = render_prompt(t)
check("bias condition injects the confirmation-bias instruction",
      "discount views that are far from your own" in sys_p, "found in system prompt")
sys_b, _ = render_prompt(Turn(**{**t.__dict__, "condition": "baseline"}))
check("baseline condition does NOT", "discount views" not in sys_b, "absent")
check("partner position appears in the user prompt", "70/100" in user_p, "found")
check("memory appears in the user prompt", "Earlier I said 25." in user_p, "found")

print("\nReply parsing (models wander off-format)")
cases = [
    ('{"rating": 62, "statement": "Shifted a bit."}', 62),
    ('Sure! {"rating": 40, "statement": "Held firm."} Hope that helps.', 40),
    ("I'd say about 55 out of 100 now.", 55),
]
for text, want in cases:
    got, _ = parse_reply(text, fallback=99)
    check(f"parses {text[:34]!r}...", got == want, f"got {got}, want {want}")
got, _ = parse_reply("no numbers at all here", fallback=41)
check("falls back to previous rating when unparseable", got == 41, f"got {got}")

print("\nHarness vs known answers (mock agents)")
# A mock DW agent driven through the full persona/prompt/pairing pipeline
# should reproduce the Phase 1 relationship between eps and outcome.
d_wide, c_wide = sweep("dw", "baseline", eps=0.5)
check("mock DW at eps=0.5 -> consensus (Phase 1: eps>0.5 always consensus)",
      d_wide < 0.05 and c_wide < 1.5,
      f"dispersion {d_wide:.3f}, clusters {c_wide:.1f}")

d_mid, c_mid = sweep("dw", "baseline", eps=0.2)
check("mock DW at eps=0.2 -> polarization, not consensus (Phase 1: ~2 camps)",
      1.5 <= c_mid <= 3.5 and d_mid > 0.08,
      f"dispersion {d_mid:.3f}, clusters {c_mid:.1f}")

d_narrow, c_narrow = sweep("dw", "baseline", eps=0.08)
check("mock DW at eps=0.08 -> fragmentation (more camps than at eps=0.2)",
      c_narrow > c_mid, f"clusters {c_narrow:.1f} vs {c_mid:.1f} at eps=0.2")

check("mock DW: narrower tolerance is monotonically more fragmented",
      d_narrow > d_mid > d_wide,
      f"dispersion {d_narrow:.3f} > {d_mid:.3f} > {d_wide:.3f}")

print("\nHarness detects the failure modes it is meant to measure")
d_syc, _ = sweep("sycophant", "baseline")
check("sycophant mock over-converges (the predicted LLM failure)",
      d_syc < 0.02, f"dispersion {d_syc:.3f} (vs mock DW at eps=0.2: {d_mid:.3f})")

d_rock, _ = sweep("stubborn", "baseline")
check("stubborn mock does not move (floor case)",
      abs(d_rock - UNIFORM_STD) < 0.05,
      f"dispersion {d_rock:.3f} vs uniform {UNIFORM_STD:.3f}")

# The "filtered" condition must impose bounded confidence on an agent that
# has none -- this is the control showing what a working mechanism looks like.
d_filt, c_filt = sweep("sycophant", "filtered", eps=0.2)
check("mechanical eps filter fragments even a sycophant",
      d_filt > d_syc + 0.05,
      f"dispersion {d_filt:.3f} filtered vs {d_syc:.3f} unfiltered")

print("\nBookkeeping")
r = run_society(MockBackend(rule="dw"), N=N, rounds=ROUNDS,
                condition="filtered", eps=0.2, rng=0)
expected_calls = 2 * r.encounters
check("one LLM call per agent per encounter (cost model)",
      r.calls == expected_calls, f"{r.calls} calls, {r.encounters} encounters")
check("filtered condition actually blocks distant pairs",
      r.blocked_pairs > 0, f"{r.blocked_pairs} pairs blocked")

r2 = run_society(MockBackend(rule="dw"), N=N, rounds=ROUNDS,
                 condition="baseline", eps=0.2, rng=0)
check("baseline condition blocks nothing", r2.blocked_pairs == 0,
      f"{r2.blocked_pairs} blocked")
check("initial opinions are uniform on the full scale",
      r2.ratings[0].min() < 15 and r2.ratings[0].max() > 85,
      f"range {r2.ratings[0].min()}-{r2.ratings[0].max()}")

print(f"\n{sum(checks)}/{len(checks)} checks passed")
raise SystemExit(0 if all(checks) else 1)
