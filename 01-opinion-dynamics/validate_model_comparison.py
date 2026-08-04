"""Free validation checks for the paired multi-model experiment additions."""

import numpy as np

from llm_backend import MockBackend, Turn, render_prompt
from llm_society import make_schedule, run_society
from metrics import (
    bimodality_coefficient,
    dispersion,
    largest_cluster_share,
    mean_pairwise_disagreement,
)
from run_model_comparison import hk_reference_trajectory, pairwise_reference_trajectory

checks = []


def check(name, ok, detail=""):
    checks.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")


print("Frozen paired design")
s0a = make_schedule(N=24, rounds=10, seed=7)
s0b = make_schedule(N=24, rounds=10, seed=7)
s1 = make_schedule(N=24, rounds=10, seed=8)
check("same seed gives byte-equivalent schedules", s0a == s0b)
check("different seeds change assignments/pairings", s0a != s1)
initial = np.asarray(s0a.initial_ratings)
check("balanced initial opinions have mean 0.5", abs(initial.mean() - 50) < 0.1,
      f"mean={initial.mean():.2f}")
check("each round pairs every agent exactly once",
      all(sorted(i for pair in pairs for i in pair) == list(range(24))
          for pairs in s0a.pairings))

print("\nScale-direction control")
normal = Turn("a nurse", 20, "My view.", 80, "Their view.", "baseline",
              topic="the proposal", scale_low="opposed", scale_high="in favour")
reversed_turn = Turn(**{**normal.__dict__, "reverse_scale": True})
_, normal_prompt = render_prompt(normal)
system_reversed, reversed_prompt = render_prompt(reversed_turn)
check("canonical 20 displays as 20 normally", "20/100" in normal_prompt)
check("canonical 20 displays as 80 when reversed", "80/100" in reversed_prompt)
check("reversed labels follow the displayed endpoints",
      "0 means in favour and 100 means opposed" in system_reversed)
check("display-to-canonical mapping is involutive",
      reversed_turn.canonical(reversed_turn.displayed(23)) == 23)

print("\nSolo and update-log controls")
solo_stubborn = run_society(MockBackend("stubborn"), N=24, rounds=10,
                            condition="solo", schedule=s0a)
check("solo stubborn control does not move",
      np.array_equal(solo_stubborn.ratings[0], solo_stubborn.ratings[-1]))
solo_attractor = run_society(MockBackend("attractor", mu=0.25, target=0.85),
                             N=24, rounds=10, condition="solo", schedule=s0a)
check("solo attractor reveals model-prior drift",
      solo_attractor.ratings[-1].mean() > solo_attractor.ratings[0].mean() + 25,
      f"mean {solo_attractor.ratings[0].mean():.1f}->{solo_attractor.ratings[-1].mean():.1f}")
social = run_society(MockBackend("dw"), N=24, rounds=10,
                     condition="baseline", schedule=s0a)
updates = social.extras["updates"]
check("social update log has N records per round", len(updates) == 24 * 10,
      f"records={len(updates)}")
check("social updates preserve partner IDs", all(u["partner"] is not None for u in updates))
check("solo updates mark partner as absent",
      all(u["partner"] is None for u in solo_stubborn.extras["updates"]))

print("\nHK-like group protocol")
hk_prompt_turn = Turn(
    "a nurse", 50, "My view.", None, None, "hk_group",
    group_opinions=[(42, "First view."), (61, "Second view.")],
)
_, hk_prompt = render_prompt(hk_prompt_turn)
check("HK prompt exposes every selected group opinion",
      "42/100" in hk_prompt and "61/100" in hk_prompt)
hk_social = run_society(MockBackend("stubborn"), N=24, rounds=1,
                        condition="hk_group", eps=0.2, schedule=s0a)
hk_updates = hk_social.extras["updates"]
expected_exposures = sum(
    1 for i in range(24) for j in range(24)
    if i != j and abs(initial[i] - initial[j]) / 100 <= 0.2
)
check("HK protocol updates every agent synchronously", len(hk_updates) == 24)
check("HK protocol records directed bounded-confidence exposures",
      hk_social.encounters == expected_exposures,
      f"exposures={hk_social.encounters}")
check("HK group log distinguishes multiple partners",
      all(u["partner"] is None and u["partners"] is not None for u in hk_updates))

print("\nOutcome metrics")
x = np.array([0.1, 0.1, 0.9, 0.9])
check("pairwise disagreement includes between-camp distances",
      abs(mean_pairwise_disagreement(x) - 0.5333333333) < 1e-6)
check("dispersion is zero at exact consensus", dispersion(np.ones(10) * 0.4) == 0)
check("empty samples have no largest cluster", largest_cluster_share([]) == 0)
check("bimodality requires at least four observations",
      np.isnan(bimodality_coefficient([0.1, 0.5, 0.9])))

print("\nClassical reference panel")
dw_traj = pairwise_reference_trajectory(s0a, rounds=10, eps=0.2)
gossip_traj = pairwise_reference_trajectory(s0a, rounds=10, eps=2.0)
hk_traj = hk_reference_trajectory(s0a, rounds=10, eps=0.2)
check("all reference trajectories share the same initial ratings",
      np.allclose(dw_traj[0], gossip_traj[0]) and np.allclose(dw_traj[0], hk_traj[0]))
check("reference trajectories preserve requested shape",
      dw_traj.shape == gossip_traj.shape == hk_traj.shape == (11, 24))
check("unbounded gossip converges more than bounded DW",
      dispersion(gossip_traj[-1] / 100) < dispersion(dw_traj[-1] / 100))

print(f"\n{sum(checks)}/{len(checks)} checks passed")
raise SystemExit(0 if all(checks) else 1)
