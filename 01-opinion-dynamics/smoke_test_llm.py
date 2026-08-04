"""Phase 3 -- first REAL LLM run. Small, cheap, diagnostic.

Purpose is not to produce a finding. It is to answer three questions before
committing to the grid:
  1. Does the model return the requested JSON? (small open models often don't)
  2. Do agents actually move, or does the whole society sit still?
  3. What does a run cost, measured rather than estimated?

Requires an OpenAI-compatible API key in the environment. Set it in your
shell -- never hard-code it here, and never paste it into a chat:
    $env:TOGETHER_API_KEY = "..."      # PowerShell, current session
    setx TOGETHER_API_KEY "..."        # PowerShell, persistent (new shells)

Run: uv run python -u smoke_test_llm.py --model <id> --n 12 --rounds 5
"""

import argparse
import os
import sys

import numpy as np

from llm_backend import OpenAICompatBackend
from llm_society import run_society
from metrics import UNIFORM_STD, dispersion

# Small serverless instruct model, confirmed reachable on this account.
# (The 8B-Instruct-Turbo is non-serverless here; Qwen2.5-7B is the cheap
# serverless equivalent. Llama-3.3-70B-Instruct-Turbo is the stronger
# cross-check model for the eventual headline run.)
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct-Turbo"
PRICE_PER_MTOK = 0.30  # Together Qwen2.5-7B Turbo, USD per 1M tokens

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--base-url", default=OpenAICompatBackend.DEFAULT_BASE_URL)
p.add_argument("--env-var", default="TOGETHER_API_KEY")
p.add_argument("--n", type=int, default=12)
p.add_argument("--rounds", type=int, default=5)
p.add_argument("--condition", default="baseline",
               choices=["baseline", "bias", "filtered"])
p.add_argument("--eps", type=float, default=0.2)
p.add_argument("--list-models", action="store_true",
               help="print available model ids and exit")
args = p.parse_args()

if not os.environ.get(args.env_var):
    sys.exit(
        f"{args.env_var} is not set.\n"
        f"  PowerShell (this session): $env:{args.env_var} = \"your-key\"\n"
        f"  PowerShell (persistent):   setx {args.env_var} \"your-key\"\n"
        f"Then re-run. Do not paste the key into a chat or commit it."
    )

backend = OpenAICompatBackend(
    model=args.model, base_url=args.base_url, env_var=args.env_var
)

# Verify the model id exists before spending anything on a doomed run.
try:
    available = sorted(m.id for m in backend.client.models.list().data)
except Exception as e:
    print(f"warning: could not list models ({type(e).__name__}); continuing")
    available = []

if args.list_models:
    for m in available:
        print(m)
    raise SystemExit(0)

if available and args.model not in available:
    near = [m for m in available if any(
        t in m.lower() for t in ("llama-3", "qwen2.5", "mistral-7b"))][:15]
    sys.exit(f"model {args.model!r} not in catalogue.\nCandidates:\n  "
             + "\n  ".join(near) + "\nRe-run with --model <id>")

calls = args.rounds * (args.n // 2) * 2
print(f"model      : {args.model}")
print(f"society    : N={args.n}, rounds={args.rounds}, condition={args.condition}")
print(f"budget     : up to {calls} calls\n")

res = run_society(backend, N=args.n, rounds=args.rounds,
                  condition=args.condition, eps=args.eps, rng=0)

start, final = res.ratings[0] / 100, res.opinions01
print("Opinion trajectory (dispersion per round, 0.289 = untouched uniform):")
for t, row in enumerate(res.ratings):
    print(f"  round {t}: dispersion {dispersion(row / 100):.3f}  "
          f"ratings {sorted(row.tolist())}")

moved = int(np.sum(res.ratings[0] != res.ratings[-1]))
print(f"\nDiagnostics")
print(f"  agents that moved at all : {moved}/{args.n}")
print(f"  dispersion  start -> end : {dispersion(start):.3f} -> {dispersion(final):.3f}"
      f"  (uniform {UNIFORM_STD:.3f})")
print(f"  successful calls         : {backend.calls}")
print(f"  retries (recovered)      : {backend.retries}")
print(f"  API errors (gave up)     : {backend.errors}")
if backend.last_error:
    print(f"  last error seen          : {backend.last_error}")
print(f"  clean-JSON failures      : {backend.parse_failures}"
      f"  ({backend.parse_failures / max(backend.calls, 1):.0%})")
print(f"  tokens in / out          : {backend.in_tokens} / {backend.out_tokens}")

rate = PRICE_PER_MTOK / 1e6
cost = (backend.in_tokens + backend.out_tokens) * rate
per_call = cost / max(backend.calls, 1)
print(f"  cost @ ${PRICE_PER_MTOK}/M          : ~${cost:.4f} "
      f"(~${per_call * 200:.3f} per 200-call run)")

print("\nSample final statements (check the persona is being played):")
for i in range(min(4, args.n)):
    print(f"  agent {i} ({res.ratings[-1][i]}/100): {res.statements[-1][i][:110]}")

if backend.errors:
    print("\nNOTE: API errors fell back to 'agent did not move', which is "
          "indistinguishable from stubbornness in the metrics. Investigate "
          "before trusting any run with errors > 0.")
