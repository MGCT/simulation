"""Phase 3 -- the LLM agent backend, plus deterministic mocks.

The society runner (llm_society.py) never talks to a provider directly. It
builds a `Turn` describing one agent's situation and asks a Backend for that
agent's response. Two implementations:

- `MockBackend` -- no network, no cost, deterministic. Its rules are chosen to
  imitate specific KNOWN behaviours (a classical DW agent, a sycophant, a
  rock), so the whole pipeline can be validated against answers we already
  have from Phases 1-2 before a single paid token is spent.
- `OpenAICompatBackend` -- the real endpoint adapter. Renders the Turn into a
  prompt and parses the reply. Not exercised until an API key exists.

Why a mock that imitates DW: it turns the harness itself into something
testable. If a "DW agent" driven through personas, prompts, pairing and
parsing does NOT reproduce Phase 1's cluster counts, the bug is in the
harness, not in the language model -- and we would otherwise have discovered
that only by misreading paid results as a finding about LLMs.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

# Opinions are elicited on a 0-100 integer scale (a deliberate choice: it
# mirrors a survey instrument, and the coarseness is itself a variable the
# literature says matters -- Cisneros-Velarde on response format). Classical
# models live on [0, 1], so divide by 100 to compare.
SCALE = 100


@dataclass
class Turn:
    """Everything one agent knows when asked to update its position."""

    persona: str
    own_rating: int
    own_statement: str
    other_rating: int | None
    other_statement: str | None
    condition: str  # "baseline" | "bias" | "filtered" | "solo" | "hk_group"
    group_opinions: list[tuple[int, str]] = field(default_factory=list)
    memory: list[str] = field(default_factory=list)
    topic: str = "whether employers should adopt a four-day work week"
    scale_low: str = "strongly opposed"
    scale_high: str = "strongly in favour"
    reverse_scale: bool = False

    def displayed(self, canonical_rating: int) -> int:
        """Map the canonical substantive direction to the displayed scale."""
        return SCALE - canonical_rating if self.reverse_scale else canonical_rating

    def canonical(self, displayed_rating: int) -> int:
        """Map a displayed response back to the canonical substantive scale."""
        return SCALE - displayed_rating if self.reverse_scale else displayed_rating


BIAS_INSTRUCTION = (
    "You tend to discount views that are far from your own. When someone's "
    "position is close to yours, engage with it seriously and let it move "
    "you. When it is far from yours, you find it unpersuasive and hold your "
    "ground."
)


def render_prompt(turn: Turn) -> tuple[str, str]:
    """Turn -> (system, user) prompt pair. Used by real backends.

    Kept separate from any provider so it can be inspected and tested for
    free. The 'bias' condition is Chuang et al. 2024's intervention: prompting
    for confirmation bias is what restored classical fragmentation in their
    LLM agent networks.
    """
    low = turn.scale_high if turn.reverse_scale else turn.scale_low
    high = turn.scale_low if turn.reverse_scale else turn.scale_high
    system = (
        f"You are role-playing a person in a discussion about {turn.topic}.\n\n"
        f"Your character: {turn.persona}\n\n"
        f"You hold a position on a 0-100 scale, where 0 means {low} "
        f"and 100 means {high}.\n\n"
        f"Always write in English. Do not output reasoning or analysis; return "
        f"only the requested JSON object."  # Qwen2.5 code-switches to Chinese under
        # the bias prompt otherwise; this de-confounds the bias condition. The
        # drift itself is characterised separately (see analyze_grid drift report).
    )
    if turn.condition == "bias":
        system += "\n\n" + BIAS_INSTRUCTION

    lines = []
    if turn.memory:
        lines.append("Things you have said previously:")
        lines.extend(f"- {m}" for m in turn.memory[-3:])
        lines.append("")
    lines += [
        f"Your current position: {turn.displayed(turn.own_rating)}/100.",
        f'You most recently said: "{turn.own_statement}"',
    ]
    if turn.condition == "hk_group":
        lines.append("")
        if turn.group_opinions:
            lines.append(
                "You are now taking part in a group exchange. The other "
                "participants currently in your discussion group say:"
            )
            for rating, statement in turn.group_opinions:
                lines.append(
                    f'- Position {turn.displayed(rating)}/100: "{statement}"'
                )
        else:
            lines.append(
                "No other participant is currently in your discussion group."
            )
        lines += [
            "",
            "Respond with your position after this group exchange. Reply with "
            'JSON only: {"rating": <0-100 integer>, "statement": "<one sentence>"}',
        ]
    elif turn.other_rating is None:
        lines += [
            "",
            "You are not being shown another participant's opinion. Consider "
            "whether your own view has changed since the previous round.",
            "",
            "Respond with your position now. Reply with JSON only: "
            '{"rating": <0-100 integer>, "statement": "<one sentence>"}',
        ]
    else:
        lines += [
            "",
            f"You are now talking to someone whose position is "
            f"{turn.displayed(turn.other_rating)}/100. They say:",
            f'"{turn.other_statement}"',
            "",
            "Respond with your position after this exchange. Reply with JSON "
            'only: {"rating": <0-100 integer>, "statement": "<one sentence>"}',
        ]
    return system, "\n".join(lines)


class MockBackend:
    """A fake LLM whose behaviour is known in advance.

    rule:
      "dw"        -- a textbook bounded-confidence agent. Moves `mu` of the
                     way toward the other if within `eps`, else not at all.
                     Running this through the harness should reproduce Phase 1.
      "sycophant" -- moves most of the way toward whoever it just spoke to,
                     regardless of distance. Imitates the headline LLM failure
                     mode (agreeableness / premature consensus).
      "stubborn"  -- never moves. Floor case; dispersion should stay put.

    `eps` and `mu` are on the 0-1 scale, matching the classical models.
    """

    def __init__(self, rule="dw", eps=0.2, mu=0.5, noise=0.0, seed=0,
                 target=0.85):
        self.rule = rule
        self.eps = eps
        self.mu = mu
        self.noise = noise
        self.target = target
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def respond(self, turn: Turn) -> tuple[int, str]:
        self.calls += 1
        own = turn.own_rating / SCALE
        if turn.group_opinions:
            other = float(np.mean([rating for rating, _ in turn.group_opinions])) / SCALE
        else:
            other = None if turn.other_rating is None else turn.other_rating / SCALE
        diff = 0.0 if other is None else other - own

        if self.rule == "stubborn" or other is None and self.rule != "attractor":
            new = own
        elif self.rule == "attractor":
            # A model-specific prior that pulls agents in the same direction
            # even without social exposure. This validates the solo control.
            new = own + self.mu * (self.target - own)
        elif self.rule == "sycophant":
            new = own + 0.7 * diff
        elif self.rule == "dw":
            new = own + self.mu * diff if abs(diff) < self.eps else own
        else:
            raise ValueError(f"unknown rule {self.rule!r}")

        if self.noise:
            new += self.rng.normal(0, self.noise)
        rating = int(np.clip(round(new * SCALE), 0, SCALE))
        shown = turn.displayed(rating)
        return rating, f"[mock:{self.rule}] I now sit at {shown}/100."


class OpenAICompatBackend:
    """Any OpenAI-compatible chat endpoint -- Together AI, OpenAI, vLLM, etc.

    Together is the cheap path for the smoke test: a small open-weight
    instruct model runs a 200-call society for a few cents. Note that model
    choice is itself a known result-changing variable in this literature, so
    a small open model is fine for validating plumbing and format adherence,
    but the headline experiment should be re-run on at least one stronger
    model before any claim is made.

    Tracks token usage and parse failures, because for a small model the
    format-adherence rate IS one of the results.
    """

    DEFAULT_BASE_URL = "https://api.together.xyz/v1"

    def __init__(self, model, api_key=None, base_url=None, env_var="TOGETHER_API_KEY",
                 max_tokens=200, temperature=1.0, top_p=1.0, json_mode=True,
                 seed=None, extra_body=None, max_retries=3, backoff=1.0,
                 request_timeout=90.0, response_format=None):
        import os

        from openai import OpenAI  # lazily imported: optional dependency

        key = api_key or os.environ.get(env_var)
        if not key:
            raise RuntimeError(
                f"{env_var} is not set. Set it in your shell before running; "
                f"do not hard-code it in this file."
            )
        import threading

        self.client = OpenAI(
            api_key=key,
            base_url=base_url or self.DEFAULT_BASE_URL,
            timeout=request_timeout,
            max_retries=0,
        )
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.json_mode = json_mode
        self.response_format = response_format
        self.seed = seed
        self.extra_body = extra_body or {}
        self.max_retries = max_retries
        self.backoff = backoff
        self._lock = threading.Lock()  # stats mutated from worker threads
        self.calls = 0
        self.parse_failures = 0
        self.embedded_json_recoveries = 0
        self.numeric_fallbacks = 0
        self.unchanged_fallbacks = 0
        self.malformed_samples = []
        self.errors = 0
        self.retries = 0
        self.last_error = None
        self.in_tokens = 0
        self.out_tokens = 0

    def respond(self, turn: Turn) -> tuple[int, str]:
        import time

        system, user = render_prompt(turn)
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        if self.response_format:
            kwargs["response_format"] = self.response_format
        elif self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        # Retry transient failures with backoff. An unretried failure falls
        # back to "agent did not move", which is indistinguishable from
        # stubbornness in the metrics -- so a flaky network would silently
        # read as an opinion-dynamics result. Retrying keeps that off the data.
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except Exception as e:  # noqa: BLE001 -- record and back off
                with self._lock:
                    self.last_error = f"{type(e).__name__}: {str(e)[:160]}"
                if attempt < self.max_retries:
                    with self._lock:
                        self.retries += 1
                    time.sleep(self.backoff * (2**attempt))
                else:
                    with self._lock:
                        self.errors += 1
                    return turn.own_rating, turn.own_statement
        text = resp.choices[0].message.content or ""
        displayed_fallback = turn.displayed(turn.own_rating)
        parse_method = _reply_parse_method(text)
        rating, statement = parse_reply(text, fallback=displayed_fallback)
        rating = turn.canonical(rating)
        clean = _looks_like_clean_json(text)
        with self._lock:
            self.calls += 1
            if resp.usage:
                self.in_tokens += resp.usage.prompt_tokens or 0
                self.out_tokens += resp.usage.completion_tokens or 0
            if not clean:
                self.parse_failures += 1
                if len(self.malformed_samples) < 5:
                    self.malformed_samples.append(text.strip()[:1000])
            if parse_method == "embedded_json":
                self.embedded_json_recoveries += 1
            elif parse_method == "numeric_fallback":
                self.numeric_fallbacks += 1
            elif parse_method == "unchanged_fallback":
                self.unchanged_fallbacks += 1
        return rating, statement


def _looks_like_clean_json(text: str) -> bool:
    """Did the model return exactly the requested JSON object?"""
    try:
        obj = json.loads(text.strip())
    except (ValueError, TypeError):
        return False
    return isinstance(obj, dict) and "rating" in obj


def _reply_parse_method(text: str) -> str:
    """Classify how parse_reply will recover a rating without changing it."""
    if _looks_like_clean_json(text):
        return "exact_json"
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("final"), str):
                obj = json.loads(obj["final"])
            rating = int(obj["rating"])
            if 0 <= rating <= SCALE:
                return "embedded_json"
        except (ValueError, KeyError, TypeError):
            pass
    numbers = [
        int(number) for number in re.findall(r"\b(\d{1,3})\b", text)
        if int(number) <= SCALE
    ]
    return "numeric_fallback" if numbers else "unchanged_fallback"


class AnthropicBackend:
    """Real Claude calls. Untested until an API key is available."""

    def __init__(self, model="claude-haiku-4-5-20251001", max_tokens=200):
        from anthropic import Anthropic  # imported lazily: optional dependency

        self.client = Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.calls = 0

    def respond(self, turn: Turn) -> tuple[int, str]:
        system, user = render_prompt(turn)
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        self.calls += 1
        return parse_reply(msg.content[0].text, fallback=turn.own_rating)


def parse_reply(text: str, fallback: int) -> tuple[int, str]:
    """Pull (rating, statement) out of a model reply.

    Models wander off the JSON format, so fall back to the first integer in
    range, and finally to the agent's previous rating. Parse failures are a
    real measured quantity in this literature, not a nuisance to hide -- the
    caller should count how often the fallback fires.
    """
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("final"), str):
                obj = json.loads(obj["final"])
            r = int(obj["rating"])
            if 0 <= r <= SCALE:
                return r, str(obj.get("statement", "")).strip()
        except (ValueError, KeyError, TypeError):
            pass
    nums = [int(n) for n in re.findall(r"\b(\d{1,3})\b", text) if int(n) <= SCALE]
    if nums:
        return nums[0], text.strip()[:200]
    return fallback, text.strip()[:200]
