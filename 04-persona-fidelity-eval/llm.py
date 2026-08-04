"""Thin OpenAI-compatible chat client with retry/backoff + cost tracking.
Same pattern as 01-opinion-dynamics/llm_backend.py's OpenAICompatBackend,
without the opinion-dynamics Turn coupling.

Default endpoint: Together AI (TOGETHER_API_KEY), same as Project 1.
"""

from __future__ import annotations

import os
import time


class Chat:
    DEFAULT_BASE_URL = "https://api.together.xyz/v1"

    def __init__(self, model: str, env_var: str = "TOGETHER_API_KEY",
                 base_url: str | None = None, max_retries: int = 3,
                 temperature: float = 1.0, max_tokens: int = 30):
        from openai import OpenAI
        key = os.environ.get(env_var)
        if not key:
            raise RuntimeError(
                f"{env_var} not set. PowerShell bridge if set via setx after shell start:\n"
                f"  $env:{env_var} = [Environment]::GetEnvironmentVariable('{env_var}','User')")
        self.client = OpenAI(api_key=key, base_url=base_url or self.DEFAULT_BASE_URL)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.max_retries = max_retries
        self.calls = self.retries = self.failures = 0
        self.prompt_tokens = self.completion_tokens = 0

    def __call__(self, messages: list[dict], max_tokens: int | None = None) -> str | None:
        """Returns the reply text, or None after exhausting retries (callers
        must count Nones — never silently absorb them)."""
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages,
                    temperature=self.temperature,
                    max_tokens=max_tokens or self.max_tokens)
                self.calls += 1
                if r.usage:
                    self.prompt_tokens += r.usage.prompt_tokens
                    self.completion_tokens += r.usage.completion_tokens
                return r.choices[0].message.content
            except Exception:
                if attempt == self.max_retries:
                    self.failures += 1
                    return None
                self.retries += 1
                time.sleep(delay)
                delay *= 2

    def stats(self) -> dict:
        return {"calls": self.calls, "retries": self.retries,
                "failures": self.failures, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}
