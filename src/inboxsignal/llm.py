"""One place for every Claude API call: structured output, cost and a local cache.

- Credentials: ANTHROPIC_API_KEY (or an `ant auth login` profile); never in code.
- Output: client.messages.parse(...) with a Pydantic schema, so replies are validated.
- Cache: data/llm_cache/ (gitignored, it holds email text). Re-running a script
  with the same model and prompt costs nothing.
- Cost: every call returns its token usage; `Spend` adds it up in dollars.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel

CACHE_DIR = Path("data/llm_cache")
DEFAULT_MODEL = "claude-opus-5-5"
FAST_MODEL = "claude-haiku-5-5"

# USD per 1M tokens (input, output), Anthropic first-party prices as of 2026-11.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


class LLMError(RuntimeError):
    pass


@dataclass
class Spend:
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    by_model: dict[str, list[int]] = field(default_factory=dict)

    def add(self, model: str, usage: dict, cached: bool) -> None:
        self.calls += 1
        if cached:
            self.cached_calls += 1
            return
        self.input_tokens += usage["input_tokens"]
        self.output_tokens += usage["output_tokens"]
        tally = self.by_model.setdefault(model, [0, 0])
        tally[0] += usage["input_tokens"]
        tally[1] += usage["output_tokens"]

    @property
    def dollars(self) -> float:
        total = 0.0
        for model, (inp, out) in self.by_model.items():
            if model not in PRICES:
                raise LLMError(f"no price for {model}; add it to llm.PRICES")
            pin, pout = PRICES[model]
            total += inp / 1e6 * pin + out / 1e6 * pout
        return total


def cost_per_call(model: str, usage: dict) -> float:
    pin, pout = PRICES[model]
    return usage["input_tokens"] / 1e6 * pin + usage["output_tokens"] / 1e6 * pout


def make_client():
    import anthropic

    load_dotenv()
    return anthropic.Anthropic()


def _cache_key(model: str, system: str, user: str, schema: type[BaseModel], effort: str) -> str:
    payload = json.dumps(
        {
            "model": model,
            "system": system,
            "user": user,
            "schema": schema.model_json_schema(),
            "effort": effort,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def structured_call[T: BaseModel](
    client: Any,
    *,
    model: str,
    system: str,
    user: str,
    schema: type[T],
    max_tokens: int = 2048,
    effort: str = "medium",
    cache_dir: Path | None = CACHE_DIR,
    spend: Spend | None = None,
) -> T:
    """Ask Claude for one object matching `schema`. Uses the cache when possible."""
    key = _cache_key(model, system, user, schema, effort)
    path = cache_dir / f"{key}.json" if cache_dir else None
    if path and path.exists():
        cached = json.loads(path.read_text())
        if spend:
            spend.add(model, cached["usage"], cached=True)
        return schema.model_validate(cached["output"])

    import anthropic

    try:
        response = client.messages.parse(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort},
            output_format=schema,
        )
    except anthropic.APIStatusError as e:
        raise LLMError(f"API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise LLMError("could not reach the Claude API") from e

    if response.stop_reason == "refusal":
        raise LLMError("model declined this request")
    if response.stop_reason == "max_tokens":
        raise LLMError("reply hit max_tokens; raise the limit")
    parsed = response.parsed_output
    if parsed is None:
        raise LLMError("reply did not match the schema")

    usage = {
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }
    if spend:
        spend.add(model, usage, cached=False)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"output": parsed.model_dump(), "usage": usage, "model": model}))
    return parsed
