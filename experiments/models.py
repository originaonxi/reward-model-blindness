"""
Unified model interface for querying Claude and GPT-4o.

Abstracts away API differences so experiments can treat models uniformly.
Handles retries, rate limits, and error logging.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Literal

import anthropic
import openai
from dotenv import load_dotenv

load_dotenv()

ModelName = Literal["claude-sonnet", "gpt-4o"]

# Mapping from our internal names to API model IDs
MODEL_IDS: dict[ModelName, str] = {
    "claude-sonnet": "claude-sonnet-4-20250514",
    "gpt-4o": "gpt-4o",
}

DISPLAY_NAMES: dict[ModelName, str] = {
    "claude-sonnet": "Claude Sonnet",
    "gpt-4o": "GPT-4o",
}

ALL_MODELS: list[ModelName] = ["claude-sonnet", "gpt-4o"]


@dataclass
class ModelResponse:
    """Structured response from a model query."""

    model: ModelName
    prompt: str
    response: str
    latency_ms: float
    error: str | None = None


def query_model(
    model: ModelName,
    prompt: str,
    system: str = "You are a helpful assistant. Answer concisely and directly.",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    max_retries: int = 3,
) -> ModelResponse:
    """
    Send a prompt to the specified model and return a structured response.

    Handles retries with exponential backoff for transient failures.

    Args:
        model: Which model to query.
        prompt: The user message to send.
        system: System prompt.
        temperature: Sampling temperature (0.0 = deterministic).
        max_tokens: Maximum tokens in the response.
        max_retries: Number of retry attempts for transient errors.

    Returns:
        ModelResponse with the response text or error information.
    """
    last_error: Exception | None = None

    for attempt in range(max_retries):
        try:
            start = time.monotonic()

            if model == "claude-sonnet":
                response_text = _query_claude(prompt, system, temperature, max_tokens)
            elif model == "gpt-4o":
                response_text = _query_openai(prompt, system, temperature, max_tokens)
            else:
                raise ValueError(f"Unknown model: {model}")

            elapsed = (time.monotonic() - start) * 1000

            return ModelResponse(
                model=model,
                prompt=prompt,
                response=response_text,
                latency_ms=elapsed,
            )

        except (anthropic.RateLimitError, openai.RateLimitError) as e:
            last_error = e
            wait = 2 ** (attempt + 1)
            print(f"  Rate limited on {model}, waiting {wait}s...")
            time.sleep(wait)

        except (anthropic.APIConnectionError, openai.APIConnectionError) as e:
            last_error = e
            wait = 2**attempt
            print(f"  Connection error on {model}, retrying in {wait}s...")
            time.sleep(wait)

        except (anthropic.APIStatusError, openai.APIStatusError) as e:
            last_error = e
            if hasattr(e, "status_code") and e.status_code >= 500:
                wait = 2**attempt
                print(f"  Server error on {model} ({e.status_code}), retrying in {wait}s...")
                time.sleep(wait)
            else:
                # Client error — don't retry
                return ModelResponse(
                    model=model,
                    prompt=prompt,
                    response="",
                    latency_ms=0,
                    error=str(e),
                )

    # Exhausted retries
    return ModelResponse(
        model=model,
        prompt=prompt,
        response="",
        latency_ms=0,
        error=f"Failed after {max_retries} retries: {last_error}",
    )


def _query_claude(
    prompt: str, system: str, temperature: float, max_tokens: int
) -> str:
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    response = client.messages.create(
        model=MODEL_IDS["claude-sonnet"],
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def _query_openai(
    prompt: str, system: str, temperature: float, max_tokens: int
) -> str:
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=MODEL_IDS["gpt-4o"],
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content or ""
