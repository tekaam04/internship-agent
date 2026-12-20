"""pricing.py - Gemini list prices, used by the usage ledger.

Prices are USD per 1M tokens on the paid tier (Standard, not Batch or Flex).
Output prices include thinking tokens. A model missing here costs None, so a
report says "price unknown" instead of showing $0.
"""
from __future__ import annotations

# Google AI for Developers, Gemini API pricing page, paid tier.
# Checked 2026-11-28 and again 2026-12-19 (no change).
PRICES = {"gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
          "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
          "gemini-embedding-001": {"input": 0.15, "output": 0.0}}
PRICE_SOURCE = ("ai.google.dev/gemini-api/docs/pricing, paid tier, USD per 1M tokens, "
                "checked 2026-11-28")


def cost_usd(model: str | None, input_tokens: int | None, output_tokens: int | None) -> float | None:
    """cost_usd - list-price cost of a number of tokens.

    Parameters:
        model (str | None): The Gemini model name.
        input_tokens (int | None): Prompt tokens.
        output_tokens (int | None): Output tokens, thinking tokens included.

    Returns:
        float | None: Cost in USD, or None if the model has no listed price or
        the input token count is unknown.
    """
    price = PRICES.get(model or "")
    if not price or input_tokens is None:
        return None
    return (input_tokens * price["input"] + (output_tokens or 0) * price["output"]) / 1_000_000
