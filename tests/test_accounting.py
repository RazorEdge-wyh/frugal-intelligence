"""Accounting invariants: once-only billing and full-system coverage."""

from frugal.accounting import TokenLedger
from frugal.types import Price


def test_once_only_counting():
    l = TokenLedger()
    l.add("model_input", 100)
    l.add("model_output", 0, 50)
    l.add("retrieval", 80)      # information injected into model_input
    l.add("skill", 30)          # information injected into model_input
    l.add("tool", 10)           # information injected into model_input
    l.add("router", 12)         # separate control call
    l.add("verification", 0, 20)  # separate verification call
    assert l.strict_tokens == 100 + 50 + 12 + 20
    assert l.model_tokens == 150
    assert l.control_tokens == 32
    assert l.attributed_tokens == 120
    assert l.usage.total == l.strict_tokens
    assert l.usage.attributed_tokens == 120
    assert len(l.events) == 4  # only counted events produce trace events


def test_cached_tokens_and_price():
    price = Price(input_per_m=1_000_000, output_per_m=2_000_000, cached_input_per_m=100_000)
    l = TokenLedger(price=price)
    l.add("model_input", 100, cached_tokens=40)
    l.add("model_output", 0, 10)
    assert l.strict_tokens == 110
    assert l.cached_tokens == 40
    assert abs(l.cost_usd - (60 * 1.0 + 40 * 0.1 + 10 * 2.0)) < 1e-9


def test_per_entry_price_for_escalation():
    cheap = Price(input_per_m=100_000, output_per_m=100_000)
    expensive = Price(input_per_m=1_000_000, output_per_m=1_000_000)
    l = TokenLedger(price=cheap)
    l.add("model_input", 10, price=cheap)
    l.add("model_input", 10, price=expensive)
    # 10 tokens * $0.1 + 10 tokens * $1.0 = $11.00
    assert abs(l.cost_usd - 11.0) < 1e-9
    assert l.strict_tokens == 20


def test_output_weight():
    l = TokenLedger(output_weight=3.0)
    l.add("model_input", 10)
    l.add("model_output", 0, 5)
    assert l.strict_tokens == 15
    assert l.weighted_tokens == 25


def test_unknown_category_rejected():
    l = TokenLedger()
    try:
        l.add("magic_free_tokens", 100)
    except ValueError:
        return
    raise AssertionError("unknown category should raise ValueError")
