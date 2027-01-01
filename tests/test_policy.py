"""Tests for consensus scoring and the accept/escalate decision."""

from __future__ import annotations

import pytest

from gateway.policy import consensus, decide
from gateway.types import Decision, Proposal, ToolCall

CART = ToolCall(tool="cart-tool", args={"query": "shea butter"})
CHECKOUT = ToolCall(tool="checkout-tool", args={"query": "shea butter"})
CART_OTHER = ToolCall(tool="cart-tool", args={"query": "kente cloth"})


class TestToolCallKey:
    def test_same_tool_different_args_disagree(self) -> None:
        assert CART.key() != CART_OTHER.key()

    def test_arg_order_does_not_matter(self) -> None:
        a = ToolCall(tool="t", args={"x": 1, "y": 2})
        b = ToolCall(tool="t", args={"y": 2, "x": 1})
        assert a.key() == b.key()

    def test_no_args_is_representable(self) -> None:
        assert ToolCall(tool="vesoko-logout", args={}).key() == "vesoko-logout()"


class TestConsensus:
    def test_unanimous_scores_one(self) -> None:
        result = consensus([CART] * 5)
        assert result.score == 1.0
        assert result.n_agree == 5
        assert result.call == CART

    def test_majority_wins(self) -> None:
        result = consensus([CART, CART, CART, CHECKOUT])
        assert result.call == CART
        assert result.score == pytest.approx(0.75)

    def test_tie_breaks_deterministically(self) -> None:
        first = consensus([CART, CHECKOUT])
        second = consensus([CHECKOUT, CART])
        assert first.call == second.call

    def test_rejects_empty(self) -> None:
        with pytest.raises(ValueError, match="at least one sample"):
            consensus([])


class TestDecide:
    @pytest.mark.parametrize(
        ("score", "threshold", "expected"),
        [
            (0.9, 0.8, Decision.ACT),
            (0.8, 0.8, Decision.ACT),  # boundary is inclusive
            (0.7, 0.8, Decision.ESCALATE),
            (1.0, 1.0 + 1e-9, Decision.ESCALATE),  # abstain-always sentinel
        ],
    )
    def test_threshold_boundary(self, score: float, threshold: float, expected: Decision) -> None:
        proposal = Proposal(call=CART, score=score, n_samples=10, n_agree=int(score * 10))
        assert decide(proposal, threshold, 0.1, "abc").decision is expected

    def test_carries_provenance(self) -> None:
        proposal = Proposal(call=CART, score=0.9, n_samples=10, n_agree=9)
        result = decide(proposal, 0.5, 0.1, "deadbeef")
        assert result.artifact_id == "deadbeef"
        assert result.alpha == 0.1
        assert result.threshold == 0.5
