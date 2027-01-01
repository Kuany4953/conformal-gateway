"""The engine-agnostic decision core.

Everything here is pure: it takes samples an engine already produced and
returns a decision. That is what lets the deterministic mock engine exercise
every branch in CI while the same code path serves real Claude traffic.
"""

from __future__ import annotations

from collections import Counter

from gateway.types import Decision, GatewayDecision, Proposal, ToolCall


def consensus(samples: list[ToolCall]) -> Proposal:
    """Reduce repeated samples to a modal call and a self-consistency score.

    The score is the share of samples agreeing with the most common call.
    Self-consistency is used because it needs no token log-probabilities and
    so works against any hosted model API.

    Ties are broken by the canonical key, so the result is deterministic.
    """
    if not samples:
        raise ValueError("consensus requires at least one sample")

    counts = Counter(call.key() for call in samples)
    best_key, n_agree = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    modal = next(call for call in samples if call.key() == best_key)

    return Proposal(
        call=modal,
        score=n_agree / len(samples),
        n_samples=len(samples),
        n_agree=n_agree,
    )


def decide(
    proposal: Proposal,
    threshold: float,
    alpha: float,
    artifact_id: str,
) -> GatewayDecision:
    """Act when the consensus score clears the calibrated threshold.

    An infeasible calibration yields a threshold above 1.0, which no score can
    reach, so the gateway escalates everything. That is the intended failure
    mode: when the evidence cannot license autonomy, a human decides.
    """
    action = Decision.ACT if proposal.score >= threshold else Decision.ESCALATE
    return GatewayDecision(
        decision=action,
        proposal=proposal,
        alpha=alpha,
        threshold=threshold,
        artifact_id=artifact_id,
    )
