"""Prometheus instrumentation.

Deliberately small: the decision counter split by outcome and budget, the
score distribution, and the live threshold. Those three answer the operational
question this system exists to answer -- how much autonomy is a given risk
budget actually buying.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

DECISIONS = Counter(
    "gateway_decisions_total",
    "Gateway decisions, by outcome and requested risk budget.",
    labelnames=("decision", "alpha"),
)

SCORES = Histogram(
    "gateway_consensus_score",
    "Self-consistency score of the modal tool call.",
    buckets=(0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

THRESHOLD = Gauge(
    "gateway_threshold",
    "Calibrated acceptance threshold currently in force, by risk budget.",
    labelnames=("alpha",),
)

CALIBRATION_SIZE = Gauge(
    "gateway_calibration_records",
    "Number of records behind the active calibration, by risk budget.",
    labelnames=("alpha",),
)


REDACTIONS = Counter(
    "gateway_redactions_total",
    "Structured identifiers removed before the model saw them, by kind.",
    labelnames=("kind",),
)


def record_redactions(counts: dict[str, int]) -> None:
    """Observe identifiers stripped from one request."""
    for kind, n in counts.items():
        REDACTIONS.labels(kind=kind).inc(n)


def record_decision(decision: str, alpha: float, score: float) -> None:
    """Observe one served decision."""
    DECISIONS.labels(decision=decision, alpha=f"{alpha:g}").inc()
    SCORES.observe(score)


def record_calibration(alpha: float, threshold: float, n_records: int) -> None:
    """Publish the active calibration for a budget."""
    THRESHOLD.labels(alpha=f"{alpha:g}").set(threshold)
    CALIBRATION_SIZE.labels(alpha=f"{alpha:g}").set(n_records)
