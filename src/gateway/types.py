"""Core domain types, shared by every engine and the policy core."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class Decision(StrEnum):
    """What the gateway decided to do with a proposed tool call."""

    ACT = "act"
    ESCALATE = "escalate"


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A single proposed tool invocation."""

    tool: str
    args: dict[str, Any]

    def key(self) -> str:
        """Canonical identity used for consensus voting.

        Args participate in the key so that the same tool with different
        arguments counts as disagreement, not agreement.
        """
        items = sorted((k, str(v)) for k, v in self.args.items())
        rendered = ",".join(f"{k}={v}" for k, v in items)
        return f"{self.tool}({rendered})"


@dataclass(frozen=True, slots=True)
class Proposal:
    """The consensus view of an engine's k samples for one request."""

    call: ToolCall
    score: float
    n_samples: int
    n_agree: int


@dataclass(frozen=True, slots=True)
class GatewayDecision:
    """The gateway's final, auditable answer for one request."""

    decision: Decision
    proposal: Proposal
    alpha: float
    threshold: float
    artifact_id: str


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    """One labelled calibration point: how confident, and was it right."""

    score: float
    is_error: bool
