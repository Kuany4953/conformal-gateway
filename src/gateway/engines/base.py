"""The engine boundary.

An engine samples a proposed tool call ``n`` times for one request. Nothing
else in the system knows whether those samples came from a real model or a
simulator, which is what keeps the policy core testable without network
access.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from gateway.tasks import Task
from gateway.types import ToolCall


@runtime_checkable
class Engine(Protocol):
    """Produces repeated samples for a single request."""

    @property
    def name(self) -> str:
        """Short identifier recorded in calibration artifacts."""
        ...

    def sample(self, task: Task, n_samples: int) -> list[ToolCall]:
        """Return ``n_samples`` independently sampled tool calls."""
        ...
