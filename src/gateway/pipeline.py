"""Turning an engine plus labelled tasks into calibration records."""

from __future__ import annotations

from dataclasses import dataclass

from gateway.engines.base import Engine
from gateway.policy import consensus
from gateway.tasks import Task
from gateway.types import CalibrationRecord, Proposal


@dataclass(frozen=True, slots=True)
class ScoredTask:
    """A task, the engine's consensus view of it, and whether it was right."""

    task: Task
    proposal: Proposal

    @property
    def is_error(self) -> bool:
        """Whether the modal call differs from the labelled correct call."""
        return self.proposal.call.key() != self.task.correct.key()

    def to_record(self) -> CalibrationRecord:
        """Reduce to the pair calibration needs."""
        return CalibrationRecord(score=self.proposal.score, is_error=self.is_error)


def score_tasks(engine: Engine, tasks: list[Task], n_samples: int) -> list[ScoredTask]:
    """Run the engine over every task and score its consensus."""
    return [ScoredTask(task=t, proposal=consensus(engine.sample(t, n_samples))) for t in tasks]


def to_records(scored: list[ScoredTask]) -> list[CalibrationRecord]:
    """Project scored tasks down to calibration records."""
    return [s.to_record() for s in scored]
