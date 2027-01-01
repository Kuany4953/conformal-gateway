"""A deterministic engine, for CI and for benchmarking the policy itself.

The simulator is not decoration. A real model gives you one sample path and no
ground truth about when it is wrong; here the latent difficulty of each task
drives both how often the correct call is sampled and therefore how much the
samples agree. That reproduces the property calibration has to cope with:
agreement is an informative but imperfect signal, and a model can be
confidently wrong. A simulator where agreement implied correctness would make
every threshold look safe.
"""

from __future__ import annotations

import hashlib
import random

from gateway.tasks import Task
from gateway.types import ToolCall


def _seeded(seed: int, task_id: str) -> random.Random:
    """A generator fixed by the pair, so runs reproduce exactly."""
    digest = hashlib.sha256(f"{seed}:{task_id}".encode()).digest()
    # S311: reproducibility is the requirement here, not unpredictability.
    # This seeds a simulator, never a secret.
    return random.Random(int.from_bytes(digest[:8], "big"))  # noqa: S311


class MockEngine:
    """Samples the correct call with probability tied to task difficulty."""

    def __init__(self, seed: int = 0, floor: float = 0.05) -> None:
        """
        Args:
            seed: Fixes the whole run.
            floor: Smallest per-sample probability of the correct call, so
                even the hardest tasks are not deterministically wrong.
        """
        if not 0.0 <= floor < 1.0:
            raise ValueError(f"floor must lie in [0, 1), got {floor}")
        self._seed = seed
        self._floor = floor

    @property
    def name(self) -> str:
        """Identifier recorded in artifacts."""
        return f"mock(seed={self._seed})"

    def sample(self, task: Task, n_samples: int) -> list[ToolCall]:
        """Draw ``n_samples`` calls for ``task``."""
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        rng = _seeded(self._seed, task.task_id)
        p_correct = max(self._floor, 1.0 - task.difficulty)
        return [
            task.correct if rng.random() < p_correct else task.distractor
            for _ in range(n_samples)
        ]
