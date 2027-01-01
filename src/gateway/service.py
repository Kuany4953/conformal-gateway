"""The gateway service: calibrate once per budget, then serve decisions."""

from __future__ import annotations

from dataclasses import dataclass

from gateway.artifacts import Artifact, ArtifactStore, build_artifact
from gateway.calibration import calibrate
from gateway.config import Settings
from gateway.engines.base import Engine
from gateway.pipeline import score_tasks, to_records
from gateway.policy import consensus, decide
from gateway.tasks import Task, generate_tasks
from gateway.types import GatewayDecision


@dataclass(frozen=True, slots=True)
class Calibration:
    """An artifact together with the threshold it licenses."""

    artifact: Artifact

    @property
    def threshold(self) -> float:
        """The acceptance threshold in force."""
        return self.artifact.threshold


class GatewayService:
    """Holds calibrations per risk budget and decides on incoming requests.

    Calibration is lazy and cached: the first request at a given ``alpha``
    pays for it, and the resulting artifact is written to the store so later
    boots reuse the same content address.
    """

    def __init__(self, engine: Engine, settings: Settings) -> None:
        self._engine = engine
        self._settings = settings
        self._store = ArtifactStore(settings.artifact_dir)
        self._cache: dict[float, Calibration] = {}
        self._calibration_tasks: list[Task] | None = None

    @property
    def store(self) -> ArtifactStore:
        """The artifact store backing this service."""
        return self._store

    def _tasks(self) -> list[Task]:
        """The calibration split, generated once per process."""
        if self._calibration_tasks is None:
            self._calibration_tasks = generate_tasks(
                self._settings.calibration_tasks, seed=self._settings.seed
            )
        return self._calibration_tasks

    def calibration_for(self, alpha: float) -> Calibration:
        """Return the calibration for ``alpha``, computing it if needed."""
        cached = self._cache.get(alpha)
        if cached is not None:
            return cached

        scored = score_tasks(self._engine, self._tasks(), self._settings.n_samples)
        records = to_records(scored)
        result = calibrate(records, alpha=alpha, delta=self._settings.delta)
        artifact = build_artifact(
            result,
            records,
            engine=self._engine.name,
            n_samples=self._settings.n_samples,
        )
        self._store.save(artifact)

        calibration = Calibration(artifact=artifact)
        self._cache[alpha] = calibration
        return calibration

    def decide(self, task: Task, alpha: float) -> GatewayDecision:
        """Sample, score and decide for one request."""
        calibration = self.calibration_for(alpha)
        proposal = consensus(self._engine.sample(task, self._settings.n_samples))
        return decide(
            proposal,
            threshold=calibration.threshold,
            alpha=alpha,
            artifact_id=calibration.artifact.artifact_id,
        )
