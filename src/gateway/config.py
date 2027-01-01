"""Runtime settings, all overridable by environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None else int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw is None else float(raw)


@dataclass(frozen=True, slots=True)
class Settings:
    """Everything the service needs to boot."""

    artifact_dir: Path
    n_samples: int
    delta: float
    default_alpha: float
    calibration_tasks: int
    seed: int
    engine: str

    @classmethod
    def from_env(cls) -> Settings:
        """Read settings from the environment, with safe defaults."""
        return cls(
            artifact_dir=Path(os.environ.get("GATEWAY_ARTIFACT_DIR", "artifacts")),
            n_samples=_env_int("GATEWAY_N_SAMPLES", 8),
            delta=_env_float("GATEWAY_DELTA", 0.05),
            default_alpha=_env_float("GATEWAY_DEFAULT_ALPHA", 0.10),
            calibration_tasks=_env_int("GATEWAY_CALIBRATION_TASKS", 2000),
            seed=_env_int("GATEWAY_SEED", 0),
            engine=os.environ.get("GATEWAY_ENGINE", "mock"),
        )
