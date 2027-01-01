"""Immutable, content-addressed calibration artifacts.

A deployed threshold is only meaningful alongside the data and settings that
produced it. We therefore serialise each calibration into a JSON artifact
whose filename is the SHA-256 of its own canonical content. Artifacts are
never overwritten: recalibrating produces a new id, and every decision the
gateway returns cites the id it used, so any action can be traced back to the
exact evidence that licensed it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gateway.calibration import CalibrationResult
from gateway.types import CalibrationRecord

ARTIFACT_VERSION = 1


def _canonical(payload: dict[str, Any]) -> bytes:
    """Deterministic JSON encoding, so identical inputs hash identically."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def digest_records(records: list[CalibrationRecord]) -> str:
    """Stable digest of a calibration set, order-independent."""
    rows = sorted((round(r.score, 12), r.is_error) for r in records)
    return hashlib.sha256(_canonical({"rows": rows})).hexdigest()


@dataclass(frozen=True, slots=True)
class Artifact:
    """A calibration, frozen with everything needed to reproduce it."""

    artifact_id: str
    version: int
    alpha: float
    delta: float
    threshold: float
    feasible: bool
    n_calibration: int
    records_digest: str
    engine: str
    n_samples: int
    grid: tuple[dict[str, Any], ...]

    def to_json(self) -> dict[str, Any]:
        """Serialise to a plain dict."""
        return asdict(self)


def build_artifact(
    result: CalibrationResult,
    records: list[CalibrationRecord],
    engine: str,
    n_samples: int,
) -> Artifact:
    """Build an artifact and derive its content address."""
    body: dict[str, Any] = {
        "version": ARTIFACT_VERSION,
        "alpha": result.alpha,
        "delta": result.delta,
        "threshold": result.threshold,
        "feasible": result.feasible,
        "n_calibration": result.n_calibration,
        "records_digest": digest_records(records),
        "engine": engine,
        "n_samples": n_samples,
    }
    artifact_id = hashlib.sha256(_canonical(body)).hexdigest()[:16]
    return Artifact(
        artifact_id=artifact_id,
        grid=tuple(asdict(p) for p in result.grid),
        **body,
    )


class ArtifactStore:
    """Append-only store of calibration artifacts on disk."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, artifact_id: str) -> Path:
        """Where an artifact with this id lives."""
        return self.root / f"{artifact_id}.json"

    def save(self, artifact: Artifact) -> Path:
        """Persist an artifact. Existing files are left untouched.

        Writing is idempotent by construction: the id is the hash of the
        content, so an identical calibration maps to the same file.
        """
        path = self.path_for(artifact.artifact_id)
        if not path.exists():
            path.write_text(json.dumps(artifact.to_json(), indent=2, sort_keys=True))
        return path

    def load(self, artifact_id: str) -> Artifact:
        """Read an artifact back by id."""
        path = self.path_for(artifact_id)
        if not path.exists():
            raise KeyError(f"no artifact {artifact_id!r} in {self.root}")
        raw: dict[str, Any] = json.loads(path.read_text())
        raw["grid"] = tuple(raw.get("grid", ()))
        return Artifact(**raw)

    def list_ids(self) -> list[str]:
        """All artifact ids present, sorted."""
        return sorted(p.stem for p in self.root.glob("*.json"))
