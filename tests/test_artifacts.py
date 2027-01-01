"""Tests for content-addressed, append-only calibration artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from gateway.artifacts import ArtifactStore, build_artifact, digest_records
from gateway.calibration import calibrate
from gateway.types import CalibrationRecord


def _records() -> list[CalibrationRecord]:
    return [CalibrationRecord(score=0.95, is_error=False) for _ in range(200)] + [
        CalibrationRecord(score=0.2, is_error=True) for _ in range(200)
    ]


class TestDigest:
    def test_is_order_independent(self) -> None:
        records = _records()
        assert digest_records(records) == digest_records(list(reversed(records)))

    def test_differs_on_different_data(self) -> None:
        assert digest_records(_records()) != digest_records(_records()[:10])


class TestBuildArtifact:
    def test_identical_inputs_give_identical_id(self) -> None:
        result = calibrate(_records(), alpha=0.05)
        a = build_artifact(result, _records(), engine="mock", n_samples=8)
        b = build_artifact(result, _records(), engine="mock", n_samples=8)
        assert a.artifact_id == b.artifact_id

    def test_engine_change_changes_id(self) -> None:
        result = calibrate(_records(), alpha=0.05)
        a = build_artifact(result, _records(), engine="mock", n_samples=8)
        b = build_artifact(result, _records(), engine="claude", n_samples=8)
        assert a.artifact_id != b.artifact_id

    def test_alpha_change_changes_id(self) -> None:
        records = _records()
        a = build_artifact(calibrate(records, alpha=0.05), records, "mock", 8)
        b = build_artifact(calibrate(records, alpha=0.20), records, "mock", 8)
        assert a.artifact_id != b.artifact_id

    def test_carries_calibration_trace(self) -> None:
        result = calibrate(_records(), alpha=0.05)
        artifact = build_artifact(result, _records(), "mock", 8)
        assert artifact.grid
        assert artifact.n_calibration == 400


class TestArtifactStore:
    def test_round_trips(self, tmp_path: Path) -> None:
        store = ArtifactStore(tmp_path)
        artifact = build_artifact(calibrate(_records(), alpha=0.05), _records(), "mock", 8)
        store.save(artifact)
        loaded = store.load(artifact.artifact_id)
        assert loaded.artifact_id == artifact.artifact_id
        assert loaded.threshold == artifact.threshold

    def test_save_is_idempotent_and_never_overwrites(self, tmp_path: Path) -> None:
        store = ArtifactStore(tmp_path)
        artifact = build_artifact(calibrate(_records(), alpha=0.05), _records(), "mock", 8)
        path = store.save(artifact)
        original = path.read_text()
        mtime = path.stat().st_mtime_ns
        store.save(artifact)
        assert path.read_text() == original
        assert path.stat().st_mtime_ns == mtime

    def test_missing_artifact_raises(self, tmp_path: Path) -> None:
        with pytest.raises(KeyError, match="no artifact"):
            ArtifactStore(tmp_path).load("nope")

    def test_lists_ids(self, tmp_path: Path) -> None:
        store = ArtifactStore(tmp_path)
        records = _records()
        for alpha in (0.05, 0.2):
            store.save(build_artifact(calibrate(records, alpha=alpha), records, "mock", 8))
        assert len(store.list_ids()) == 2

    def test_creates_root_directory(self, tmp_path: Path) -> None:
        nested = tmp_path / "a" / "b"
        ArtifactStore(nested)
        assert nested.is_dir()
