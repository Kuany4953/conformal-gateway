"""Tests for the task surface and the deterministic engine."""

from __future__ import annotations

import pytest

from gateway.engines.base import Engine
from gateway.engines.mock import MockEngine
from gateway.policy import consensus
from gateway.tasks import IRREVERSIBLE, generate_tasks, split, task_from_utterance


class TestTasks:
    def test_generation_is_deterministic(self) -> None:
        assert generate_tasks(50, seed=3) == generate_tasks(50, seed=3)

    def test_different_seeds_differ(self) -> None:
        assert generate_tasks(50, seed=1) != generate_tasks(50, seed=2)

    def test_difficulty_stays_in_range(self) -> None:
        assert all(0.0 < t.difficulty < 1.0 for t in generate_tasks(500, seed=0))

    def test_correct_and_distractor_differ(self) -> None:
        assert all(t.correct.key() != t.distractor.key() for t in generate_tasks(200))

    def test_irreversible_flag_tracks_catalogue(self) -> None:
        tasks = generate_tasks(300, seed=0)
        assert any(t.irreversible for t in tasks)
        assert all(t.correct.tool in IRREVERSIBLE for t in tasks if t.irreversible)

    def test_rejects_non_positive_n(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            generate_tasks(0)

    def test_split_partitions_without_overlap(self) -> None:
        tasks = generate_tasks(100, seed=0)
        calib, evaluation = split(tasks, calib_frac=0.5, seed=0)
        assert len(calib) == 50
        assert len(evaluation) == 50
        assert not {t.task_id for t in calib} & {t.task_id for t in evaluation}

    @pytest.mark.parametrize("frac", [0.0, 1.0, -0.2, 1.5])
    def test_split_rejects_bad_fraction(self, frac: float) -> None:
        with pytest.raises(ValueError, match="calib_frac"):
            split(generate_tasks(10), calib_frac=frac)

    def test_live_task_is_deterministic(self) -> None:
        assert task_from_utterance("buy the shea butter").task_id == (
            task_from_utterance("buy the shea butter").task_id
        )

    def test_live_task_rejects_blank(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            task_from_utterance("   ")


class TestMockEngine:
    def test_satisfies_engine_protocol(self) -> None:
        assert isinstance(MockEngine(), Engine)

    def test_is_reproducible(self) -> None:
        task = generate_tasks(1, seed=0)[0]
        assert MockEngine(seed=5).sample(task, 8) == MockEngine(seed=5).sample(task, 8)

    def test_returns_requested_count(self) -> None:
        task = generate_tasks(1, seed=0)[0]
        assert len(MockEngine().sample(task, 12)) == 12

    def test_easy_tasks_score_above_hard_ones(self) -> None:
        # Averaged over many tasks, agreement should track difficulty.
        engine = MockEngine(seed=0)
        tasks = generate_tasks(600, seed=0)
        easy = [t for t in tasks if t.difficulty < 0.15]
        hard = [t for t in tasks if t.difficulty > 0.5]
        assert easy and hard
        mean_easy = sum(consensus(engine.sample(t, 8)).score for t in easy) / len(easy)
        mean_hard = sum(consensus(engine.sample(t, 8)).score for t in hard) / len(hard)
        assert mean_easy > mean_hard

    def test_produces_confidently_wrong_cases(self) -> None:
        # Calibration is only meaningful if high agreement can still be wrong.
        engine = MockEngine(seed=0)
        scored = [
            (consensus(engine.sample(t, 8)), t) for t in generate_tasks(800, seed=0)
        ]
        assert any(p.score >= 0.75 and p.call.key() != t.correct.key() for p, t in scored)

    def test_floor_keeps_hardest_tasks_recoverable(self) -> None:
        engine = MockEngine(seed=1, floor=0.5)
        tasks = [t for t in generate_tasks(400, seed=0) if t.difficulty > 0.6]
        assert tasks
        assert any(
            consensus(engine.sample(t, 8)).call.key() == t.correct.key() for t in tasks
        )

    @pytest.mark.parametrize("floor", [-0.1, 1.0, 1.5])
    def test_rejects_invalid_floor(self, floor: float) -> None:
        with pytest.raises(ValueError, match="floor"):
            MockEngine(floor=floor)

    def test_rejects_non_positive_samples(self) -> None:
        with pytest.raises(ValueError, match="n_samples"):
            MockEngine().sample(generate_tasks(1)[0], 0)

    def test_name_records_seed(self) -> None:
        assert "seed=42" in MockEngine(seed=42).name
