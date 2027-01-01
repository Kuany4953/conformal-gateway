"""Tests for the statistical core."""

from __future__ import annotations

import pytest

from gateway.calibration import (
    ABSTAIN_ALWAYS,
    calibrate,
    clopper_pearson_upper,
    default_grid,
)
from gateway.types import CalibrationRecord


class TestClopperPearson:
    def test_zero_errors_matches_rule_of_three(self) -> None:
        # With no observed errors the 95% bound is close to 3/n.
        assert clopper_pearson_upper(0, 100, 0.05) == pytest.approx(0.0295, abs=5e-4)

    def test_bound_exceeds_point_estimate(self) -> None:
        assert clopper_pearson_upper(5, 100, 0.05) > 0.05

    def test_no_evidence_gives_no_confidence(self) -> None:
        assert clopper_pearson_upper(0, 0, 0.05) == 1.0

    def test_all_errors_gives_no_confidence(self) -> None:
        assert clopper_pearson_upper(10, 10, 0.05) == 1.0

    def test_bound_tightens_with_more_data(self) -> None:
        assert clopper_pearson_upper(10, 1000, 0.05) < clopper_pearson_upper(1, 100, 0.05)

    @pytest.mark.parametrize("delta", [0.0, 1.0, -0.1, 1.5])
    def test_rejects_invalid_delta(self, delta: float) -> None:
        with pytest.raises(ValueError, match="delta"):
            clopper_pearson_upper(1, 10, delta)

    @pytest.mark.parametrize(("k", "n"), [(-1, 10), (5, 3), (1, -2)])
    def test_rejects_invalid_counts(self, k: int, n: int) -> None:
        with pytest.raises(ValueError, match="invalid counts"):
            clopper_pearson_upper(k, n, 0.05)


class TestDefaultGrid:
    def test_is_descending_and_spans_unit_interval(self) -> None:
        grid = default_grid()
        assert grid[0] == 1.0
        assert grid[-1] == pytest.approx(0.0)
        assert list(grid) == sorted(grid, reverse=True)

    def test_rejects_degenerate_size(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            default_grid(1)


def _records(n_high_clean: int, n_low_dirty: int) -> list[CalibrationRecord]:
    """High-scoring correct records plus low-scoring wrong ones."""
    return [CalibrationRecord(score=0.95, is_error=False) for _ in range(n_high_clean)] + [
        CalibrationRecord(score=0.3, is_error=True) for _ in range(n_low_dirty)
    ]


class TestCalibrate:
    def test_separable_data_yields_permissive_threshold(self) -> None:
        result = calibrate(_records(500, 500), alpha=0.05)
        assert result.feasible
        # Accepts the clean high-scoring group, excludes the dirty one.
        assert 0.3 < result.threshold <= 0.95

    def test_infeasible_budget_licenses_no_action(self) -> None:
        # Every record is an error, so no threshold can act within budget.
        records = [CalibrationRecord(score=s / 100, is_error=True) for s in range(100)]
        result = calibrate(records, alpha=0.01)
        assert not result.feasible
        # The chosen threshold is above every observed score, so nothing passes.
        assert all(r.score < result.threshold for r in records)

    def test_errors_at_perfect_score_give_abstain_sentinel(self) -> None:
        # The very first grid point accepts these and fails, so nothing is chosen.
        records = [CalibrationRecord(score=1.0, is_error=True) for _ in range(50)]
        result = calibrate(records, alpha=0.05)
        assert result.threshold == ABSTAIN_ALWAYS
        assert result.selected is None
        assert not result.feasible

    def test_vacuous_points_are_flagged(self) -> None:
        result = calibrate(_records(300, 300), alpha=0.05)
        assert result.grid[0].vacuous
        selected = result.selected
        assert selected is not None and not selected.vacuous

    def test_looser_budget_is_never_stricter(self) -> None:
        records = _records(400, 400)
        tight = calibrate(records, alpha=0.02)
        loose = calibrate(records, alpha=0.25)
        assert loose.threshold <= tight.threshold

    def test_stops_at_first_failure(self) -> None:
        result = calibrate(_records(300, 300), alpha=0.05)
        # Fixed-sequence testing: at most one failing point, and it is last.
        failures = [p for p in result.grid if not p.passed]
        assert len(failures) <= 1
        if failures:
            assert result.grid[-1] is failures[0]

    def test_trace_is_recorded(self) -> None:
        result = calibrate(_records(200, 200), alpha=0.10)
        assert result.grid
        assert result.n_calibration == 400
        selected = result.selected
        assert selected is not None
        assert selected.error_upper_bound <= 0.10

    def test_rejects_empty_records(self) -> None:
        with pytest.raises(ValueError, match="at least one record"):
            calibrate([], alpha=0.1)

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.5, 2.0])
    def test_rejects_invalid_alpha(self, alpha: float) -> None:
        with pytest.raises(ValueError, match="alpha"):
            calibrate(_records(10, 10), alpha=alpha)

    def test_rejects_ascending_grid(self) -> None:
        with pytest.raises(ValueError, match="descending"):
            calibrate(_records(10, 10), alpha=0.1, grid=(0.1, 0.5, 0.9))

    def test_accepts_custom_descending_grid(self) -> None:
        result = calibrate(_records(500, 500), alpha=0.05, grid=(0.9, 0.5, 0.1))
        assert result.feasible
