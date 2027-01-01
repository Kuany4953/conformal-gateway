"""Distribution-free threshold calibration for selective tool execution.

The gateway accepts a proposed tool call when its consensus score clears a
threshold ``lambda`` and escalates to a human otherwise. We must choose
``lambda`` so that the error rate *among accepted calls* stays at or below a
client-set budget ``alpha``, with finite-sample validity and no distributional
assumptions.

Method: Learn-then-Test (Angelopoulos et al., 2021) with a fixed-sequence
testing procedure.

1. Fix a descending grid of candidate thresholds before seeing the data.
2. Walk the grid from the most conservative (accept almost nothing) toward the
   most permissive.
3. At each candidate, form an exact Clopper-Pearson upper confidence bound on
   the conditional error rate among accepted calls.
4. Stop at the first candidate whose bound exceeds ``alpha``; return the last
   candidate that passed.

Because the grid order is fixed in advance and we stop at the first failure,
no multiplicity correction is needed: family-wise error is controlled at
``delta`` by the fixed-sequence argument.

Caveat, stated plainly: the guarantee is on the conditional error rate given
the realised acceptance set, using a bound that is exact conditional on the
number accepted. It is a marginal guarantee over calibration draws, not a
per-request or per-user one, and it transfers to production only insofar as
production traffic is exchangeable with the calibration traffic.
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy import stats

from gateway.types import CalibrationRecord

#: Threshold returned when no candidate in the grid can meet the budget.
#: Scores are bounded above by 1.0, so this abstains on every request.
ABSTAIN_ALWAYS: float = 1.0 + 1e-9


def clopper_pearson_upper(n_errors: int, n_total: int, delta: float) -> float:
    """Exact ``1 - delta`` upper confidence bound on a binomial error rate.

    Uses the Beta quantile form of the Clopper-Pearson interval, which is
    conservative but never anti-conservative -- the property we need for a
    risk guarantee.

    Args:
        n_errors: Observed errors.
        n_total: Observed trials.
        delta: Tail probability; the bound holds with probability ``1 - delta``.

    Returns:
        Upper bound in ``[0, 1]``. Returns 1.0 when there is no evidence
        (no trials) or when every trial was an error.
    """
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must lie in (0, 1), got {delta}")
    if n_errors < 0 or n_total < 0 or n_errors > n_total:
        raise ValueError(f"invalid counts: {n_errors} errors of {n_total} trials")
    if n_total == 0 or n_errors == n_total:
        return 1.0
    return float(stats.beta.ppf(1.0 - delta, n_errors + 1, n_total - n_errors))


def default_grid(steps: int = 101) -> tuple[float, ...]:
    """Descending grid of candidate thresholds over ``[0, 1]``.

    Descending order means we test the most conservative threshold first, so
    the fixed-sequence procedure yields the most permissive valid threshold.
    """
    if steps < 2:
        raise ValueError(f"steps must be at least 2, got {steps}")
    return tuple(1.0 - i / (steps - 1) for i in range(steps))


def selective_risk_bound(n_errors: int, n_accepted: int, delta: float) -> float:
    """Upper bound on the risk a threshold actually incurs.

    Accepting nothing is the one case where the Clopper-Pearson bound of 1.0
    is the wrong operational answer: with no autonomous actions there is no
    error to bound, so the constraint is satisfied vacuously and the incurred
    risk is zero. Every other case defers to the exact binomial bound.
    """
    if n_accepted == 0:
        return 0.0
    return clopper_pearson_upper(n_errors, n_accepted, delta)


@dataclass(frozen=True, slots=True)
class GridPoint:
    """Diagnostics for one candidate threshold, kept for auditability."""

    threshold: float
    n_accepted: int
    n_errors: int
    empirical_error: float
    error_upper_bound: float
    passed: bool

    @property
    def vacuous(self) -> bool:
        """Whether this threshold passes only by refusing to act at all."""
        return self.n_accepted == 0


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Chosen threshold plus the full trace of how it was chosen."""

    alpha: float
    delta: float
    threshold: float
    n_calibration: int
    grid: tuple[GridPoint, ...]

    @property
    def feasible(self) -> bool:
        """Whether the chosen threshold licenses any autonomous action.

        A calibration is infeasible when the only way to respect the budget
        is to escalate everything -- either because no candidate passed, or
        because the one that did accepts nothing.
        """
        selected = self.selected
        return selected is not None and selected.n_accepted > 0

    @property
    def selected(self) -> GridPoint | None:
        """The grid point that was chosen, if any."""
        passing = [p for p in self.grid if p.passed]
        return passing[-1] if passing else None


def calibrate(
    records: list[CalibrationRecord],
    alpha: float,
    delta: float = 0.05,
    grid: tuple[float, ...] | None = None,
) -> CalibrationResult:
    """Select the most permissive threshold whose risk bound meets ``alpha``.

    Args:
        records: Labelled calibration points.
        alpha: Risk budget -- the tolerated error rate among accepted calls.
        delta: Confidence level for the Clopper-Pearson bound.
        grid: Candidate thresholds, descending. Defaults to ``default_grid()``.

    Returns:
        The calibration result. When no candidate licenses any action,
        ``feasible`` is False and the gateway escalates everything, which is
        the safe failure mode.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not records:
        raise ValueError("calibration requires at least one record")

    candidates = default_grid() if grid is None else grid
    if any(b > a for a, b in zip(candidates, candidates[1:], strict=False)):
        raise ValueError("grid must be in descending order")

    points: list[GridPoint] = []
    chosen = ABSTAIN_ALWAYS

    for threshold in candidates:
        accepted = [r for r in records if r.score >= threshold]
        n_accepted = len(accepted)
        n_errors = sum(1 for r in accepted if r.is_error)
        bound = selective_risk_bound(n_errors, n_accepted, delta)
        passed = bound <= alpha
        points.append(
            GridPoint(
                threshold=threshold,
                n_accepted=n_accepted,
                n_errors=n_errors,
                empirical_error=(n_errors / n_accepted) if n_accepted else 0.0,
                error_upper_bound=bound,
                passed=passed,
            )
        )
        if not passed:
            # Fixed-sequence testing: stop at the first failure.
            break
        chosen = threshold

    return CalibrationResult(
        alpha=alpha,
        delta=delta,
        threshold=chosen,
        n_calibration=len(records),
        grid=tuple(points),
    )
