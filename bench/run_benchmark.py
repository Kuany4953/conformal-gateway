"""One-command benchmark: does the guarantee actually hold out of sample?

Calibrates a threshold on one half of the labelled tasks, then applies it to
the held-out half and reports, for each risk budget, the autonomous action
rate and the realised error among the actions taken -- with an exact
Clopper-Pearson upper bound on that error.

The headline check is the last column: realised error must sit at or below
the budget. A run where it does not is a failure, not a rounding detail.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from gateway.calibration import calibrate, clopper_pearson_upper
from gateway.engines.mock import MockEngine
from gateway.pipeline import score_tasks, to_records
from gateway.tasks import generate_tasks, split

DEFAULT_ALPHAS: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20, 0.30)


@dataclass(frozen=True, slots=True)
class Row:
    """Evaluation outcome at one risk budget."""

    alpha: float
    threshold: float
    feasible: bool
    n_eval: int
    n_acted: int
    action_rate: float
    n_errors: int
    realized_error: float
    error_upper_95: float
    within_budget: bool


def evaluate(n_tasks: int, n_samples: int, seed: int, delta: float) -> list[Row]:
    """Run the full calibrate-then-evaluate loop across budgets."""
    engine = MockEngine(seed=seed)
    calib_tasks, eval_tasks = split(generate_tasks(n_tasks, seed=seed), seed=seed)

    calib_records = to_records(score_tasks(engine, calib_tasks, n_samples))
    eval_scored = score_tasks(engine, eval_tasks, n_samples)

    rows: list[Row] = []
    for alpha in DEFAULT_ALPHAS:
        result = calibrate(calib_records, alpha=alpha, delta=delta)
        acted = [s for s in eval_scored if s.proposal.score >= result.threshold]
        n_acted = len(acted)
        n_errors = sum(1 for s in acted if s.is_error)
        realized = (n_errors / n_acted) if n_acted else 0.0
        rows.append(
            Row(
                alpha=alpha,
                threshold=result.threshold,
                feasible=result.feasible,
                n_eval=len(eval_scored),
                n_acted=n_acted,
                action_rate=n_acted / len(eval_scored),
                n_errors=n_errors,
                realized_error=realized,
                error_upper_95=clopper_pearson_upper(n_errors, n_acted, delta),
                within_budget=realized <= alpha,
            )
        )
    return rows


def render(rows: list[Row]) -> str:
    """Format the results as a fixed-width table."""
    head = (
        f"{'alpha':>6} {'thresh':>7} {'acted':>7} {'act %':>7} "
        f"{'errors':>7} {'realized':>9} {'CP95 hi':>8}  ok"
    )
    lines = [head, "-" * len(head)]
    for r in rows:
        thresh = "none" if not r.feasible else f"{r.threshold:.3f}"
        lines.append(
            f"{r.alpha:>6.2f} {thresh:>7} {r.n_acted:>7} {r.action_rate * 100:>6.1f}% "
            f"{r.n_errors:>7} {r.realized_error:>9.4f} {r.error_upper_95:>8.4f}  "
            f"{'yes' if r.within_budget else 'NO'}"
        )
    return "\n".join(lines)


def main() -> int:
    """Entry point. Returns non-zero if any budget was violated."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=4000)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    rows = evaluate(args.tasks, args.samples, args.seed, args.delta)
    print("\nConformal Abstention Gateway - held-out evaluation")
    print(
        f"tasks={args.tasks}  samples/request={args.samples}  "
        f"delta={args.delta}  seed={args.seed}\n"
    )
    print(render(rows))

    violations = [r for r in rows if not r.within_budget]
    print(
        f"\n{len(rows) - len(violations)}/{len(rows)} budgets held on held-out data."
        if not violations
        else f"\nFAIL: {len(violations)} budget(s) violated."
    )

    if args.json:
        args.json.write_text(json.dumps([asdict(r) for r in rows], indent=2))
        print(f"wrote {args.json}")

    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
