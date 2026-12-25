# Audit fixes and new baselines (2026-12-25)

Earlier results elsewhere in `results/` are unchanged.

## Code changes
- Solver-only, fixed-interval, early and schedule policies no longer run the FNO on solver steps.
- A non-finite candidate or signal sends that case to the solver (`out["fallback"]`).
- ETDRK4 coefficients are cached per (viscosity, grid, step).
- `baselines.py`: random, viscosity-only and viscosity+time, tuned on calib only.

## Equal solver budget, average over five members (lower is better)
| split | budget | mean: disagreement | mean: viscosity | P90: disagreement | P90: viscosity |
|---|---|---|---|---|---|
| test_id | 20% | 1.32e-3 | 1.74e-3 | 2.20e-3 | 3.59e-3 |
| test_id | 50% | 6.39e-4 | 1.07e-3 | 1.12e-3 | 2.97e-3 |
| shift_mild | 20% | 1.08e-2 | 1.06e-2 | 1.87e-2 | 2.03e-2 |
| shift_mild | 50% | 5.38e-3 | 5.26e-3 | 1.13e-2 | 1.37e-2 |
| shift_strong | 20% | 5.86e-2 | 5.93e-2 | 9.36e-2 | 1.06e-1 |
| shift_strong | 50% | 3.13e-2 | 3.10e-2 | 6.56e-2 | 7.72e-2 |

Under viscosity shift the two tie on mean error; disagreement is lower on P90. The viscosity budget is filled over a
whole split (lowest-viscosity cases solved completely), so it needs the batch in advance.
Frozen calib threshold: the viscosity policy solves 100% of steps on both shifted splits, i.e. it is solver-only there.

## Timing (`timing.csv`, batch of 50, a different machine from the original run)
Speedup over solver-only: disagreement 1.67x (previously 2.24x), ensemble mean 2.52x (3.86x), residual 2.61x (2.52x).
Both the FNO-skip and the coefficient cache made the solver-only baseline faster. Batch-1 rows are not reliable
(identical work differs by 1.7x).
