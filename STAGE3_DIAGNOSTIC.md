# Stage 3A: Does frozen-threshold correction need online recalibration?

**Protocol fixed before new diagnostic results.** Exploratory only. Start from
`audit-fixes` (b959937141cbf0fa8dc260eab4155a6179760d33). No retraining, no online
recalibration, no edits to historical outputs. The historical ID/mild/strong
splits have already informed project development; they are not fresh final
validation. Stage 3B requires separate fresh trajectories and approval.

## Target and accounting

- One-step error is `signals.local_error(FNO(u_t), Solver(u_t))` from the exact
  same current hybrid state, with `dt=0.05`. It is not final trajectory error.
- Common absolute tolerance is the 90th percentile of pooled local errors
  from all five **uncorrected** single-member calibration rollouts (200
  trajectories, 20 steps each). This is an empirical reference tolerance,
  not a prescribed physical accuracy requirement; the ensemble is judged by
  the same tolerance. No shifted data enter that computation.
- Accepted-step risk = number of steps with error strictly above the tolerance
  divided by the number actually advanced by the FNO. A nonfinite accepted
  label counts as bad. With no accepted steps risk is undefined, never zero.
- Target: at most 10% accepted bad steps and at most 50% actual solver steps.
  Adequate support requires at least 100 accepted steps from 20 trajectories.
  These are empirical diagnostic criteria, **not** statistical guarantees.
  Report descriptive 95% trajectory-cluster bootstrap intervals (2,000
  resamples), count of accepting trajectories, and mean/P90 final error. The
  intervals do not account for selection on calibration or certify safety.
- Instrumentation runs the reference solver for every candidate, even ones
  normally accepted, and may compute a candidate on a scheduled solver step.
  It is forbidden to access such labels to decide the evaluated frozen action.
  Report `solver_used` (actual policy actions), not instrumentation calls or
  wall time. A separate uninstrumented timing experiment is required later.

## Policies

For each of the five individual models and the ensemble mean:

1. Original frozen disagreement threshold based on the shared final-trajectory
   error target, plus ensemble own-target variant. Hash-check its calibration
   data and checkpoints via `harness.load_frozen`.
2. Original frozen viscosity-only and viscosity+time thresholds from
   `results/audit/baselines_*.json` (shared trajectory target).
3. New frozen disagreement, viscosity-only and viscosity+time thresholds
   fitted explicitly for the shared one-step risk target. Viscosity-only
   score is `-log(nu)`; viscosity+time uses the existing per-time linear
   regression on calibration-only open-loop local log errors and log viscosity.
   For each score take candidate thresholds at calibration open-loop quantiles
   0, .05, .10, .25, .50, .75, .90, .95, 1 and both infinite endpoints. Evaluate
   all distinct candidates closed-loop **on calibration**. Select the least
   observed solver fraction with empirical risk <= .10 and adequate support;
   ties by lower risk, then lower threshold. Do not assume risk or solver use
   changes monotonically. If no candidate meets the criterion, mark infeasible
   and evaluate an all-solver fallback (undefined acceptance risk).

The grid is finite: failure to find a feasible threshold does not prove that
no threshold or alternative score can work. No test-split rank matching or
threshold tuning. Freeze settings before loading test splits for each primary.

## Decision rule

Primary diagnostic: mild shift. ID and strong shift are additional context.
If a frozen policy meets both empirical risk and cost criteria on mild shift,
there is not yet a demonstrated need for recalibration for that configuration;
check uncertainty and tail trajectory error before deciding. If frozen
policies exceed risk or cost, investigate whether a controller can improve
this trade-off. Do not claim that a risk-violating low-cost policy is beaten by
merely spending more solver calls. Do not claim a new algorithm. Fresh
stream evaluation with changing viscosity distributions, audit-inclusive solver
cost, appropriate uncertainty, and equally recalibrated viscosity baselines is
reserved for Stage 3B. The Stage 3B success margin will be fixed before seeing
fresh evaluation outcomes.

## Run (CPU, existing pinned dependencies)

```
python -m pytest -q tests
python -u stage3_diagnostic.py --prepare
python -u stage3_diagnostic.py --primary 0
# Repeat --primary 1, 2, 3, 4, mean.
```

The preparation step writes `stage3-tolerance.json`, including hashes of the
calibration data and checkpoints; each worker checks those hashes. Outputs are
`results/stage3_diagnostic/<primary>/{frozen_local_policy.json,calibration_grid.csv,summary.csv,summary.json,per_case.npz}`.
The workflow uploads these as artifacts, without modifying original results.

Closest prior work: ConformalDAgger (arXiv:2410.08852), active anytime-valid risk
control (arXiv:2406.10490), ANCHOR (arXiv:2512.19643), HyPER
(arXiv:2503.10048), and Audited Selective Verification (arXiv:2607.13221).
The last paper certifies a fixed set of grid contingencies in each window; a
state-changing PDE rollout is not that setting. We make no per-window
certificate or global trajectory-error guarantee.
