# Reliability-aware adaptive correction of neural operators (1D viscous Burgers)

M.Tech Mini-Project I. When should a rollout of a Fourier Neural Operator (FNO) be trusted, and when should a
numerical solver be called instead? We compare cheap reliability signals and trigger rules under equal solver budgets,
in-distribution and under a viscosity shift.

Closest prior work: ANCHOR (Roy, Nayak, Goswami, arXiv 2512.19643) already does residual-triggered hybrid correction,
including on 1D Burgers. This project is a controlled empirical comparison (budgets, calibration, shift, trivial
baselines), not a new framework. Our ANCHOR-style baseline is a re-implementation from the paper's description.

## Problem
u_t + u u_x = nu u_xx, periodic on [0,1), t in [0,1], 21 snapshots (spacing 0.05), 256 points.
Splits (viscosity log-uniform): train 1000, val 100, calib 200, test_id 200 in nu [0.01, 0.03];
shift_mild 200 in [0.007, 0.01]; shift_strong 200 in [0.004, 0.006].

## Layout
| File | Role |
|---|---|
| `solver.py`, `generate.py`, `check_solver.py` | ETDRK4 pseudo-spectral reference solver, data generation, verification (exact Cole-Hopf error ~1e-12) |
| `model_lib.py`, `train_lib.py` | FNO from `neuraloperator` (5 seeds), training |
| `model.py`, `train.py` | own 1D FNO (alternative backend, not used for the reported results) |
| `signals.py` | residual R1, floor model (R2/R3), ensemble disagreement, steepness |
| `policies.py`, `controller.py` | trigger policies and the rollout-with-correction loop |
| `signal_quality.py` | E2: AUROC / Spearman of each signal against bad steps, with trivial baselines |
| `calibrate.py` | Protocol B: pick each policy's setting on calib only, freeze it (hash-protected) |
| `evaluate.py` | apply the frozen policy to test splits (refuses without a valid frozen file) |
| `matched.py` | Protocol A: compare triggers at equal solver fraction (label-free matching) |
| `timing.py`, `make_figures.py` | cost measurements, figures |
| `results/` | all outputs (CSV, logs, figures, frozen policy) |

## Reproduce (CPU is enough; about 1.5 hours on 2 cores)
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
    python -m pytest -q tests/                      # solver-independent tests, fake surrogates
    python generate.py && python check_solver.py    # only if data/ is missing
    python train_lib.py --seed 0   (... 1-4)        # only if checkpoints_lib/ is missing (GPU recommended, ~7 min/seed)
    python signal_quality.py                        # E2
    python calibrate.py                             # freeze policies on calib -> results/frozen_policy.json
    python evaluate.py                              # frozen policies on test_id, shift_mild, shift_strong
    python matched.py --fractions 0.2               # equal-budget comparison
    python timing.py                                # cost
    python make_figures.py

## Honest limitations
- One equation, one initial-condition family, one architecture; shift is only toward lower viscosity (sharper shocks).
- The library FNO was built with its default grid positional embedding in addition to our explicit x channel.
- The correction does not remove error already accumulated: the solver advances the current (possibly drifted) state.
- "Frozen" thresholds come from calib (nu in [0.01, 0.03]); no guarantee is claimed under shift.
- R2/R3 (floor-normalised residual variants) did not help and are kept as negative results.

## Live demo
`pip install -r requirements.txt && streamlit run app.py` (or `sh run_demo.sh`). Pick a viscosity and a starting wave, choose the
reliability signal and a solver budget, and play the 20-step rollout: exact answer, AI alone, and the hybrid, with solver calls in red.
Logic is in `demo_core.py`. Hand-made starting waves are outside the training distribution, so the AI may struggle even at normal viscosity.

## Run the experiments on GitHub
Actions tab > `experiments` > Run workflow, then pick `quick`, `seeds`, `mean` or `anchor`. The five members run in
parallel. Download the results from the run page under Artifacts (they are written to `results/ci/`, so committed
results are not touched).
