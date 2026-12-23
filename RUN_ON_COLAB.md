# Running the experiment pipeline (Colab, GPU runtime)

Unzip over your project folder (keeps data/, checkpoints_lib/, results/). Then, in a cell:

    %cd /content/drive/MyDrive/miniproject/burgers
    !pip install -q neuraloperator pyyaml pytest
    !python -m pytest -q tests/test_controller.py tests/test_experiment.py     # about 1-2 min

ALWAYS do a quick first pass with --max-cases 20 (about 1-2 min per script) to catch errors before the full runs.

## Step 1: signal quality (E2)
    !python signal_quality.py --max-cases 20          # quick pass
    !python signal_quality.py                         # full, writes results/signal_quality.csv
Read the "within step" columns. The pooled ones are inflated by step and viscosity effects.

## Step 2: choose and freeze thresholds on calib only (Protocol B)
    !python calibrate.py --max-cases 20 --iters 4     # quick pass
    !python calibrate.py                              # full, writes results/frozen_policy.json (hash protected)
Prints, per policy: the chosen setting, the solver fraction it needs, and whether the calib target was reachable.

## Step 3: apply the frozen policy to test splits
    !python evaluate.py --max-cases 20                # quick pass
    !python evaluate.py                               # test_id, shift_mild, shift_strong
Refuses to run if the frozen file is missing or was edited, or if calib.npz / the checkpoints changed.

## Step 4: matched solver budget (Protocol A, label-free)
    !python matched.py --splits shift_strong --fractions 0.2 --max-cases 20
    !python matched.py --fractions 0.2 0.5

Options: --primary 0..4 or mean (which network acts as the surrogate), --backend lib|own, --ckpt DIR, --out DIR.

## Update 16 Dec: signal quality v2
signal_quality.py now reports, per split, two labels (abs = calib threshold, rel = split's own 90th percentile),
a pair-weighted within-step AUROC with bootstrap CIs, a new signal residual_excess (R3 = max(R1 - floor, 0)), and three
trivial baselines (1/nu, early step, state steepness). Policy kinds now include r3, and Combined uses
(residual_excess, disagreement). Re-run calibrate.py after this update (any earlier frozen file is obsolete).

## All five members as primary (mean and spread)
    !python run_seeds.py --max-cases 20 --iters 4     # quick pass -> results/seeds_quick
    !python run_seeds.py                              # full -> results/seeds (re-run to resume after a disconnect)
Each member gets its own thresholds (calib only) against one shared target. Paste back the printed tables, or the
results/seeds/summary_*.csv files. "std" is across the 5 trained members on the SAME test cases.

## Ensemble mean as the candidate predictor (Phase 0 step 2)
    !python run_mean.py                               # needs results/seeds; writes results/mean (~1.5 h on 2 CPU cores)
`shared/` uses the five-member target; `own/` uses half of the mean's own surrogate-only calib p90.
`compare_mean_vs_members.csv` puts the mean next to the member average (shared target).
Mean and disagreement come from one pass through the five networks. Wall-clock was not re-timed.

## ANCHOR fidelity study (Phase 0 step 3)
    !python anchor_study.py --reuse-choice 0          # needs results/seeds; writes results/anchor (about 4 h on 2 CPU cores)
Members 0 and 1 in the committed results searched the full a/block/reset grid; members 2-4 reused member 0's choice
(anchor_full_grid in member*.json).
