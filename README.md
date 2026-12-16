# Burgers data pipeline

    pip install numpy
    python check_solver.py    # accuracy checks
    python generate.py        # writes data/*.npz (about 5 min on 2 CPU cores)

Setup (assumptions, change if your supervisor wants otherwise):
- u_t + u u_x = nu u_xx, periodic on [0,1), t in [0,1]
- zero-mean random Fourier initial conditions (8 modes, peak amplitude 0.5-1)
- 256-point output grid, 21 snapshots (spacing 0.05)
- solver: Fourier pseudo-spectral + ETDRK4, 1024 points, dt 5e-4

| split | cases | viscosity | use |
|---|---|---|---|
| train | 1000 | 0.01-0.03 | fit FNOs |
| val | 100 | 0.01-0.03 | model selection |
| calib | 200 | 0.01-0.03 | trigger thresholds only |
| test_id | 200 | 0.01-0.03 | final test |
| shift_mild | 200 | 0.007-0.01 | final test |
| shift_strong | 200 | 0.004-0.006 | final test |

Each file holds u (cases, 21, 256), nu (cases), t (21).
The FNO should take nu as an input.
Correction call: solver.advance(u_n, nu, 0.05) replaces the FNO step from u_n.

## Model and training

    pip install -r requirements.txt
    python -m pytest -q tests/        # needs data/ (about 1 minute on CPU)
    python train.py --seed 0          # one FNO member; repeat for seeds 0-4
    python train.py --seed 0 --frac 0.05 --epochs 4    # quick smoke test

- FNO input: u(x), log(nu / 0.015) as a constant channel, and x. Output: u at the next snapshot (+0.05).
- Settings are in configs/fno.yaml. Checkpoints go to checkpoints/ (best on validation: fno_seed<k>.pt;
  resumable: fno_seed<k>_last.pt). Per-epoch logs go to logs/. Re-running the same command resumes.
- Copying the previous state gives about 8.2% one-step error on val; a trained FNO must beat that.
