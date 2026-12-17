# Review-2 deck: content to paste (reuse Review-1 slides 1-14 and 16 as they are)
Template order (from Review-2.pptx): Title, Introduction, Problem, Literature, Abstract, Challenges, Objectives, Architecture, Methodology (algorithms, packages), (class/use-case diagrams), Implementation, Result Analysis, Conclusion, Future Scope, References.
Change: title slide "Review - II Presentation on <date>", add "(26CSC104)" if your template has it.

## S-A. Methodology: Algorithm (replace Review-1 slide 14 text)
1. Reference data: Burgers u_t + u u_x = nu u_xx, periodic, 256 points, 21 snapshots. Fourier pseudo-spectral ETDRK4 solver (error 1e-12 vs exact Cole-Hopf).
2. Splits (nu log-uniform): train 1000, val 100, calib 200, test 200 at nu 0.01-0.03; shift_mild 200 at 0.007-0.01; shift_strong 200 at 0.004-0.006.
3. Surrogate: 5 FNOs (neuraloperator library), 50k params each, 100 epochs, relative-L2 one-step loss.
4. Signals: ensemble disagreement; PDE residual R1; steepness max|du/dx| (free baseline).
5. Controller: per step, FNO proposes; if signal > threshold, discard and run solver for that step.
6. Calibration: threshold = cheapest setting whose calib 90th-percentile final error <= half of the surrogate-only error (2.63e-3). Frozen and hashed before testing.
7. Evaluation: frozen thresholds on test splits, plus equal solver-budget comparison (20% / 50%), paired Wilcoxon with Holm correction.

## S-B. System architecture
Image: slides_assets/control_loop.png (control loop). Keep your Review-1 architecture slide as the offline pipeline (data -> train -> calibrate -> evaluate).

## S-C. Methodology: Packages used
Python, NumPy/SciPy (solver, statistics), PyTorch, neuraloperator 2.0 (FNO), Matplotlib, pytest, Git/GitHub, Google Colab (T4) for training.

## S-D. Implementation details: code (two slides, paste short code)
Slide 1 "Residual and disagreement signals" (signals.py):
    def rhs(u, nu):                       # F(u) = -0.5 d(u^2)/dx + nu u_xx, spectral
        k = 2j*np.pi*np.arange(n//2+1)
        return irfft(-0.5*k*rfft(u**2) + nu*k**2*rfft(u), n)
    def disagreement(preds):              # (M,B,N) -> (B,)
        mean = preds.mean(0)
        spread = sqrt(((preds-mean)**2).sum(-1).mean(0))
        return spread / norm(mean)
    R1 = ||(u1-u0)/dt - 0.5*(F(u0)+F(u1))|| / ||(u1-u0)/dt||
Slide 2 "Adaptive rollout" (controller.py): rollout(u0, nu, policy, surrogate, solver, ensemble, ...) returns trajectory, which steps used the solver, signal traces, per-step error and solver fraction. Policies: surrogate-only, solver-only, fixed-interval, early-steps, residual, disagreement, steepness, combined, ANCHOR-style.
Facts line: 10 + 12 unit tests; frozen policy file is hash-protected; repo has all code, 5 checkpoints and results.

## S-E. Result analysis 1: Surrogate drifts under shift
Table (final-step relative error, surrogate only): test 0.26% | shift_mild 1.77% | shift_strong 8.73%. Error grows with distance from the training viscosity range (6.8x worse on shift_mild, 33x worse on shift_strong), confirming the Review-1 hypothesis. Ensemble mean alone: 0.12% | 0.87% | 4.67%.
Image: slides_assets/error_over_time.png

## S-F. Result analysis 2: Which signal finds bad steps?
Image: slides_assets/signal_quality.png
Table (within-step AUROC, test / mild / strong): disagreement 0.95 / 0.97 / 0.94; residual 0.57 / 0.82 / 0.93; steepness 0.84 / 0.90 / 0.94; 1/nu 0.75 / 0.79 / 0.79.
Take-away: disagreement is clearly best in-distribution; residual only catches up under shift; a free steepness baseline matches it under strong shift.

## S-G. Result analysis 3: Accuracy vs solver calls (frozen thresholds)
Image: slides_assets/tradeoff.png
Table (test split; target error 2.63e-3): surrogate-only 2.61e-3 @0% | disagreement 1.59e-3 @18% | combined 1.49e-3 @25% | early 1.52e-3 @25% | residual 1.28e-3 @44% | ANCHOR-style 1.49e-3 @46%.
Take-away: ~20% solver calls cut error ~40%. Under shift the frozen thresholds call the solver on 80-100% of steps: safe but no saving.

## S-H. Result analysis 4: Equal solver budget
Image: slides_assets/matched.png
Table (final error): 
 test @20%: fixed 2.24e-3 | disagreement 1.54e-3 | early 1.65e-3 | residual 1.88e-3
 shift_mild @50%: fixed 9.3e-3 | disagreement 5.9e-3 | residual 7.1e-3 | early 1.03e-2
 shift_strong @50%: fixed 4.8e-2 | disagreement 3.4e-2 | residual 4.5e-2 | early 5.6e-2
Take-away: disagreement never worse than another trigger and significantly better than a fixed interval under shift (Holm p<0.01 at 50%). A static "solve first steps" schedule is worse than fixed under shift.

## S-I. Result analysis 5: Is fewer solver calls really faster?
Image: slides_assets/timing.png
Table (CPU, ms per case, 20 steps): solver-only 305 | disagreement 393 (0.78x) | residual 149 (2.0x) | steepness 110 (2.8x). With a batch of 50: disagreement 61 ms (2.2x faster), solver 137.
Take-away: for this cheap 1D solver the 5-member ensemble costs as much as the steps it saves unless run in batches. Expected to flip for expensive solvers.

## S-J. Conclusion
- Built and tested an adaptive hybrid FNO + solver controller on 1D Burgers with calibrated, frozen thresholds.
- Ensemble disagreement is the most reliable trigger; residual alone is weak in-distribution.
- About 20% solver calls cut the error by about 40% in-distribution; under viscosity shift the controller escalates to the solver.
- Solver fraction does not equal wall-clock time for small problems.
- Contribution: controlled comparison with equal budgets, trivial baselines and shift, not a new framework.

## S-K. Limitations and Future scope
Limitations: one PDE and one initial-condition family; shift only to lower viscosity; correction does not remove already accumulated error; ANCHOR-style baseline is my re-implementation.
Future: ensemble-mean as the proposed step (already halves error with no solver calls); rollback / re-solve window; more PDEs (KdV, Allen-Cahn, 2D NS); expensive solvers and GPU timing; interactive demo app.

## S-L. References: keep Review-1 list and add
[ANCHOR] Roy, Nayak, Goswami, arXiv:2512.19643. [Ibrahim et al.] arXiv:2611.23440. [Ma et al.] arXiv:2402.01960. [PDE-Refiner] Lippe et al., arXiv:2308.05732. neuraloperator library (Kossaifi et al.).
Repo: https://github.com/sawsbuck/MtechMiniprojectResearchFNO
