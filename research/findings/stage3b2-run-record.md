# Stage 3B.2 experiment log — pending results

Date: 2026-12-31. Parent: Stage 3B.1 at d26770f87c360b6043720d28f5b1a9d17d8be859. [Frozen protocol](../experiments/stage3b2-trajectory.md), protocol commit 55c9dde578fa17aa58628d7c9401c550c273ce36. Experiment code commit 4b867f4a6aac1fbceea3137e3b208653a2b0166e. [Actions run 52951976274](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52951976274) launched.

Research question: do correction timing, state evolution and local error differ in their influence on global trajectory accuracy? Measure actual end-to-end CPU cost in separate unlabeled warm throughput/latency runs.

Pre-experiment checks:
- Stage 3B.0 archives rechecked against original published SHA-256; collected 600 prior initial-condition hashes into a frozen exclusion list.
- Nine new synthetic tests passed locally via direct invocation (local analysis environment lacks PyTorch/pytest). Full existing + new test suite is the first CI job; the three regime experiments depend on that job passing.
- No fresh evaluation outcomes inspected and no earlier results/branches or model checkpoints changed.
- Archive verification code prepared separately before results; it recomputes summaries from recorded arrays and checks artifact/source provenance. It does not rerun the FNO/numerical solver from source.
- CI environment uses CPU PyTorch 2.7.1, neuraloperator 2.0.0, NumPy 2.6.0, SciPy 1.18.1 to match the earlier recorded core dependency versions. Entire installed environment retained in artifacts.
- No GPU training or hardware purchases needed. Future CPU/GPU timing comparisons are separate work.

**Pending:** confirm full test suite, all 3 regime jobs, aggregate, and raw artifact verification. Do not treat this run as a successful experiment or infer results while it is in progress. Review findings and deviations before any new experiments, model design, online calibration, or cross-PDE implementation.
