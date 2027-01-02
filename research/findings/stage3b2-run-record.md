# Stage 3B.2 experiment log — completed and audited

Date: 2026-12-31. Parent: Stage 3B.1 at d26770f87c360b6043720d28f5b1a9d17d8be859. [Frozen protocol](../experiments/stage3b2-trajectory.md), protocol commit 55c9dde578fa17aa58628d7c9401c550c273ce36. Experiment code commit 4b867f4a6aac1fbceea3137e3b208653a2b0166e. [Actions run 52951976274](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52951976274) launched.

Research question: do correction timing, state evolution and local error differ in their influence on global trajectory accuracy? Measure actual end-to-end CPU cost in separate unlabeled warm throughput/latency runs.

Pre-experiment checks:
- Stage 3B.0 archives rechecked against original published SHA-256; collected 600 prior initial-condition hashes into a frozen exclusion list.
- Nine new synthetic tests passed locally via direct invocation (local analysis environment lacks PyTorch/pytest). Full existing + new test suite is the first CI job; the three regime experiments depend on that job passing.
- No fresh evaluation outcomes inspected and no earlier results/branches or model checkpoints changed.
- Archive verification code prepared separately before results; it recomputes summaries from recorded arrays and checks artifact/source provenance. It does not rerun the FNO/numerical solver from source.
- CI environment uses CPU PyTorch 2.7.1, neuraloperator 2.0.0, NumPy 2.6.0, SciPy 1.18.1 to match the earlier recorded core dependency versions. Entire installed environment retained in artifacts.
- No GPU training or hardware purchases needed. Future CPU/GPU timing comparisons are separate work.

**Pre-run pending checks (historical):** full test suite, all 3 regime jobs, aggregation, raw artifact verification. No findings were assumed at launch.

## Closeout (2027-01-01 audit; documented 2027-01-02)

- [Original run 52951976274](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52951976274) completed successfully: test, three regime jobs and aggregate all passed. The original tests artifact records 76 passed in 136.57 seconds.
- All five artifact ZIP byte digests matched their published GitHub SHA-256 values. The standalone archive verifier and single-correction analysis already ran on 2027-01-01, from the exact original ZIPs and repository scripts at 6ae66f142721ebc7a40e3ddd234678e80acedea4. Audit Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0; no warnings.
- Verified 300 distinct fresh initial-condition hashes (disjoint from the recorded 600 prior exclusions), 78 raw policy runs, 84 policy summaries, 42 paired comparisons, 6,000 counterfactual branches, 180 timing repeats and 60 timing summaries. Archive verification and summary recomputation are not a fresh model or solver run or an independent rerun of reference trajectories.
- The machine-readable [verification result](stage3b2-verified.json) and [Stage 3B.3A analysis result](stage3b3a-summary.json) are unchanged copies of the prior audit output. See the [archive manifest](stage3b2-artifact-manifest.md) for digests and provenance.
- [Consolidated findings](stage3b3a-consolidated.md) and [interpretation and literature context](stage3b3a-interpretation.md) summarize the findings and limitations. Raw archive is retained separately by the researcher. All full predicted histories for counterfactuals were not recorded.
- Stage 3B.2 / 3B.3A verification and documentation closeout complete; Stage 3B.3B **not started**. No new model, protocol, code execution or experiment was launched for this 2027-01-02 documentation update.
