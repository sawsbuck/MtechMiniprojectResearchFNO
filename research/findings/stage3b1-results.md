# Stage 3B.1 — Reliability–cost feasibility characterization: findings

Recorded 2026-12-31. Exploratory reanalysis, not independent validation. See [frozen protocol](../experiments/stage3b1-feasibility-cost.md). The project title remains **Reliability-Aware Adaptive Correction of Neural Operators for Efficient PDE Simulation**.

## Evidence record and reproducibility

- Source: [Stage 3B.0 run 52919453682](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52919453682) at d28388b9d60dfce6c550b661fe9090912b7fd233. Downloaded all three raw archives; SHA-256 matches published artifact digests. Independently verified source manifest commit, calibration/checkpoint hashes, 600 distinct initial-state hashes, reference SHA-256, raw schemas and original prevalence. All 72 original selector/pool optimum pairs (best risk at 50%, minimum cost at 10%, joint status) reproduced from raw arrays. The existing Stage 3B.0 negative result is unchanged.
- Source predictor is the frozen five-FNO ensemble mean. 12 pools (3 regimes × 4 generators), 4,000 candidate states per pool. Each pool uses 200 trajectories × 20 steps. The same states are relabeled at each alternative local relative-L2 tolerance; the generator actions, including the original greedy oracle, remain fixed. No new simulation, training or calibration was performed.
- Ten tolerance multipliers; exact tied-threshold sweeps, 20 budget grid points per setting, 720 selector summaries and 14,400 risk-budget grid rows. 500 paired trajectory bootstrap resamples per regime for optimistic oracle quantities. Score intervals for the wider grid were not computed; they are exploratory point estimates. 
- Code: `stage3b1.py`, `plot_stage3b1.py`, `tests/test_stage3b1.py`; five synthetic tests passed by direct invocation (pytest was not installed in the analysis environment; full repository suite not rerun). Test oracle minimum independently against exhaustive binary subset search. See `results/stage3b1/provenance.json` for input hashes and runtime versions. 
- Reproduce: download ID/mild/strong artifacts as `id.zip`, `mild.zip`, `strong.zip` in one directory. From repo root run `python stage3b1.py --archives PATH`, then `python plot_stage3b1.py`. Run `python -m pytest -q tests/test_stage3b1.py` where pytest is available. The committed grid is gzip-compressed; the script emits uncompressed CSV. 
- Results: [summary](../../results/stage3b1/summary.csv), [prevalence and uncertainty](../../results/stage3b1/prevalence.csv), [budget grid](../../results/stage3b1/budget_grid.csv.gz), [timing bounds](../../results/stage3b1/timing_bounds.csv), [figure](../../results/stage3b1/feasibility_map.png).

![Minimum correction at 10% risk](../../results/stage3b1/feasibility_map.png)

## 1. Operating regions are tolerance- and state-dependent

Number passing the empirical 10% accepted local violation risk and <=50% correction budget. Denominators are four oracle pools and 20 observable score-pool combinations in each regime; these are not independent replication counts.

| Tolerance multiplier | ID oracle / scores | Mild oracle / scores | Strong oracle / scores |
|---|---|---|---|
| 0.25 | 4/4; 11/20 | 0/4; 0/20 | 0/4; 0/20 |
| 0.5 | 4/4; 19/20 | 0/4; 0/20 | 0/4; 0/20 |
| 0.75 | 4/4; 20/20 | 0/4; 0/20 | 0/4; 0/20 |
| 1 (original) | 4/4; 20/20 | 0/4; 0/20 | 0/4; 0/20 |
| 1.25 | 4/4; 20/20 | 0/4; 0/20 | 0/4; 0/20 |
| 1.5 | 4/4; 20/20 | 3/4; 0/20 | 0/4; 0/20 |
| 2 | 4/4; 20/20 | 4/4; 7/20 | 0/4; 0/20 |
| 3 | 4/4; 20/20 | 4/4; 18/20 | 0/4; 0/20 |
| 4 | 4/4; 20/20 | 4/4; 20/20 | 0/4; 0/20 |
| 8 | 4/4; 20/20 | 4/4; 20/20 | 0/4; 0/20 |

The original epsilon0=0.0011859748975344873 (~0.1186% relative-L2 error) remains a historical reference, not a universal engineering requirement. At ID epsilon0, no correction is necessary to meet target risk; at 0.25 epsilon0, disagreement requires 19.25–25.20% vs oracle 18.33–22.43% across pools, demonstrating ranking value under stricter tolerances. Strong shift remains predictor-limited at every tested multiplier: even at 8 epsilon0, optimistic minimum correction is 67.13–69.25%, before cost of any actual indicator.

## 2. Mild shift separates predictor and ranking limitations

Minimum correction for 10% risk, in percent. Norm-resid = solution-normalized residual, an ANCHOR-inspired score (not a reproduction of the full policy).

| Tolerance | State generator | Oracle | Disagreement | Norm-resid | R1 |
|---|---|---:|---:|---:|---:|
| 1 | FNO | 67.58 | 88.40 | 88.10 | 94.15 |
| 1 | Solver | 63.58 | 78.70 | 76.45 | 85.85 |
| 1 | Periodic | 65.23 | 83.23 | 80.90 | 89.20 |
| 1 | Greedy oracle | 64.58 | 81.95 | 91.35 | undefined |
| 1.5 | FNO | 50.95 | 72.33 | 74.38 | 80.75 |
| 1.5 | Solver | 44.95 | 59.98 | 50.90 | 60.13 |
| 1.5 | Periodic | 47.43 | 64.33 | 62.13 | 69.68 |
| 1.5 | Greedy oracle | 45.13 | 60.30 | 67.85 | 79.78 |
| 2 | FNO | 37.60 | 57.50 | 60.20 | 70.93 |
| 2 | Solver | 30.48 | 44.43 | 36.40 | 41.33 |
| 2 | Periodic | 33.23 | 48.18 | 45.85 | 52.88 |
| 2 | Greedy oracle | 30.58 | 44.50 | 48.68 | 59.68 |
| 3 | FNO | 18.23 | 30.30 | 26.18 | 46.73 |
| 3 | Solver | 11.35 | 15.55 | 14.60 | 14.13 |
| 3 | Periodic | 14.08 | 20.10 | 19.35 | 24.93 |
| 3 | Greedy oracle | 11.38 | 15.60 | 15.95 | 24.90 |

At 1.5×, the oracle passes in three of four pools but no score does; oracle bootstrap feasibility fractions range 37.2–97.8%, so the boundary is uncertain. At 2×, all oracle pools pass (500/500 draws in each), but observable scores pass in only 7 of 20 combinations. E.g. on FNO-only states, even the best tested score (disagreement) needs 57.5% correction versus a 37.6% oracle minimum (gap 19.9 pp). On periodic states, norm-resid needs 45.85% vs 33.23% oracle (gap 12.63 pp), beating disagreement's 48.18% at this point. At 3× both disagreement and norm-resid pass in all four pools; neither universally dominates. These are exact *hindsight* thresholds, not deployable learned thresholds, and indicate a candidate region where ranking/calibration investigations may be useful. No claim of speedup or of a general ordering under closed-loop correction.

## 3. Computational break-even is a separate constraint

Corrected audit CPU ID wall times, full rollout per case:

| Batch | Solver-only (s) | Ensemble mean-only (s) | Mean-only relative speed | Illustrative correction ceiling |
|---|---:|---:|---:|---:|
| 1 | 0.152802 | 0.226734 | 0.674x | No nonnegative budget |
| 50 | 0.087109 | 0.034500 | 2.525x | 60.39% |

Assuming additive cost for always-predict then correct, no extra indicator overhead, and linear correction cost, b < 1 - Cmean/Csolver. At batch 1 even mean-only was slower than solver-only; at batch 50 an optimistic modeled window is below 60.39%. Independently, component times estimate a 55.26% ceiling for five forwards before extra assessment; for the different single-model + R1 predictor the component ceiling is 91.31%, **not** applicable to ensemble errors. The component experiment did not record a separate batch size for each value.

At epsilon0 every mild oracle minimum exceeds both illustrative ensemble ceilings; the current tested predictor is infeasible even under the optimistic cost model on those fixed pools. At 2× mild FNO-only, disagreement (57.50%) passes the batch-50 standalone-cost ceiling but not the component ceiling or benchmark. For periodic states, disagreement and norm-resid meet both model ceilings and 50% correction budget. This identifies a *candidate* joint opportunity, not established wall-clock savings: no matched closed-loop ensemble-mean adaptive timing for this shift was measured; sparse subsets, cache, batching, hardware, assessment overhead and problem-specific solver cost can invalidate the additive estimate.

## 4. Research decision

- Preserve the strict original negative result. Do not change the official benchmark to make the existing method appear successful.
- The data justify distinguishing **predictor limitation**, **ranking limitation**, **calibration limitation** and **computational limitation**, rather than immediately proposing a new algorithm. There is a ranking-limited operating region under mild shift, reinforcing the feasibility-first approach.
- Next: freeze a small Stage 3B.2 protocol assessing the association of local error and trajectory error, and measure comparable actual runtime of the same ensemble-mean predictor plus each indicator versus numerical solver, under representative batch sizes/shift. In particular compare periodic, cheap normalized residual and disagreement at matched logical correction budgets. Test on fresh exploratory trajectories if new sequential rollouts are needed; use the original tolerance alongside selected sensitivity points and retain unchanged confirmatory reservation. Investigate strong shift primarily as predictor-limited, not as an audit-assisted recalibration problem.
- Cross-PDE validation is a core goal; choose a contrasting problem (KS candidate) only after defining a numerical reference, training workload and transferable evaluation API. No new intervention until the remaining diagnostics identify a credible benefit.

Limitations: one PDE, one architecture, same five-member mean, one predictor step and horizon, three viscosity ranges, four fixed state-generation policies. No new predictor-quality or temporal-stride data, no true deployment guarantees, and no novel-method or novelty claim. Scores are fixed absolute ranks within pools; alternative epsilon labels do not recreate state generators or change thresholds in a real policy.
