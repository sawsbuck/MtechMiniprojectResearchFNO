# Stage 3B.2 / 3B.3A consolidated research notes

Date: 2026-12-31. Source run [52951976274](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/actions/runs/52951976274), experiment commit 4b867f4a6aac1fbceea3137e3b208653a2b0166e. Frozen protocol: ../experiments/stage3b2-trajectory.md. Earlier feasibility results remain unchanged.

## Evidence
300 fresh Burgers trajectories, 100 per regime, 20 steps, frozen five-FNO ensemble. 76 regression tests passed. Original accepted local risk target 10% at <=50% correction remains unmet under shift: at 50% corrections mild risk 61.9–81.6% across tested policies; strong 100%. ID several policies meet target. Best observed mean final relative errors at 50% corrections: ID early 0.0538%, mild periodic 0.4233%, strong late 2.0738%; uncorrected 0.1437%, 0.8622%, 5.0694%. These are exploratory selections, not universal optima.

Single-correction counterfactuals: 6000 branches. Benefit = uncorrected final relative L2 minus corrected final relative L2. Mean within-trajectory Spearman correlations between local error and benefit: ID +0.336, mild -0.172, strong +0.114. Harmful branches: 12.45%, 4.40%, 2.15%. Largest local error identifies hindsight best step in 49%, 10%, 2% of cases.

## Stage 3B.3A refinement
Post-hoc analysis of same archives, no new simulations. All 300 counterfactual cases valid; no extra fallback in these branches. Fixed step selected within regime using other 99 trajectories (leave-one-out); every fold selected step 1 for ID and step 20 for mild/strong. Compare to uniform random expected benefit, largest true local error (hindsight, not deployable), and per-trajectory best single correction (hindsight upper bound only). 10,000 trajectory bootstrap resamples, seed 331; percentile intervals conditional on recorded leave-one-out choices, not full training-selection uncertainty.

| Regime | Fixed benefit (percentage points) | Local-max benefit | Oracle benefit | Fixed/oracle ratio (95% interval) | Fixed minus local (95% interval, percentage points) |
|---|---:|---:|---:|---:|---:|
| ID | .027391 | .027472 | .034121 | 80.28% (68.33–88.77%) | -.000081 (-.002406,.001696) |
| Mild | .059849 | .035667 | .084250 | 71.04% (62.80–79.77%) | .024182 (.012444,.036193) |
| Strong | .551331 | .206491 | .586675 | 93.98% (89.13–97.61%) | .344840 (.283875,.402933) |

Fixed policy harm rates: ID 20%, mild 0%, strong 0% observed. Zero observed harm is not a guarantee. Ratio is ratio of means, not mean per-case ratio. Regime-conditioned scheduling assumes regime knowledge; unknown-regime performance remains open. No multiple-comparison adjustment. Local-max and oracle use future information; not online competitors.

## Efficiency
At 50% correction, CPU batch 1 periodic speedup 1.04–1.16x, disagreement .71–.86x, residual .71–.93x; batch 50 periodic 1.46–1.51x, disagreement 1.21–1.23x, residual 1.18–1.23x. These are measured warm rollout timings on CI hardware, not universal performance. Expensive adaptive scoring can erase speedups.

## Interpretation and decision
Local prediction error and eventual correction utility are distinct. Timing alone is a strong baseline, particularly under strong shift. Do not infer attenuation, amplification or cancellation from final-error differences alone; these are hypotheses. Do not claim novelty or generality from one PDE, one ensemble, one horizon. Preserve local risk as separate outcome. Do not tune away original negative result.

Next stage 3B.3B (not launched): freeze a protocol for paired state perturbation propagation, comparing corrected and uncorrected future states, error-vector alignment with reference errors, horizon dependence, and solver vs neural propagation. Use fresh development trajectories and retain untouched confirmation data. Only consider a cheap utility indicator if it beats regime/time and other strong schedules at matched cost. Cross-PDE replication remains essential. 

## Audit status
Update 2027-01-02: The standalone verifier and analysis both completed on 2027-01-01 with no warnings using the original archived arrays. All five original ZIP SHA-256 digests match the GitHub artifacts. The [verified Stage 3B.2 results](stage3b2-verified.json), [Stage 3B.3A analysis JSON](stage3b3a-summary.json), [artifact provenance and retention](stage3b2-artifact-manifest.md), and [updated experiment record](stage3b2-run-record.md) now accompany these notes. See [interpretation and literature context](stage3b3a-interpretation.md) for a clarification of oracle headroom, utility versus local error, and relevance to prior work. No independent model rerun. No new model, code execution, protocol or experiment for 3B.3B; this stage is not started.
