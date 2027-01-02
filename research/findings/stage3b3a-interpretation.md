# Stage 3B.3A — Interpretation, claim boundaries and literature context

Dated 2027-01-02. This is a documentation-only extension to the [consolidated results](stage3b3a-consolidated.md), based on the recorded Stage 3B.2 experiment and the already-executed Stage 3B.3A analysis. No fresh numerical experiments, model inference, training, policy development, or Stage 3B.3B implementation. The project title remains **Reliability-Aware Adaptive Correction of Neural Operators for Efficient PDE Simulation**.

## 1. What the results actually constrain

The research has accumulated distinct negative and positive results. They must not be collapsed into a generic statement that the method works or fails.

| Question | Completed evidence | What it means |
|---|---|---|
| Is low accepted-step violation risk feasible for the fixed predictor? | In 3B.0, even perfect fixed-pool selection of mild-shift candidates needs 63.58–67.58% hypothetical corrections at the original 10% risk goal, across four state generators. | The violation prevalence itself is a bottleneck on those pools. Improving the ranker or calibrator alone cannot solve the stated fixed-pool problem at a 50% budget. |
| Is this finding sensitive to the tolerated error? | In 3B.1 at 2× the original tolerance, all four mild oracle pools pass the joint target, but only 7/20 tested observable score/pool combinations do. | The ranking bottleneck appears in an operating region where the oracle is feasible. This is a sensitivity result, not a replacement for the original threshold or a deployable policy. |
| Does correction placement change global accuracy? | In 3B.2 at ten of twenty steps, early scheduling had the smallest observed mean final error in ID, periodic in mild shift, late in strong shift (with ties in ID). | Under the same logical budget, there are material timing effects. Ranking by final mean alone does not establish superiority on risk or overall trajectory accuracy. |
| Does the largest instantaneous error identify the most useful single correction? | In 3B.3A, only 49%, 10%, and 2% of trajectories identify the hindsight best step by maximum local error in ID, mild, and strong shift. | This offline indicator is not equivalent to marginal final-time benefit. It is deliberately privileged by knowledge of all twenty candidate local errors. |
| Can adaptive scoring cost erase the advantage? | In the 3B.2 warm CPU timing runs, periodic scheduling was faster than solver-only at batch 1; both measured adaptive policies were slower at the same 50% logical budget. | Actual latency and throughput require their own comparator; a lower solver-step count is not a speedup guarantee. |

Sources: [3B.0](stage3b0-results.md), [3B.1](stage3b1-results.md), [3B.2 audit](stage3b2-verified.json), [3B.3A analysis](stage3b3a-summary.json). Each result is exploratory. The fixed-pool oracle is not a closed-loop impossibility bound; a different policy changes future candidate states. The original tolerance (approximately 0.1186% local relative L2) is a calibrated benchmark, not a universal application safety limit.

## 2. Remaining value of sophisticated selection: the single-correction headroom

The existing summary already gives a useful economic bound for the specific intervention that replaces exactly one FNO step in its otherwise uncorrected rollout. Express the reported mean final relative L2 errors as percentages. Subtract the existing mean benefits from the matching FNO-only mean. Values below are arithmetic restatements of archived summary statistics, rounded, not new model measurements.

| Regime | FNO-only final error (%) | Regime-conditioned fixed step final error (%) | Per-trajectory hindsight best single step final error (%) | Remaining headroom (percentage points of final error) |
|---|---:|---:|---:|---:|
| ID | 0.14374 | 0.11635 | 0.10962 | 0.00673 |
| Mild shift | 0.86225 | 0.80240 | 0.77800 | 0.02440 |
| Strong shift | 5.06942 | 4.51809 | 4.48275 | 0.03534 |

The fixed step captures 80.28%, 71.04%, and 93.98% of the mean available single-correction benefit, respectively. The last row's remaining headroom is only about 0.78% of the mean final error of the regime-conditioned fixed policy (0.03534 / 4.51809); it is not a 94% reduction in error. For ID and mild shift the analogous relative headroom is about 5.8% and 3.0%. All values are specific to the completed cohort, frozen predictor and twenty-step horizon.

This is a practical argument for comparing against strong, cheap schedules before adding an expensive predictor of correction benefit. If the improvement ceiling in this setting is small, chasing it at appreciable extra cost is unlikely to be worthwhile. It does not show that the same ceiling holds for arbitrary multi-correction policies, different horizon lengths, unknown regimes, or other models. Regime-conditioned fixed schedules know the regime; an operational comparator needs to use only information actually available at decision time. In the synthetic experiments the viscosity parameter was supplied, but this need not hold for deployment settings.

Post hoc selection was evaluated leave-one-trajectory-out within each regime; all folds picked the same fixed step. Percentile intervals are conditional on these historical selections. Neither this nor the small empirical oracle-headroom justifies a claim about finite-sample generalization. An oracle with an option to make no correction would in principle be a different comparator, though the archived single-step hindsight best has no observed negative utility here.

## 3. Accuracy, reliability and compute are not interchangeable

Selected 50% logical-budget results from the existing 3B.2 audit. Mean final error and risk are percentages; speed is solver-only time divided by policy time. The timing cohorts are the smaller prespecified warm subsets, not the 100-case accuracy cohorts.

| Regime | Policy | Mean final error (%) | Accepted local risk (%) | Batch 1 speedup | Batch 50 speedup |
|---|---|---:|---:|---:|---:|
| ID | Periodic | 0.0831 | 8.5 | 1.16× | 1.46× |
| ID | Viscosity + time | 0.0538 | 0.0 | 1.16× | 1.49× |
| ID | Disagreement | 0.0629 | 2.2 | 0.86× | 1.23× |
| ID | Normalized residual | 0.0726 | 6.3 | 0.93× | 1.23× |
| Mild | Periodic | 0.4233 | 69.9 | 1.09× | 1.50× |
| Mild | Viscosity + time | 0.5650 | 61.9 | 1.16× | 1.50× |
| Mild | Disagreement | 0.5633 | 62.4 | 0.80× | 1.21× |
| Mild | Normalized residual | 0.4885 | 69.2 | 0.79× | 1.18× |
| Strong | Periodic | 2.3426 | 100 | 1.04× | 1.51× |
| Strong | Viscosity + time | 3.8270 | 100 | 1.06× | 1.51× |
| Strong | Disagreement | 3.8270 | 100 | 0.71× | 1.22× |
| Strong | Normalized residual | 3.6848 | 100 | 0.71× | 1.19× |

- Mild: periodic has a lower observed mean final error and better timing than both adaptive scores, but disagreement has lower observed accepted local risk. Thus periodic is not strictly better on every metric. All fail the original risk criterion.
- Strong: periodic is better on observed mean final error and timing than both adaptive scores, with equal observed 100% accepted violation risk. This is a descriptive comparison at one budget; it is not statistical proof of timing dominance or a claim that periodic is superior in general.
- Viscosity + time reproduces the early schedule's recorded aggregate final mean, P90 and risk at the 50% budget in all three regimes. In strong shift, disagreement and local-label also have the same aggregate results as early scheduling. This is consistent with effective front-loading, but aggregate equality alone does not prove identical action masks. The adaptivity label does not establish meaningful diversity of actions or benefit.
- In 3B.1, an earlier batch-1 audit had the ensemble slower than the solver, whereas 3B.2 FNO-only is faster on the measured runners (1.14–1.43× across regimes at batch 1). These timings should not be pooled across hardware or protocols. Neither invalidates the other. Report the same-run comparison, then reproduce it on target hardware before making a product-level efficiency claim.
- A known schedule can skip FNO evaluation on selected correction steps. A score-based fallback often has to evaluate the neural candidate before rejecting it. Even in an illustrative homogeneous cost model, the schedule cost per step is approximately (1−b) c_F + b c_S while always-predict-then-correct costs approximately c_F + c_score + b c_S. Here b is the selected correction fraction and c_F, c_S are the corresponding per-step compute costs. Real branching, batching, cache, deadline guards and fallback behavior depart from the model. Do not charge offline label work as deployment compute or exempt online audits/oracle labels from actual work.

The resulting evidence highlights a trajectory-utility bottleneck alongside predictor, ranking, calibration and runtime bottlenecks. This is a classification of observed failure modes, not a new learning algorithm.

## 4. Why accurate local replacement need not help final accuracy

Notation for a single correction at step t on an existing FNO-only trajectory:
- F is the frozen learned one-step map, S the numerical one-step map, and x_t the state before the step.
- The replacement perturbation is d_(t+1) = S(x_t) − F(x_t). It is the correction of the same-state prediction, not a reset to the true reference trajectory at t+1.
- Let y_T be the uncorrected FNO terminal state and z_T the terminal state after the single replacement and subsequent FNO steps.
- Let r_T be the numerical reference at terminal time. Define e = y_T − r_T and δ = z_T − y_T.

For the difference in squared terminal error the following identity is exact:

    ||e||² − ||e + δ||² = −2 <e, δ> − ||δ||².

For squared *relative* L2 error, divide both sides by ||r_T||² (when nonzero, or apply the same agreed denominator stabilization). The experiment instead reports the unsquared relative L2 reduction. For each fixed reference and trajectory its sign agrees with the squared difference, but the magnitudes and aggregated rankings need not coincide.

Define directional alignment A = −<e,δ>/(||e|| ||δ||) if both norms are nonzero. Then the terminal squared improvement is 2 ||e|| ||δ|| A − ||δ||². It is positive only when 2 ||e|| A > ||δ|| (for nonzero perturbation). Even a correction initially directed toward the same-state solver output can have an adverse final effect if the propagated perturbation is misaligned, overshoots, or eliminates an error that later counterbalances another one. In a scalar example, two additive prediction errors +2 and −1.5 produce final error +0.5. Removing the first error leaves −1.5: the immediate correction improves that step but worsens terminal error. This example is algebraic, not an observed Burgers trace.

There is also a separate propagation effect. With M future applications of F (counting zero if this is the terminal step), δ equals F^M(F(x_t)+d) − F^M(F(x_t)), where F^M denotes composition. For small d where the differentiable approximation is valid, δ ≈ J_M d, where J_M is the Jacobian product along the original future rollout. For a differentiable squared terminal objective, the first-order utility is −2 <J_M^T e,d>. This is the elementary adjoint viewpoint: the magnitude of the local error is only one ingredient; its direction and downstream sensitivity matter. The exact finite perturbation identity remains valid even where linearization is poor.

For smooth periodic viscous Burgers solutions u and v at the *same* viscosity ν, the difference w=u−v satisfies w_t + (a w)_x = ν w_xx for a=(u+v)/2. Integration by parts yields

    (1/2) d/dt ||w||² = −ν ||w_x||² − (1/2) ∫ a_x w² dx.

Diffusion dissipates spatially varying perturbations. Negative a_x (compression) can contribute positively to difference energy. This is a property of the physical PDE, not a guarantee about the learned operator or all initial conditions. The relationship between this physical mechanism, the learned map, and the observed single-correction utility has not been measured. Also, relative error can rise as reference energy decreases, even if absolute error declines. The fixed end-of-rollout objective inherently gives the final correction zero intervening FNO steps to propagate through; it should not be treated as evidence for a universal late-correction rule.

**What is known:** 6,000 paired replacement effects and their final errors, mean rank correlations and harm rates. **What is not known:** the intermediate vector perturbations, alignment and propagation gains. The existing archive does not contain full predicted state histories for each counterfactual; the identity above cannot be decomposed numerically from scalar mean final-error summaries. Do not present cancellation, contraction, spectral damping or instability as mechanisms established by these experiments.

## 5. Relevant literature and how it constrains the contribution

This is a focused literature context, not a complete priority or novelty search. The sources are primary publications or author manuscripts.

| Source | Existing idea | Specific relevance and distinction |
|---|---|---|
| Mani & Mavriplis, *Error estimation and adaptation for functional outputs in time-dependent flow problems* (JCP, 2010), [DOI](https://doi.org/10.1016/j.jcp.2009.09.034). | Adjoint-weighted estimation of temporal errors affecting output quantities. | Local magnitude is not sufficient for controlling a specific global output; this is established numerical analysis. Their task is temporal discretization and residual allocation, not pretrained FNO-or-solver switching under viscosity shift. |
| Meisrimel & Birken, *Goal Oriented Time Adaptivity Using Local Error Estimates* (2020), [DOI](https://doi.org/10.3390/a13050113). | Use local error estimates for adaptive time discretization in relation to the chosen quantity of interest and compare with dual-weighted residual methods. | Gives conceptual grounding for budget allocation toward the final or integrated error rather than immediate error alone. The objective choice must be explicit. |
| Jha, *Residual-based error corrector operator to enhance accuracy and reliability of neural operator surrogates of nonlinear variational boundary-value problems* (2024), [paper](https://arxiv.org/abs/2306.12047). | Residual-linearization-based correction and goal-oriented accuracy for surrogate outputs used in downstream tasks. | Physics-driven NO correction and goal-oriented reliability already exist. The method addresses nonlinear variational boundary-value problems; the present experiment explores the *placement* of a same-state solver replacement in an autoregressive rollout. |
| McCabe et al., *Towards Stability of Autoregressive Neural Operators* (TMLR, 2023), [paper](https://arxiv.org/abs/2306.10619). | Sources of error growth in autoregressive NOs and architectural remedies. | Learned evolution stability is established prior art. Our pretrained predictor is held fixed, so findings concern correction decisions rather than a better architecture. |
| Lippe et al., *PDE-Refiner* (NeurIPS, 2023), [paper](https://arxiv.org/abs/2308.05732). | Identifies inadequate representation of non-dominant spatial frequencies as a failure mode and proposes refinement. | Supports spectral imbalance as a plausible mechanism in autoregressive prediction, but not evidence of that mechanism in our Burgers data. |
| Wei et al., *INC: An Indirect Neural Corrector for Auto-Regressive Hybrid PDE Solvers* (NeurIPS, 2025), [paper](https://arxiv.org/abs/2511.12764). | Examines amplified errors from direct learned corrections and embeds corrections within solver equations, including Burgers and KS examples. | Directly relevant prior work on perturbation propagation in hybrid solvers. Their hybrid is a physics backbone with learned corrections; ours is a learned primary stepper with intermittent numerical replacements. Neither the mechanism of error growth nor hybrid correction is new in itself. |
| Roy, Nayak & Goswami, *ANCHOR: Error-Controlled Adaptive Numerical Correction for Neural Operator Time Marching* (v2, 2026), [paper](https://arxiv.org/html/2512.19643v2). | Tracks normalized residual via an EMA and uses a time-decaying threshold, with solver control for a specified number of steps; dissipative systems motivate this choice. | Closest direct reference for adaptive neural/numerical switching. Time-dependent thresholds and dissipative-system adaptation are already documented, not novelty claims. Our normalized residual in the fixed-quota comparison is ANCHOR-inspired, not a reproduction of this complete method. Their residual correlation with current rollout error is a different quantity from our within-trajectory association of *true local error* and *eventual single-correction utility*. |

**Defensible current contribution:** a reproducible, controlled empirical diagnosis of the distinction between local-risk feasibility, marginal correction utility and real compute cost under viscosity shift, with strong scheduling comparators and an explicit record of negative results. The study has not established an improvement suitable for arbitrary PDEs, proven a new algorithm, or replicated the full ANCHOR method.

Do not promote the observation to a universal statement like "the last step is optimal," "uncertainty is useless," or "adaptive correction is slower." Stronger evidence would be needed to make cross-model and cross-PDE claims. The fixed original target and all failed configurations remain part of the evidence.

## 6. Stage boundary

The audit and primary machine-readable evidence are now preserved and the interpretation is documented. This note specifies no new experimental protocol, trained model, implementation or executed analysis for Stage 3B.3B. Further experiments and movement into that stage require a separate decision. The report milestone and main branch remain unchanged.
