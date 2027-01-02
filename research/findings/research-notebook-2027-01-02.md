# Research notebook: correction as physics, search and resource allocation

2027-01-02. Exploratory thought experiments only, following the [verified Stage 3B.3A interpretation](stage3b3a-interpretation.md). The existing completed findings are not changed. This notebook is **not an approved protocol, implementation plan, experiment, new stage, or novelty claim**. The restriction on running experiments and code remains in effect. Repository observations refer to commit [5009485](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/commit/5009485acc4b3d26c011cde92e0c01befd1ff5e3).

## 1. A solver correction may preserve exactly the error we want to remove

**Code-reading observation.** In [solver.py](../../solver.py), initial conditions are zero-mean trigonometric series. The Fourier solver multiplies nonlinear derivative terms by the wavenumber, and the linear zero mode has multiplier one. Its resampling retains the zero Fourier mode. Thus the ideal discrete advancement preserves the input mean (up to floating-point arithmetic). In contrast, [model_lib.py](../../model_lib.py) returns the neural output or its increment with no explicit zero-mean projection; [stage3b2.py](../../stage3b2.py) uses an ensemble mean and makes solver replacements from the current rollout state. There is no explicit restoration of the initial mean in that path. No prediction was evaluated while making this observation; the actual sizes of mean errors are unknown.

Let m(x) denote the spatial mean of a state. A physical solver S of periodic viscous Burgers obeys

    m(S(x)) = m(x).

Imagine the surrogate has introduced nonzero mass error by time t. A later solver action will in general preserve the *incorrect current mean*. It is locally accurate with respect to the input it receives, but does not restore the invariant of the original physical trajectory. If all subsequent actions use S, the mean error remains. A local-error detector compares against S(x_t), not against a reconstructed state with the proper history, so perfect local accuracy cannot ensure a proper global invariant.

This is a different and very concrete reason why the two metrics in Stage 3B.2 diverge. It is a structural possibility demonstrated by the code path and conservation law, not a measured cause of the results. A same-state solver should not be described as resetting the simulation to ground truth.

There is a subtle secondary effect from Burgers' Galilean symmetry. For a solution u of u_t + u u_x = ν u_xx, define

    v(x,t) = u(x−ct,t)+c

for constant c (periodic shifts). Then v_t + v v_x = u_t − c u_x + (u+c)u_x = u_t + u u_x, so v also solves Burgers. An isolated constant bias of c in the starting state for a segment is therefore associated not only with an offset but with a phase shift of c times the segment duration. Subtracting that bias later need not undo the location error. This makes it plausible that mean drift and spatial alignment can affect correction value differently. It does not prove that these effects are present in our recorded trajectories.

## 2. The correction with zero solver calls

The cheapest candidate correction is to exploit an invariant we already know. Let y be any predicted N-point state, m0 the spatial mean of the original initial condition, and 1 the all-ones vector. Restore the mean by projecting onto the affine subspace m(y)=m0:

    P_m(y) = y − (mean(y)−m0) 1.

For any reference r with mean m0, orthogonality yields the exact identity

    ||y−r||² = ||P_m(y)−r||² + N(mean(y)−m0)².

The improvement is nonnegative for the instantaneous squared L2 error and is exactly the removed error in the zero Fourier mode. The same statement holds for squared relative L2 when the reference denominator is fixed and nonzero. It requires no label or classical step.

A stronger constraint for smooth periodic viscous Burgers solutions is dissipative energy: (1/2) d||u||²/dt = −ν||u_x||² ≤ 0. Since mean is constant, the centered energy is also nonincreasing. If a discrete target is known to lie in the closed convex set

    C = {w : mean(w)=m0, ||w−m0 1|| ≤ R0},

where R0 is a justified initial centered-norm upper bound, the Euclidean projection onto C cannot increase the error relative to that target. As in the closest prior work below, center y, scale down the centered component only when its norm exceeds R0, and restore m0. Importantly, if the radius is chosen from an already inaccurate surrogate state, the *global reference* may not lie in that changing set. The theorem is conditional on target admissibility; the finite-grid numerical energy bound and reference roundoff would have to be checked before claiming rigorous discrete guarantees. Mean conservation follows from the actual solver algebra; energy monotonicity of its time discretization is not asserted from code inspection.

**A useful one-sided reliability witness follows without correcting anything.** If S(x) has the same mean as x,

    ||y−S(x)|| ≥ √N |mean(y)−mean(x)|.

If also ||S(x)|| ≤ ||x|| and denominator stabilization is η≥0, then

    ||y−S(x)|| / (||S(x)||+η) ≥ √N |mean(y)−mean(x)| / (||x||+η).

This is a lower bound, never an upper bound. If the lower bound exceeds a selected tolerance, the step is bad under those assumptions; if it is small or zero, it says almost nothing about accuracy. The denominator condition needs independent support for the numerical solver, not just the continuous PDE. Similarly the distance to a known admissible set lower-bounds error to any member of that set. [signals.py](../../signals.py) already includes changes of mean indirectly in its trapezoidal residual; the spatially averaged RHS is zero. An explicit mean witness avoids FFTs and separates constraint defect from other contributions, but it does not replace the residual or uncover errors within the admissible set.

The local and global variants of projection must not be confused: restoring the mean of current x can only correct the *increment* of the mass error and reduce distance to S(x); restoring m0 addresses accumulated error relative to the original reference, but is not guaranteed to match S(x) when the previous state is already biased. Applying either at one instant cannot guarantee a decrease in later autoregressive error.

### Closest literature — unusually relevant

Ibrahim S. Elshazly, Khaled H. Khashan and Amr M. Y. Abdelaty, [Physical-Admissibility Projection and Split-Conformal Calibration for Burgers Neural Operators](https://doi.org/10.3390/math14213896), 26 October 2026. They impose a mean and centered-energy projection and separately study uncertainty bands. Their setup maps inputs to one final-time field, not a twenty-step FNO/solver rollout. The reference comparison uses a Cole–Hopf formulation and an independent spectral solver. Their results emphasize that satisfying invariants is not equivalent to accurate prediction and that shifted coverage remains unguaranteed. This is particularly close prior art: projection itself, a mean/energy constraint, and projection combined with conformal calibration must not be claimed as new ideas. Our possible distinct question is how much of the observed failure is an accumulated invariant defect versus other sources of trajectory error, and what an almost free constraint baseline does to the cost comparison. Nothing has been evaluated here.

## 3. A symmetry can act like an additional predictor without new training

The training generator varies viscosity and Fourier coefficients, but all initial conditions are generated with zero mean. For any initial field with a nonzero known mean m0 there is an exact reduction to the zero-mean periodic Burgers problem. Let w0 = u0−m0, let w evolve under Burgers, and recover u(x,t)=w(x−m0 t,t)+m0.

Conceptually, if an FNO is accurate on centered states, a wrapper could map a nonzero-mean input into the known class and transform the answer back, rather than asking the network to learn an avoidable coordinate-frame shift. Fractional shifts require an appropriately accurate periodic interpolation convention. This is not a way to solve genuine viscosity shift and does not show empirical benefit with the trained checkpoints. It is an example of distinguishing **physical shift** (different dynamics) from a **representation shift** (equivalent physical dynamics in a different frame).

The same idea provides an agreement check without independent models. Suppose Q is an isometric discrete spatial shift, and the exact numerical map obeys S(Qx)=Q S(x). For any F:

    ||F(Qx)−Q F(x)|| ≤ ||F(Qx)−S(Qx)|| + ||F(x)−S(x)||.

Thus a large symmetry defect certifies that at least one of those absolute errors is large; it does not identify which. An exactly equivariant but wrong model can have zero defect. The raw coordinate field is included in our [model](../../model_lib.py), so translation equivariance is not enforced by construction in the inspected wrapper; actual symmetry defects are not measured. Integer shifts are more straightforward on the grid than arbitrary fractional shifts. Two calls to a *single* FNO could be cheaper than a five-member ensemble but are a different predictor/cost baseline; two five-member passes are more expensive than the existing one. This is a thought experiment, not a recommendation to replace the ensemble or a claim of a new score.

Relevant prior art:
- Helwig et al., [Group Equivariant Fourier Neural Operators for Partial Differential Equations](https://proceedings.mlr.press/v202/helwig23a.html), ICML 2023, builds transformations into Fourier layers.
- Xu et al., [PACE-FNO: Physics-Aligned Canonical Equivariance for Fourier Neural Operators](https://arxiv.org/abs/2605.18606v2), 2026 preprint, explicitly predicts in an aligned frame and evaluates translation/Galilean shifts including Burgers. It distinguishes frame shifts from other distribution shifts. Canonicalization is therefore established prior art, not a novelty opportunity in itself.

## 4. A precise reason why single-correction hindsight cannot be extrapolated to ten corrections

The existing single-correction results are a valuable causal comparison of two deterministic paths from a fixed initial condition. They do not identify a globally optimal schedule with multiple corrections.

First, distinguish two different error decompositions. Let S and F be deterministic maps on the same discrete space (constant viscosity; superscripts denote composition). For uncorrected states x_t=F^t(x0), define h_t=S^(T−t)(x_t). We have the exact telescoping identity

    F^T(x0)−S^T(x0) =
      Σ_(t=0)^(T−1) [S^(T−t−1)(F(x_t))−S^(T−t−1)(S(x_t))].

This attributes the final vector discrepancy to each learned step followed by the *solver's* future propagation. It is not the counterfactual single-correction result, which follows both branches with F. Nor are the norms of the terms additive. Indeed, the reference S^T on the coarse grid is not necessarily identical to the fine-grid trajectory projection used by the project. The identity is about maps, and its interpretation requires an identical state space and reference path. It does not require linearity, but evaluating it in a numerical experiment would require additional work that is currently out of scope.

There is an elementary combinatorial counterexample even in a linear model. Suppose terminal error is a sum of transported additive errors p_i, with each correction removing one p_i without changing any other p_j. This simplifying assumption is *stronger* than the actual nonlinear closed loop. Let A be a set of corrected indices and e_A=Σ_(i not in A) p_i. For terminal squared error, define benefit B(A)=||e_empty||²−||e_A||². The marginal value of removing j is

    B(A ∪ {j})−B(A) = 2<e_A,p_j>−||p_j||².

After also removing k, this marginal value changes by −2<p_j,p_k>. If the dot product is negative, the second intervention can become more valuable after the first. Diminishing returns (submodularity) cannot be assumed unless the pairwise contributions satisfy suitable alignment conditions. Under this particular additive model, nonnegative pairwise dot products give both diminishing returns and monotonicity. Mixed signs invalidate that general justification for greedy selection, even before nonlinear effects.

For example, p_1=+1, p_2=−1 are scalar contributions in a simple integrator. The baseline error is zero; correcting either one increases terminal squared error from zero to one. Correcting both returns error to zero. This is a constructive counterexample to "a correction always helps" and "individual benefits add." It is not an explanation fitted to our Burgers data. In the nonlinear case correction choices also change all future input states, so interaction terms are more complex than these pairwise dot products.

A finite horizon T=20 gives 184,756 schedules with exactly ten corrections (20 choose 10), before allowing continuous state-dependent decisions. The project tested useful exemplars, not this combinatorial set. The one-step hindsight ceiling cannot rule out substantial improvements at a ten-step budget. It does quantify the extra value of selecting one correction in the archived setting.

## 5. Economics of computation, and an uncomfortably strong alternative solver

### How expensive should a decision be?

In classical AI's rational metareasoning literature, spending time evaluating alternatives is worthwhile only insofar as it improves the chosen decision (net of computation cost). [Russell & Wefald, Principles of metareasoning (1991)](https://doi.org/10.1016/0004-3702(91)90015-C) and [Hay et al., Selecting Computations: Theory and Applications (UAI 2012)](https://proceedings.mlr.press/r10/hay12a.html) develop this perspective. A reliability score is itself a computation. It is valuable if it affects the action in the right cases, not merely if it correlates with one-step error.

That lens suggests separating three actions: advance cheaply, inspect to determine whether a more costly advance is worthwhile, or commit to the numerical solver before evaluating the cheap candidate. An information-gathering score may be pointless when the regime and budget make the action essentially predetermined. Conversely, a costly solver step can also provide a label for the current state, but that label cannot become a free future observation under the deployment cost metric.

An illustrative constrained decision problem would attach a future loss and remaining budget to the actual state, not just to a local reliability estimate. The exact Bellman recurrence for an offline full-state, deterministic example would compare the terminal-value functions under F(x) and S(x), decrementing the remaining number of solver actions for S. This conceptual framework is not a proposed controller, and the true trajectory loss cannot be observed online for free. Integrating reliability would require observable information or appropriate estimates, explicit accepted-count support, and coherent accounting of information costs. No training or computation is justified just by rewriting the task as a control or reinforcement learning problem.

A particularly relevant older numerical precedent is [Li, Garg and Willcox, Model Adaptivity for Goal-Oriented Inference using Adjoints](https://dspace.mit.edu/entities/publication/af315104-eec6-4542-a3f4-bc37b9a3a16d). It chooses model fidelity to manage error in a downstream quantity, but couples different models in regions of a spatial domain rather than our sequential solver replacement. Multi-fidelity decision-making and output-oriented cost/error management are not new ideas.

### Could the conventional baseline undermine the efficiency claim?

The repository uses [Kassam & Trefethen's ETDRK4](https://doi.org/10.1137/S1064827502410633) style of spectral time marching at a fine resolution and small internal step. A very accurate fine solver is an appropriate teacher and reference, but it is not necessarily the cheapest conventional way to satisfy a prescribed error tolerance. A speedup relative to this particular method and resolution does not establish the need for machine learning on 1-D Burgers.

There is a particularly sharp question because the PDE admits the Cole–Hopf transformation. With smooth periodic zero-mean u0, define a positive periodic function φ0(x)=exp(−(1/(2ν))∫_0^x u0(s)ds). The periodic primitive is possible because the mean vanishes. Evolve φ using the linear heat equation φ_t=νφ_xx; the Burgers solution is

    u = −2ν ∂_x(log φ).

In mathematics this decouples spatial Fourier modes of the transformed heat equation, which are multiplied by exp(−ν (2πk)² t) on the unit interval. At small viscosity the exponential, tiny values, cancellation, numerical derivatives and aliasing require care; an analytic transformation is not a numerical performance measurement. Elshazly et al. (2026), cited above, used stabilized positive quadrature and independently cross-checked their reference against a spectral solver. This establishes a relevant reference approach, not a speed estimate for our problem.

It opens two distinct concerns:

1. **Independent reference accuracy:** our reference and correction share the same numerical method, even though reference states stay on the 1024-point grid between snapshots and corrections project back to the observed grid. Small solver-only error relative to the recorded reference is an internal consistency measurement, not independent proof of PDE solution accuracy. An external analytic reference with independently controlled discretization accuracy is particularly valuable when tolerances are strict.
2. **Efficiency fairness:** if an accurately implemented Cole–Hopf method or a lower-cost conventional solver at comparable target accuracy outperforms the hybrid, that is a useful negative result rather than a threat to be hidden. The scientific study should compare efficiency against a strong nonlearning method, not equate the most expensive teacher with the most efficient deployable solver.

For another PDE where no such transformation exists, an accurate solver may genuinely be the expensive baseline, strengthening the practical relevance of what has been learned. This observation supports using Burgers as a controlled laboratory rather than claiming that it is the best real-world case for neural acceleration.

## 6. A few deliberately unconventional ideas, not decisions

| Thought experiment | Why it is interesting | Reason not to pursue on enthusiasm alone |
|---|---|---|
| Partially accept the numerical correction: x_next = F(x)+a(S(x)−F(x)), with 0≤a≤1 (or even a outside this interval as a thought experiment). | In the small-perturbation linearized picture, the terminal objective may prefer a partial rather than full correction. If δ is the endpoint perturbation due to full correction and aδ approximates the fractional response, the best unconstrained a for squared error is −<e,δ>/||δ||². | Online e and δ are not known, the linearization can fail, and S has already been paid for. A deliberately extrapolated state could violate physics. This is not a deployable rule or a recommendation to accept a riskier prediction. |
| Let several approximate rollouts vote after aligning their phase. | Some disagreement could be kinematic phase disagreement rather than amplitude error; physics-aware comparison can distinguish errors with different consequences. | Alignment can erase real position error and make a shift look harmless. Determine the physical quantity that matters before changing a metric. |
| Instead of "reject each bad step", allocate compute to a whole trajectory or a batch. | A per-trajectory equal 50% quota may waste work on easy cases and leave hard cases unaided. Batch shape and hardware throughput can change the economic answer. | Global allocation raises tail-risk and fairness questions. It is a different objective from the completed per-trajectory protocol. |
| Distinguish correction of a state, correction of its flow/flux, and correction of its past. | These have different effects on invariants, perturbation propagation and cost. [INC (2025)](https://arxiv.org/abs/2511.12764) already demonstrates a related distinction in another hybrid arrangement; the existing rollback pilot also cautions against assuming that more retrospective work improves accuracy. | New action spaces enlarge the problem; no evidence justifies expanding the approved scope now. |

## 7. What is worth retaining tomorrow

- A mass-conserving same-state fallback cannot correct pre-existing mean drift. The inspected code and project setup make this a concrete property worth distinguishing from measured error rates.
- Nonlearned physical constraint corrections and symmetry canonicalization are well-established and deserve to be considered as prior art and potentially cheap comparators, not "novel contributions."
- Single- and multi-intervention utility are mathematically distinct; a small scalar counterexample defeats generic greedy optimality. The telescoping identity distinguishes real accumulated error from the single-replacement counterfactual.
- The Cole–Hopf reference/alternative matters precisely because Burgers is simple enough to support an independent mathematical check. It cannot be assumed to be faster without measurement.
- The right research question remains whether a reliability-aware intervention buys genuine value for its actual cost in a defined operating setting, irrespective of whether the eventual best method turns out to be learned, numerical, projected, adaptive, or simply scheduled.

No new stage has been entered. Current project status remains the completed Stage 3B.3A closeout, with all existing experimental thresholds, models and results untouched.
