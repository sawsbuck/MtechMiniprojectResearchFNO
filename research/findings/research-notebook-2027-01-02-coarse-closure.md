# Research notebook: the solver oracle is conditional on the state representation

2027-01-02 — mathematical interpretation, source inspection and reading previously verified summaries only. Stage 3B.3A stays closed. No experimental calculation, model execution, or new-stage protocol.

## 1. A distinction hidden by our very good numerical baseline

The implementation has two numerical paths:

- `solver.trajectory` keeps a 1024-point fine-grid state throughout the rollout and Fourier-truncates only the saved 256-point snapshots.
- `solver.advance`, when called on a 256-point current state (as in `stage3b2.py`), Fourier-interpolates it to 1024 points, advances internally by ETDRK4, and truncates back to 256. Thus the fine modes absent from the current coarse state are not recovered, even though the numerical integration operates on the fine grid. At the next correction it reconstructs them again from zero.
- `train_lib.py` uses consecutive saved snapshot pairs. Consequently the statistical target the FNO sees is the projected full-resolution dynamics, not literally the restart-on-coarse-state map. For accepted-step labels, the numerical target is the latter.

Let P denote the orthogonal Fourier projection retaining modes |k|<128, and J its embedding of a coarse state as the corresponding band-limited function. Write the fine evolution over h=0.05 as F_h, abstracting away quantization and numerical error for the moment.

The reference trajectory is y_j=P F_h^j(u_0). The correction map is S_h=P F_h J. Therefore the difference at a reference state is

    y_(j+1) - S_h(y_j) = P[F_h(u_j) - F_h(JP u_j)].

This is a difference due to representation, not simply the error of the numerical time integrator. A more accurate time integration starting from JP u_j cannot by itself replace missing fine-scale state. If one measures a candidate against S_h(y_j), and its distance from S_h is small, its distance from the projected full-state successor is within that distance plus the closure discrepancy above, by the triangle inequality. The relative-error version needs consistent denominators; the two targets may have slightly different norms.

**Crucial reassurance specific to our completed experiments:** the archived `stage3b2-verified.json` gives the following already measured all-solver trajectory errors against the saved fine-grid references. These are transcribed values, not a new analysis or rerun.

| Regime | Mean final relative L2 | Mean per-trajectory maximum time error |
| --- | ---: | ---: |
| ID | 3.0774e-8 | 3.2962e-8 |
| Mild | 2.9120e-8 | 3.1569e-8 |
| Strong | 2.9117e-8 | 3.0721e-8 |

Compared with the frozen local tolerance 0.0011859748975344873, these aggregate discrepancies are tiny. They are consistent with a practically well-resolved benchmark and numerical representation/rounding differences. They are **not** a measurement of spectral tails, a bound on all individual one-step closure errors, or an independent proof of continuum accuracy. The comparison uses the same underlying numerical method. Nonetheless it is affirmative evidence against claiming that missing fine modes caused the large observed FNO errors or risk failures here.

The lesson matters primarily when transferring the approach to more strongly underresolved PDEs. In that setting an apparently authoritative solver fallback may be missing information shared by every model, and a better integrator alone does not solve that problem.

## 2. A nonlinear counterexample on the exact periodic Burgers equation

Consider the zero-mean smooth initial conditions

    u_A(x,0) = 0
    u_B(x,0) = a cos(2π K x) + b cos(2π (K+1) x),

with K=140 and a,b nonzero. P u_A=P u_B=0, since both modes exceed the 256-point cutoff. They are within the retained nonlinear bandwidth of our 1024-point solver, whose 2/3 mask keeps indices below 341; their second harmonics and sum also fit that bandwidth.

Burgers is u_t = -∂_x(u²/2)+ν u_xx. The cross product in u_B²/2 is

    (ab/2)[cos(2πx) + cos(2π(2K+1)x)].

The self-products are a constant and high modes. After projection, the diffusion term and the high-mode derivatives vanish, leaving

    P (∂_t u_B)(x,0) = π ab sin(2πx),
    P (∂_t u_A)(x,0) = 0.

Thus two identical observed initial conditions have different observed derivatives. This isn't a sampling alias or an FFT accuracy issue: it is genuine nonlinear mode interaction. It survives ideal Fourier projection. The selected modes are illustrative and are not drawn from the project's initial-condition distribution (which starts with modes 1–8).

The discrepancy also exists for any prescribed positive step h, at sufficiently small nonzero amplitudes. To see it, set a=ε A and b=ε B and expand the smooth viscous solution about zero. At first order the high modes decay according to the linear heat equation. The second-order sin(2πx) coefficient at h is

    π AB ∫_0^h exp[-ν(2π)²(h-s)]
                  exp[-ν(2π)²(K²+(K+1)²)s] ds.

For positive A,B this integral is positive. Therefore the projected solution has a nonzero low mode of order ε² for sufficiently small ε, whereas zero stays zero. This is an analytic perturbation argument for the continuum map, not a claim about an observed neural prediction or an exact finite-precision ETDRK4 calculation. A shared nonzero constant background can also be included by a Galilean transformation, if a nonzero coarse-state norm is desired; the impossibility is not dependent on the relative-error denominator at zero.

It follows that no deterministic one-step coarse-state function g(Pu,ν) can match both fine-state futures exactly. If their projected targets are y_A and y_B, the larger of its two absolute errors is at least ||y_A-y_B||/2 (triangle inequality). Under an illustrative equally likely two-target distribution, the minimum expected squared error of a deterministic prediction is ||y_A-y_B||²/4, attained by their midpoint. An ensemble with identical observed inputs may have zero disagreement about this midpoint and still miss both states. This is a structural source of uncertainty distinct from parameter uncertainty and the disagreement of trained models.

## 3. The closure term and what a residual actually diagnoses

Let p=P u, q=(1-P)u. Because differentiation commutes with Fourier projection, the resolved equation is

    p_t = ν p_xx - (1/2) ∂_x P(p²)
          - ∂_x P(p q + q²/2).

The last term is the unresolved-scale stress. It can be nonzero even if q contains no low modes. An equation for p alone that omits this term is generally not the exact projected equation, and an arbitrary p does not determine it. A statistically appropriate prediction may implicitly model the expected unresolved contribution. A coarse physics residual may measure that physically necessary contribution as a defect if the assumed coarse equation neglects it. This is separate from the trapezoidal time-discretization counterexample in the [residual notebook](research-notebook-2027-01-02-residual.md).

Viscosity provides a useful reason our current benchmark may be different. For exact unforced periodic Burgers, the energy identity is d||u||²/2dt = -ν||u_x||². With cutoff wavenumber κ_c, Parseval gives ||q||² <= ||u_x||²/κ_c². As a consequence,

    ∫_0^H ||q(t)||² dt <= ||u(0)||²/(2ν κ_c²).

This is a crude integrated upper bound on omitted energy, not a bound on the closure term or on an individual snapshot. It explains the beneficial role of viscosity and resolution without claiming that small tail energy alone certifies accuracy: the differentiated quadratic product and the propagation of its error need their own estimates.

A state history, a retained subset of finer modes, an auxiliary closure variable, or a conditional distribution over missing states can change an underresolved problem's information content. Those are different problem formulations, not techniques that can be assumed to improve the present FNO or justify changing its current architecture. In problems with unresolved modes, the choice between same-state numerical agreement, full-resolution accuracy and conditional predictive uncertainty must be explicit.

## 4. A representation invariant much simpler than the closure problem

One concrete detail in this repository: `solver.resample` drops the Nyquist mode of the smaller grid. Hence every saved 256-point numerical reference and every coarse numerical successor belongs, up to arithmetic/quantization error, to the subspace with zero coefficient along the alternating vector z_j=(-1)^j. The FNO has no explicit final projection onto that subspace.

For any candidate y, define c=(1/N) sum_j y_j (-1)^j. For an exact target v in this subspace,

    ||y-v||² = ||y-c z-v||² + N c².

Projection y -> y-c z cannot increase instantaneous absolute L2 error against such a target. The Nyquist component itself gives a deterministic lower bound sqrt(N)|c| on absolute error, or sqrt(N)|c|/||v|| on relative error when the denominator is known and nonzero. Quantized references may have a tiny nonzero coefficient, so the exact statement is for ideal target representation; no observed magnitude or benefit is asserted. This is a representation-consistency witness, not a PDE conservation law or a solution to closure. The broader invariant-projection argument is already in the [earlier notebook](research-notebook-2027-01-02.md).

A candidate may violate both the representation invariant and a physical invariant such as mean conservation. On an even uniform grid their directions (alternating versus constant) are orthogonal, so the two squared distances add for the ideal target. Neither check sees wrong phase or magnitude in the remaining resolved modes. A physical residual evaluated with a nonlinear coarse-grid product can also have aliasing issues distinct from genuine omitted-scale stress.

## 5. Prior art and relevance

- Parish and Duraisamy, [Non-Markovian Closure Models for Large Eddy Simulations using the Mori-Zwanzig Formalism](https://arxiv.org/abs/1611.03311) (2016 preprint): derives memory-based coarse-grained closure and studies Burgers at multiple resolutions. Direct prior art for memory effects in coarse projected evolution; the present argument is an elementary illustration, not a new closure method.
- Bartolucci et al., [Representation Equivalent Neural Operators: a Framework for Alias-free Operator Learning](https://arxiv.org/abs/2305.19913) (2023): formalizes operator aliasing and inconsistency across discrete representations. Distinguish using consistent numerical representations from recovering physically missing states. A representation-equivalent operator cannot recover arbitrary unresolved information that its input does not contain.

## 6. Claim boundary

The completed study is an empirical result about adaptive replacement using a specific, well-resolved observation grid and numerical oracle. Its own all-solver comparison supports that interpretation. A generalization to underresolved turbulence or other multiscale PDEs would face an additional identifiability problem, even with perfect risk ranking and an extremely accurate integrator acting on the observed state. This is a significant boundary on the scope of the contribution, not a discovered flaw in the existing experiments or a new stage decision.
