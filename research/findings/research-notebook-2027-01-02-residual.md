# Research notebook: a perfect residual can still be a bad numerical prediction

2027-01-02, second conceptual entry. This is an on-paper investigation of the **already completed** Stage 3B.2/3B.3A evidence, not a new experiment or approved future implementation. Repository observations refer to [de210b2](https://github.com/sawsbuck/MtechMiniprojectResearchFNO/commit/de210b2ae26a174418375f339ab199e5d0fe72b9). See [the earlier conceptual notebook](research-notebook-2027-01-02.md) and [the interpretation note](stage3b3a-interpretation.md).

## 1. The precise mismatch

The local reliability score used in the project has a subtle mathematical limitation. In [signals.py](../../signals.py), the numerator of both the derivative-normalized and solution-normalized residuals is the norm of

    R(x,y) = (y−x)/h − [f(x)+f(y)]/2.

Here x is the candidate input, y its FNO prediction, h=0.05 and f the spatially discretized Burgers RHS. This is the time-step defect of the **implicit trapezoidal method** at the endpoint pair. It is not the error of the numerical reference map S, which is implemented in [solver.py](../../solver.py) using an exponential time integrator on a finer spatial grid and many smaller steps.

The two maps need not coincide. This is not unexpected in classical numerical analysis, but it is worth making explicit for the interpretation of the project's observed residual rankings and the proposal of "physics-informed reliability."

## 2. A counterexample inside the parameter range

Linearize viscous Burgers about u=0. The quadratic convective term has zero derivative there, leaving the heat equation u_t=νu_xx. Consider a single Fourier mode on the periodic unit interval, with coefficient a. Write

    z = ν(2πk)² h.

Its exact linear time evolution over one step multiplies its coefficient by exp(−z). The reference ETDRK4 solver also has this linear amplification for a retained mode, as the linear dynamics are treated exponentially. The zero-residual endpoint instead satisfies

    (b−a)/h = −ν(2πk)² (a+b)/2,

so the trapezoidal amplification is

    b/a = (1−z/2)/(1+z/2).

Take z=3, h=0.05, k=8, ν=3/[0.05(2π·8)²] ≈ 0.02375. This viscosity lies within the project's in-distribution interval [0.010, 0.030]. The selected Fourier mode is well within both the observed and internal solver grid's retained frequencies.

| Endpoint | Amplification of starting mode | Trapezoidal defect multiplied by h, per starting amplitude |
|---|---:|---:|
| Exponential linear reference | +0.049787 | +0.624468 |
| Exact zero-defect trapezoidal endpoint | −0.200000 | 0 |

The zero-defect candidate has a sign reversal and differs from the exponential endpoint by about 0.249787 times the initial amplitude. In the unstabilized linear, one-mode relative-error calculation it is approximately 502% of the reference amplitude. This last figure is for the mathematical linear example, not a reported project metric; the implementation's denominator includes an additive 1e−12, and a sufficiently vanishing amplitude can make a stabilized relative error small. The absolute discrepancy and zero numerator do not rely on normalization.

The table also shows the converse: the correct linear endpoint has nonzero trapezoid residual. At z>2 the trapezoidal amplification is negative, and as z becomes large it approaches −1 rather than zero. The exponential endpoint decays to zero. This is the classical distinction between A-stability and strong damping (L-stability); stability does not mean the correct attenuation at a fixed large step. See Carter & Giles, [Sharp error estimates for discretizations of the 1D convection–diffusion equation with Dirac initial data](https://doi.org/10.1093/imanum/drl043) (2007), for related Crank–Nicolson stiff-mode analysis.

The high-z mechanism depends on both viscosity and mode number; lower viscosity at the same mode does *not* increase z. Sharper features may make higher spatial frequencies relevant, but whether that happens in a way that explains our mild/strong residual rankings is unmeasured. The example is a small-amplitude pure Fourier perturbation, not a documented draw from the original initial-state population, whose generator rescales peak amplitude. It is therefore a structural counterexample to a universal certificate, not evidence of failure frequency on the existing data.

### The nonlinear Burgers problem itself admits the local counterexample

This is more than an analogy to a different PDE. On the finite real observed grid define the smooth nonlinear Burgers RHS f and

    G(y,x) = y−x−(h/2)[f(x)+f(y)].

At x=y=0, G=0 and the derivative in y is I−hνDxx/2, invertible since the spectral second derivative Dxx is real symmetric negative semidefinite. The implicit function theorem gives a differentiable local branch y=C(x) that satisfies G(C(x),x)=0. Its derivative at zero is

    C′(0) = (I−hνDxx/2)^−1 (I+hνDxx/2).

For the actual same-state reference map S (fine-grid interpolation, ETDRK4, projection back to the observed grid), the nonlinearity's derivative vanishes at zero and the selected mode is retained by resampling. Its derivative on that mode is exponential amplification. Hence (C′(0)−S′(0))a is nonzero for this mode, even in ID viscosity.

It follows that sufficiently small nonzero inputs in this direction lie on a genuine zero-defect nonlinear discrete branch yet give a distinct reference endpoint, in exact arithmetic. No claim is made that the FNO produces C(x), that this branch is typical, that floating-point output displays exactly zero, or that the discrepancy at the finite amplitudes in the dataset is this large.

The linear counterexample also preserves zero mean and decreases the spatial L2 norm and maximum magnitude relative to the input. Basic physical admissibility constraints would not reject it. Combining certificates of a few invariants with this residual is still not a certificate of closeness to the intended reference.

**Research implication:** the recorded score measures consistency with a coarse numerical quadrature. It may be an excellent empirical ranking signal, but neither zero score nor physical admissibility alone establishes accuracy. This caveat concerns our specific endpoint trapezoidal score, not a reproduction or critique of the complete ANCHOR algorithm. It does not retroactively invalidate any recorded experimental results.

## 3. What a bound from the endpoint residual would actually require

Let w=S(x) be the intended numerical endpoint. Holding x fixed and setting e=y−w,

    G(y,x)−G(w,x) = e − (h/2)[f(y)−f(w)].

If, on a suitable set containing y and w, a one-sided Lipschitz inequality can be bounded as

    <f(y)−f(w),e> ≤ L_+ ||e||²,

then for 1−h L_+/2>0, the Cauchy–Schwarz inequality gives

    ||e|| ≤ ||G(y,x)−G(w,x)|| / (1−h L_+/2)
           ≤ [||G(y,x)||+||G(w,x)||] / (1−h L_+/2).

This proposition clarifies the missing ingredients:

- The *same* defect at the intended numerical endpoint, G(w,x), need not be zero. It is a method mismatch term; the counterexample demonstrates why ignoring it fails.
- A suitable state region and verified stability factor are needed. In nonlinear Burgers the derivative depends on the state and gradients. A continuous energy argument is not automatically a certified discrete estimate for the project's FFT collocation implementation, where spectral truncation/aliasing matter.
- The bound is absolute in the chosen discrete norm. A relative error upper bound also needs a lower bound on the reference norm plus its numerical stabilization.

For linear diffusion L_+ can be zero, and the inequality holds with no amplification factor. Even then, the mismatch term is essential. Subtracting a typical numerical-solver residual floor or dividing by it can help empirical ranking, as earlier R2 experiments attempt; it is not a worst-case bound on the mismatch vector. Subtracting one *norm* from another cannot in general reproduce subtraction of vectors.

## 4. The difference between an average defect and the size of a defect

One possible interpretation of checking only endpoint residuals is to approximate the integral of the PDE defect of an interpolated trajectory. But the two notions can differ even in simple equations.

Let v(s)=x+(s/h)(y−x), for 0≤s≤h. Its finite-dimensional continuous-time residual is

    r_v(s) = v′(s)−f(v(s)).

In the scalar diffusion counterexample above, write θ=s/h and b=−0.2a. Then v(s)=(1−1.2θ)a times the mode. The scalar coefficient of r_v is

    (a/h) (1.8−3.6θ).

Thus the signed integral of the residual is exactly zero, yet its endpoint values have opposite signs, and the integral of its magnitude is 0.9|a| (times the norm of the spatial mode). The squared-residual integral is 1.08|a|²/h times squared mode norm. Neither is zero. Cancellation in the time integral of a signed vector is a different phenomenon from having a small defect throughout the step.

For a finite-dimensional semilinear quadratic Burgers RHS f=Lx+N(x), with N homogeneous quadratic, the same linear reconstruction provides a useful algebraic observation. Put d=y−x. Then

    f(x+θd) = (1−θ)f(x) + θ f(y) − θ(1−θ)N(d).

Consequently the time-averaged reconstruction defect equals

    (1/h)∫₀ʰ r_v(s) ds = R(x,y) + N(d)/6.

The integrand r_v is a quadratic polynomial in θ. In this ideal finite-dimensional setting, its squared norm is a polynomial of degree at most four, which a three-node Gauss–Legendre rule on [0,1] integrates exactly. This is an on-paper quadrature fact, not computed on any project data. It explains why checking a norm over a reconstruction can carry information not captured by a single endpoint equation. A straight-line reconstruction, however, produces artificial defect even between exact exponential endpoints; this would be a valid conservative indicator of that *chosen path*, not necessarily a sharp endpoint estimate. A corresponding method would need to account for spatial discretization and numerical quadrature when attempting a PDE-level certificate.

## 5. A physically justified alternative perspective: exponential consistency

Since the reference uses ETD methods, one can ask whether the residual should respect the exactly known stiff linear part. This is a conceptual comparison of existing numerical methods, not a new score selected for the project.

For u′=Lu+N(u), the Duhamel formula (variation of constants) is

    u(h) = exp(hL)x + ∫₀ʰ exp((h−s)L) N(u(s)) ds.

Approximate only the nonlinear forcing by linear interpolation between its endpoints. Writing the standard exponential integrator functions φ₁(z)=(exp(z)−1)/z and φ₂(z)=(exp(z)−1−z)/z², with their continuous limits at zero, produces the candidate defect

    G_ETD(y,x) =
      y − exp(hL)x − h [(φ₁(hL)−φ₂(hL))N(x)+φ₂(hL)N(y)].

For pure linear diffusion N=0, it is exactly zero for the exponential endpoint and nonzero for the sign-flipped trapezoidal endpoint. For nonlinear Burgers, interpolation of N(u(s)) is only an approximation; this does not reproduce the fine-grid ETDRK4 scheme and cannot guarantee correctness. The endpoint dependence and temporal forcing interpolation still require a stability/mismatch analysis.

Alternatively a reconstruction incorporating exp(sL)x could naturally follow stiff linear evolution; the residual for its nonlinear remainder could be studied relative to an appropriate norm. This is an example of matching the physics integrated over the surrogate's step rather than forcing a large-step diffusion problem to satisfy a trapezoidal rule. Such a method may cost additional FFTs or nonlinear evaluations; the cost relative to a classical step or a cheap invariant test is not known. There is no reason to introduce it until its potential usefulness and scope are approved.

Exponential time differencing and the φ-functions are established methods: Cox & Matthews, [Exponential Time Differencing for Stiff Systems](https://doi.org/10.1006/jcph.2002.6995) (2002); Hochbruck & Ostermann, [Exponential Integrators](https://www.cambridge.org/core/journals/acta-numerica/article/abs/exponential-integrators/8ED12FD70C2491C4F3FB7A0ACF922FCD) (2010); and Kassam & Trefethen (2005), cited in the current solver. Alignment with an ETD map and any use of φ-functions are not novel in themselves.

## 6. Two genuine residual-to-error inequalities at the PDE level

For smooth periodic viscous Burgers with fixed positive ν, suppose a smooth reconstructed function v(t,x) has continuous defect

    ρ = v_t + (v²/2)_x − νv_xx.

Let u be the exact smooth solution and e=v−u. The error equation is

    e_t + [(v²−u²)/2]_x − νe_xx = ρ.

### Absolute L1: integrate the defect rather than its signed average

For smooth periodic solutions, use convex regularization of |e| and the associated sign function. The convective term reduces in the limit to a periodic flux; its integral vanishes, and diffusion is dissipative in this argument. The forcing contributes at most ||ρ||₁. Therefore

    ||e(T)||₁ ≤ ||e(0)||₁ + ∫₀ᵀ ||ρ(t)||₁ dt.

If the reconstructed function is piecewise smooth in time with jumps, the triangle inequality adds the jump norms. This is an absolute continuum L1 statement against the exact PDE under the given smoothness and boundary assumptions. It is not the project's normalized trapezoid score or its discrete relative L2 error metric. Related established work includes Gosse & Makridakis, [Two A Posteriori Error Estimates for One-Dimensional Scalar Conservation Laws](https://doi.org/10.1137/S0036142999350383).

### Absolute L2: the reconstruction's slope enters the stability factor

There is a different useful energy calculation. Express the flux difference as v e−e²/2, and multiply the error equation by e. On the unit periodic interval, integration by parts gives

    (1/2) d||e||₂²/dt =
       −ν||e_x||₂² − (1/2)∫ v_x e² dx + <ρ,e>.

The term involving the cubic power of e integrates to zero. Notably the coefficient is the derivative of the *reconstructed* v, rather than an inaccessible true solution gradient, because of the chosen flux decomposition. Dropping the dissipative term and taking γ(t)=max(0,−(1/2)min_x v_x(t,x)) gives, by the norm form of the energy inequality,

    ||e(T)||₂ ≤ exp(∫₀ᵀ γ) ||e(0)||₂
           + ∫₀ᵀ exp(∫ₛᵀ γ) ||ρ(s)||₂ ds.

For smooth fields the bound can be sharpened by retaining diffusion; for an exactly mean-zero error the unit-period Poincaré estimate gives ||e_x||₂² ≥ (2π)²||e||₂², though one must check the mean condition persists. The simple estimate above may be extremely loose at large negative gradients and requires a reliable integral and derivative bound for v.

If an absolute bound E on ||v−u||₂ is known, the reverse triangle inequality gives ||u||₂≥||v||₂−E. When the latter is positive this yields the relative upper bound E/(||v||₂−E) before any denominator regularization. When the denominator cannot be lower-bounded, do not claim a meaningful relative certificate. A further bound on the independent numerical-reference error and a link between continuum and discrete norms would be needed to certify the project's chosen label.

This is a proof sketch in the smooth periodic PDE, not a discretized certificate implementation or a claim of a sufficiently tight bound. The established reduced-basis literature combines residual dual norms with stability factors, e.g. Nguyen, Rozza and Patera, [Reduced basis approximation and a posteriori error estimation for the time-dependent viscous Burgers' equation](https://dspace.mit.edu/entities/publication/f0ea43c6-12a3-4484-b6bd-9e0b6903bb65). It confirms that rigorous residual-based error bounds for this PDE are not a new research claim.

## 7. Larger lesson: use the right class of claim

It helps to distinguish four capabilities:

| Claim | What supports it | What it does not establish |
|---|---|---|
| Physical admissibility | Exact conservation or constraint projection | Accurate trajectory: many physically admissible states are wrong. |
| One-sided infeasibility witness | Distance to a known admissible set, or a verified invariant lower bound on error | That a small witness proves accuracy. |
| Empirical risk ranking | Measured correlation, risk-cost frontiers, calibrated policies under appropriate assumptions | A universal upper error bound, especially under shift. |
| Certified error bound | Valid residual-to-error stability estimate, controlled defect and reconstruction/reference errors, defined norms and support | Efficiency or usefulness if the bound is loose or costly. |

All four are relevant to reliability research, but they are not interchangeable. The completed project already supplied empirical evidence on one class of risk ranking. The new mathematical observation is that the observed score lacks the fourth property in general, even if it perfectly satisfies the time quadrature it was designed to check. It suggests why a cheap guaranteed screen for some errors and an empirical detector for others are complementary, rather than why one universal score should exist.

No new experiment, code execution, policy selection, stage progression, or changes to recorded research findings were undertaken. This notebook entry is theoretical and interpretive only.
