# Research notebook: ensemble averaging changes the physics seen by the reliability monitor

2027-01-02 — source inspection, analytic identities and literature only. Stage 3B.3A remains closed. No new run, model execution, code change or decision on the next stage.

## 1. The disagreement and residual scores are coupled through the ensemble mean

In the Stage 3B.2 policy implementation the candidate is the mean of the five FNO predictions. The disagreement score uses the spread of precisely those predictions around that mean. The normalized physics residual is evaluated on that mean, not on each member independently. This motivates an exact identity, rather than an assumption that the signals are independent pieces of evidence.

Write y_i for M member outputs from the same input x, at the same viscosity. Define m = (1/M) sum_i y_i, the pointwise population variance v = (1/M) sum_i (y_i-m)^2, and the discrete nonlinear right-hand side F(z) = -D(z²)/2 + ν D² z, where D is the spectral first derivative. This is the algebraic form of `signals.rhs` (the implementation computes the spectral second-derivative multiplier directly, which is linear). On the sampled grid,

    mean_i F(y_i) = F(m) - D(v)/2.

That identity is exact in real arithmetic, including when the spectral differentiation of sampled products has aliasing: it uses linearity and the elementary pointwise identity mean(y_i²)=m²+v, not an assumption of alias-free multiplication.

The unnormalized endpoint trapezoidal residual vector used in `signals.residual_parts` is

    r(x,z) = (z-x)/h - [F(x)+F(z)]/2.

Consequently,

    r(x,m) = mean_i r(x,y_i) - D(v)/4.

The mean prediction's residual includes an extra spatial derivative of ensemble variance relative to the averaged member residuals. This is not a correction algorithm; it follows solely from the quadratic nonlinearity and the already implemented score.

Some consequences:

- The mean of small residual vectors is small in norm, but it need not be the residual vector of the mean prediction. For spatially varying v the additional term can dominate or cancel the mean member defect. If v is spatially constant, the additional term vanishes even if its amplitude is large.
- The scalar disagreement is determined by sum(v) and the mean norm. The residual difference is determined by D(v), which depends on how variance is arranged spatially. Knowing the first scalar cannot generally recover the second. Thus the two scores can contain complementary information and can also be statistically dependent, even before considering their shared model errors.
- This identity is for the *unnormalized vector*. Dividing by ||m|| or the time-derivative norm, as different scores do, and comparing norms of vectors are nonlinear operations. There is no corresponding additive formula for the recorded scalar scores.
- A counterexample with no numerical evaluation: for five candidate outputs, choose m+f, m-f, m, m, m, with f=A cos(2π kx); the mean is m, and v=(2/5) f². At different nonzero k below the grid's product-resolution limit, sum(v) is identical for fixed A. But D(v) is proportional to k sin(4π kx). This illustrates why identical mean and identical aggregate spread do not imply identical discrepancy between the residual of the mean and the mean of the residuals. It does not assert such perturbations actually occur in our FNO predictions.

The same mathematical phenomenon appears in averaged nonlinear continuum solutions. If u_i are genuine smooth solutions at the same viscosity but different initial conditions, their mean satisfies

    m_t + (m²/2)_x = ν m_xx - (v/2)_x.

Averaging nonlinear trajectories creates a variance-stress term. Our five FNO candidates are not independent physical realizations or proven exact PDE trajectories, so this continuum analogy does not make their empirical variance a calibrated physical stress. It explains why nonlinear evolution and averaging need to be distinguished. This is also different from unresolved-grid closure in the [previous notebook](research-notebook-2027-01-02-coarse-closure.md): there the omitted scales are part of one physical state; here the variance is across alternative model predictions.

## 2. Disagreement has an exact energetic interpretation, but not an error guarantee

For equal-weight real-valued member vectors, let E(y)=||y||²/2, with an optional common spatial quadrature factor. Then

    mean_i E(y_i) - E(m) = (1/2) mean_i ||y_i-m||².

This is the Hilbert-space variance decomposition. Ignoring only the tiny denominator guard in `signals.disagreement`, write d²=mean_i ||y_i-m||² / ||m||². For m nonzero,

    mean member energy = E(m)(1+d²).

Thus the ensemble mean has less energy than the average member by the fraction d²/(1+d²). This holds for *any* candidate ensemble, not just Burgers. It makes no statement about the correct energy. If all members have too much energy, taking the mean could beneficially reduce it; if all members have correct energy and disagree, the mean has too little. If they all share a common bias and agree exactly, d=0 gives no protection against that bias.

For smooth periodic Burgers the instantaneous viscous dissipation functional is Q(y)=ν||D y||². Because differentiation is linear, the analogous identity is

    mean_i Q(y_i) - Q(m) = ν mean_i ||D(y_i-m)||².

In particular, the same L2 spread may lead to very different dissipation deficits if ensemble differences live in low versus high Fourier modes. This does not show that actual member energies or dissipation are too high or low. It shows that a method comparing a single FNO against an ensemble mean changes the predictor itself and may alter physically meaningful quantities, quite apart from gaining access to a reliability score. The existing controlled mean-predictor comparisons should retain that distinction.

For a true next state z, mean_i ||y_i-z||² = ||m-z||² + mean_i ||y_i-m||². The ensemble mean is no worse in squared L2 than the average member, not necessarily better than the best member, and not necessarily better in a different nonlinear functional. The fact that a predictor minimizes squared error does not make it the best physical representative of an uncertain state.

## 3. An accepted L2 error can hide a disproportionately large derivative error

The recorded local label in `signals.local_error` is ||candidate - solver_next||/(||solver_next||+1e-12). Stage 3B.2 uses the frozen tolerance 0.0011859748975344873. Its accepted-step risk is therefore about exceeding a particular **relative field error**, not about violating a universal physical tolerance.

Consider ideal real orthonormal sine modes on the unit periodic interval, φ_j(x)=sqrt(2) sin(2π j x). They have unit L2 norm and spatial derivative norm 2π j. Let the target be z=φ_1 and the candidate be

    y = (1-e²/2) φ_1 + e sqrt(1-e²/4) φ_k,

for 0<e<1, k>1. Both have zero mean and equal L2 norm; hence they have exactly equal kinetic energy. Yet ||y-z||=e, and

    Q(y)/Q(z) = 1 + (k²-1)e²(1-e²/4).

Their relative derivative error is

    ||D(y-z)||/||Dz|| = sqrt(e⁴/4+k² e²(1-e²/4)).

On the same 256-point representation as our project, k=127 is a retained non-Nyquist Fourier mode. Setting e equal to the frozen threshold (or arbitrarily slightly below) gives approximately 0.119% relative field error, 15.1% relative derivative error, and 2.27% excess instantaneous dissipation. These are hand-derived values for an illustrative pair of states, not empirical errors or actual FNO outputs. They can satisfy the local field-error criterion and both the mean and energy conditions while substantially missing a gradient-sensitive quantity. At finer spatial resolution the possible amplification grows.

Conversely, smaller field error does not universally imply smaller dissipation error. Let z=φ_k and y=φ_k+aφ_1, a>0. Projection of y into the L2 energy ball of radius ||z||=1 gives y'=y/sqrt(1+a²). Projection improves L2 distance to z (as established by convex projection geometry in the earlier notebook). But

    Q(y)/Q(z) = 1+a²/k²,
    Q(y')/Q(z) = (1+a²/k²)/(1+a²).

For k>=2 and moderate a, relative dissipation error can be much larger after the projection: for a=1, k=4 the dissipation error is 6.25% before and 46.875% after, though field error decreases. The energy projection is doing exactly what it promises, not what it never promised. This is a useful caveat to the cheap energy/mean projection idea: better performance for one norm is not a universal physical improvement.

More generally for band-limited error w=y-z with maximum retained angular frequency κ, Parseval gives ||D w||<=κ||w||. If z has nonzero derivative and γ=||D w||/||D z||, then

    |Q(y)-Q(z)|/Q(z) <= 2γ+γ².

For a zero-mean target on the unit interval, Poincaré gives ||Dz||>=2π||z||, hence γ<=κ||w||/(2π||z||). This inequality provides a conservative conversion from a field error to a dissipation error at a specified resolution, not a resolution-independent certificate. It also illustrates why identical relative L2 thresholds across PDEs or grid sizes need not represent the same application risk.

## 4. Endpoint energy and the integrated dissipation of a hybrid trajectory

For an exact smooth unforced Burgers trajectory, E(u(0))-E(u(H)) = ∫_0^H Q(u(t)) dt. Accurate endpoint energies then constrain the cumulative dissipation of that *exact* trajectory. The hybrid is not an exact continuous PDE solution; its surrogate snapshots do not define intermediate derivatives. If one conceptually connects each step by a chosen smooth reconstruction, and defines its PDE defect r=u_t+(u²/2)_x-νu_xx, integration by parts gives

    E(u(0))-E(u(H)) = ∫ Q(u(t)) dt - ∫ <u(t),r(t)> dt.

If the reconstruction instead permits instantaneous state jumps, energy-jump contributions must be included. Neither the endpoint energy decline nor the trapezoidal residual alone establishes the actual integrated dissipation of the surrogate. This is another reason to keep numerical fidelity, admissibility and downstream observable fidelity separate. No reconstruction or new diagnostic has been implemented.

## 5. Literature context and research takeaway

- Takamoto et al., [PDEBench](https://arxiv.org/html/2210.07182), NeurIPS 2022, explicitly evaluates low-, medium- and high-frequency Fourier error, maximum error, conservation and normalized field error. Its paper documents deterioration of high-frequency FNO error for low diffusion. This is direct prior art for evaluating spatially resolved failure modes; it does not verify any spectral explanation for our current results.
- Chandra Mouli et al., [Using Uncertainty Quantification to Characterize and Improve Out-of-Domain Learning for PDEs](https://arxiv.org/abs/2403.10642), 2024, studies uncertainty estimation using neural-operator ensembles, efficient multi-head alternatives and probabilistic physical constraints. Ensemble UQ, cheaper ensembles and conservation correction are not novel as ingredients.
- Jiang et al., [Training neural operators to preserve invariant measures of chaotic attractors](https://arxiv.org/abs/2306.01187), 2023, considers long-horizon statistical properties when pointwise trajectories have diverged. It offers a different meaning of fidelity for applications such as chaotic PDE statistics, not an alternative target that should retroactively replace our Burgers trajectory error.

The completed project's frozen L2 risk and terminal-error metrics remain appropriate for the specific questions they answer. The new contribution of this note is a direct interpretation of the existing scores: ensemble averaging interacts algebraically with the nonlinear residual, and its effect on dissipation depends on the spectral distribution of disagreement. The field-error tolerance does not guarantee an engineering observable. In applications involving gradient-sensitive or statistical outputs, a fidelity objective must be stated before making any reliability or efficiency claim. None of these derivations imply that the measured Stage 3B.2/3B.3A rankings arose from ensemble smoothing, nor justify changing the registered tolerance or starting a new stage.
