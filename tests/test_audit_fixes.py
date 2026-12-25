import numpy as np
import pytest
import baselines as B, controller as C, policies as P, solver

U = np.random.default_rng(0).random((3, 256))
NU = np.array([0.01, 0.02, 0.03])


def counting():
    n = dict(sur=0, sol=0)
    def sur(u, nu): n["sur"] += len(u); return u.copy()
    def sol(u, nu): n["sol"] += len(u); return u.copy()
    return n, sur, sol


@pytest.mark.parametrize("policy,sur_calls,sol_calls", [
    (P.SolverOnly(), 0, 12), (P.FixedInterval(2), 6, 6), (P.EarlySolver(3), 3, 9),
    (P.Schedule(np.eye(3, 4, dtype=bool)), 9, 3)])
def test_surrogate_is_skipped_on_scheduled_solver_steps(policy, sur_calls, sol_calls):
    n, sur, sol = counting()
    C.rollout(U, NU, policy, sur, solver=sol, steps=4)
    assert (n["sur"], n["sol"]) == (sur_calls, sol_calls)


def test_logging_a_signal_still_runs_the_surrogate():
    n, sur, sol = counting()
    C.rollout(U, NU, P.SolverOnly(), sur, solver=sol, steps=4, extra_signals=("steepness",))
    assert n["sur"] == 12


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("policy", [P.SurrogateOnly(), P.FixedInterval(2), P.Threshold("disagreement", 0.1),
                                    P.AnchorStyle(0.5, 2.0, block=2, reset=False)])
def test_non_finite_candidate_goes_to_the_solver(value, policy):
    n, _, sol = counting()
    bad = lambda u, nu: np.full_like(u, value)
    with np.errstate(invalid="ignore"):
        out = C.rollout(U, NU, policy, bad, solver=sol, ensemble=lambda u, nu: np.stack([u] * 5), steps=4)
    assert out["solver_used"].all() and np.isfinite(out["traj"]).all()
    assert out["fallback"].any()


def test_non_finite_signal_goes_to_the_solver():
    n, sur, sol = counting()
    out = C.rollout(U, NU, P.Threshold("disagreement", 0.1), sur, solver=sol,
                    ensemble=lambda u, nu: np.full((5,) + u.shape, np.nan), steps=4)
    assert out["solver_used"].all() and out["fallback"].all()


def test_cached_coefficients_match_uncached():
    for a, b in zip(solver._coefficients(NU, 1024, 5e-4), solver._coefficients_uncached(NU, 1024, 5e-4)):
        assert np.array_equal(a, b)


def test_budgets_are_exact():
    s = np.random.default_rng(1).random((10, 20))
    assert B.top_k(s, 0.2).sum() == 40
    assert (B.random_mask(10, 20, 4, 0).sum(1) == 4).all()
    v = B.top_k(B.scores("viscosity", np.linspace(0.01, 0.03, 10), 20), 0.2)
    assert v[:2].all() and not v[2:].any()
