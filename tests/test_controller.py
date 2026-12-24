import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import signals as S, policies as P, controller as C, solver

DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
_d = np.load(f"{DATA}/val.npz")
REF, NU = _d["u"][:4].astype(float), _d["nu"][:4].astype(float)


def exact_step(u, nu): return solver.advance(u, nu, 0.05)


def noisy(eps, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(256) / 256
    def f(u, nu):
        return exact_step(u, nu) + eps * np.sin(2 * np.pi * (3 * x + rng.uniform(size=(len(u), 1))))
    return f


def test_residual_of_exact_solutions_matches_earlier_check():          # FR-09
    u0 = solver.initial_conditions(np.random.default_rng(0), 20)
    for nu, expected in ((0.02, 2.83e-3), (0.01, 5.46e-3)):
        tr = solver.trajectory(u0, nu)
        got = np.median(S.residual(tr[:, :-1], tr[:, 1:], nu, 0.05))
        assert abs(got / expected - 1) < 0.05, (nu, got)


def test_residual_flags_a_perturbed_step():
    # late step: the exact-solution floor is ~1e-3 there (it is ~0.2 at step 0, see the floor test)
    exact = S.residual(REF[:, 10], REF[:, 11], NU)
    bad = S.residual(REF[:, 10], noisy(0.05)(REF[:, 10], NU), NU)
    assert (bad > 10 * exact).all()


def test_exact_residual_floor_decays_with_time():
    r = np.stack([S.residual(REF[i, :-1], REF[i, 1:], NU[i]) for i in range(4)])
    assert (r[:, 0] > 0.1).all() and (r[:, 10:] < 0.03).all()   # early transient inflates R1


def test_disagreement():                                                # FR-11
    same = np.stack([REF[:, 1]] * 3)
    assert np.all(S.disagreement(same) == 0)
    toy = np.array([[[1.0, 0.0]], [[3.0, 0.0]]])                        # mean (2,0), spread 1 -> 0.5
    assert np.allclose(S.disagreement(toy), 0.5)


def test_solver_only_reproduces_reference():                            # FR-18
    out = C.rollout(REF[:, 0], NU, P.SolverOnly(), exact_step, reference=REF)
    assert out["error"].max() < 1e-6 and out["solver_used"].all()


def test_log_shapes_and_counts():                                       # FR-16, FR-17
    out = C.rollout(REF[:, 0], NU, P.SurrogateOnly(), exact_step, reference=REF)
    assert out["error"].shape == (4, 20) and out["traj"].shape == (4, 21, 256)
    assert out["solver_used"].sum() == 0
    out = C.rollout(REF[:, 0], NU, P.FixedInterval(2), exact_step)
    assert (out["solver_used"].sum(1) == 10).all() and np.allclose(out["solver_fraction"], 0.5)


def test_threshold_fires_only_when_residual_is_high():
    exact = C.rollout(REF[:, 0], NU, P.Threshold("residual", 0.35), exact_step)
    bad = C.rollout(REF[:, 0], NU, P.Threshold("residual", 0.35), noisy(0.2))
    assert exact["solver_used"].sum() == 0 and bad["solver_used"].sum() > 20


def test_block_runs_the_solver_for_block_steps():
    class Once(P.Policy):
        block = 3
        def decide(self, step, t, signals, idx): return np.full(len(idx), step == 2)
    out = C.rollout(REF[:, 0], NU, Once(), exact_step)
    expect = np.zeros(20, bool); expect[2:5] = True
    assert (out["solver_used"] == expect).all() and out["fired"][:, 2].all() and not out["fired"][:, 3].any()


def test_combined_and_anchor_policies_run():
    ens = lambda u, nu: np.stack([noisy(0.02, s)(u, nu) for s in range(3)])
    sample = {"residual": np.linspace(0, 0.1, 100), "disagreement": np.linspace(0, 0.1, 100)}
    out = C.rollout(REF[:, 0], NU, P.Combined(("residual", "disagreement"), sample, 0.5), noisy(0.05), ensemble=ens)
    assert out["solver_used"].shape == (4, 20) and np.isfinite(out["signals"]["disagreement"][:, 0]).all()
    out = C.rollout(REF[:, 0], NU, P.AnchorStyle(a=0.5, gamma=2.0, block=3), noisy(0.05))
    assert out["solver_used"].sum() > 0


def test_oracle_label_needs_no_policy_and_is_logged():
    out = C.rollout(REF[:, 0], NU, P.SurrogateOnly(), noisy(0.05), label_local_error=True)
    assert np.isfinite(out["signals"]["local_error"]).all() and out["times"]["label"] > 0


def test_rollback_resolves_the_window_once_and_counts_every_solver_step():
    calls = []

    def solver_(u, nu):
        calls.append(len(u))
        return u + 1.0

    class At(P.Policy):
        def __init__(self, *steps): self.steps = steps
        def decide(self, step, t, signals, idx): return np.full(len(idx), step in self.steps)

    u0, nu = np.zeros((1, 4)), np.ones(1)
    run = lambda pol, w: C.rollout(u0, nu, pol, lambda u, nu: u + 10.0, solver=solver_, steps=6, rollback=w)
    plain = run(At(3), 0)
    assert np.allclose(plain["traj"][0, :, 0], [0, 10, 20, 30, 31, 41, 51])
    back = run(At(3), 2)                              # redo steps 1, 2 and 3
    assert np.allclose(back["traj"][0, :, 0], [0, 10, 11, 12, 13, 23, 33])
    assert back["solver_fraction"][0] == 3 / 6 and back["solver_used"].sum() == 1
    calls.clear()
    twice = run(At(3, 4), 2)                          # second trigger: steps 1-3 are already exact
    assert sum(calls) == 4 and twice["solver_fraction"][0] == 4 / 6
    with pytest.raises(ValueError):
        C.rollout(u0, nu, P.Threshold("steepness", 1.0, block=2), lambda u, nu: u, solver=solver_, rollback=1)
