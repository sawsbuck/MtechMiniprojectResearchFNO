import json, os, sys, tempfile
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import harness as H, policies as P, signals as S, controller as C, solver
import calibrate, evaluate, signal_quality
from stats import auroc, bootstrap_ci, paired_wilcoxon

DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
X = np.arange(256) / 256


def fake_member(seed, scale=0.002):
    rng = np.random.default_rng(seed)
    def f(u, nu):
        amp = scale * (0.015 / np.asarray(nu)) ** 2                   # worse at low viscosity, like the real shift
        return solver.advance(u, nu, 0.05) + amp[:, None] * np.sin(2 * np.pi * (3 * X + rng.uniform(size=(len(u), 1))))
    return f


def fake_ctx():
    members = [fake_member(s) for s in range(3)]
    return H.Ctx(members[0], lambda u, nu: np.stack([m(u, nu) for m in members]))


@pytest.fixture(scope="module")
def calib(): return H.load_split("val", DATA, 6)
@pytest.fixture(scope="module")
def strong(): return H.load_split("shift_strong", DATA, 6)
@pytest.fixture(scope="module")
def ctx(calib): return fake_ctx().with_floor(H.make_floor(calib, n_grid=3, n_cases=3))


def test_floor_model_depends_on_step_and_viscosity(calib):
    fl = H.make_floor(calib, n_grid=3, n_cases=3)
    nu = np.array([calib.nu.min(), calib.nu.max()])
    assert (fl(nu, 0) > 10 * fl(nu, 10)).all()                       # early transient inflates the floor
    assert fl(nu[:1], 5) > fl(nu[1:], 5)                            # lower viscosity -> larger floor
    r = np.array([S.residual(calib.u[i, k], calib.u[i, k + 1], calib.nu[i]) / fl(calib.nu[i], k)
                  for i in range(len(calib.nu)) for k in range(10, 20)])
    assert 0.1 < np.median(r) < 10                                   # R2 of exact solutions is O(1)


def test_residual_r2_needs_a_floor(calib):
    with pytest.raises(ValueError):
        C.rollout(calib.u[:, 0], calib.nu, P.Threshold("residual_r2", 1.0), fake_member(0))


def test_auroc_and_stats():
    assert auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert np.isnan(auroc([1, 2], [1, 1]))
    m, lo, hi = bootstrap_ci(np.arange(100.0))
    assert lo < m < hi
    assert paired_wilcoxon([1, 2, 3], [1, 2, 3]) == 1.0


def test_match_fraction_is_close(ctx, calib):
    base = H.open_loop(ctx, calib)
    param, f, out = H.match_fraction(ctx, calib, "r2", 0.3, None, H.bracket("r2", base, 0.3), iters=5)
    assert abs(f - 0.3) < 0.12 and param > 0


def test_signal_quality_runs(ctx, calib):
    rec = signal_quality.collect(ctx, calib)
    thr = np.quantile(rec["local_error"], 0.9)
    rows = signal_quality.table("val", rec, thr)
    assert {r["signal"] for r in rows} == set(signal_quality.SIGNALS) | set(signal_quality.BASELINES)
    assert {r["label"] for r in rows} == {"abs", "rel"}
    assert all(np.isfinite(r["auroc_pooled"]) for r in rows if r["label"] == "rel")
    assert (rec["residual_excess"] >= 0).all()
    assert (rec["residual_excess"] <= rec["residual"] + 1e-12).all()


def test_all_bad_label_gives_nan_not_a_crash_and_rel_label_fixes_it(ctx, strong):
    rec = signal_quality.collect(ctx, strong)
    rows = signal_quality.table("strong", rec, thr_abs=0.0)                # every step counts as bad
    assert all(np.isnan(r["auroc_pooled"]) for r in rows if r["label"] == "abs")
    assert all(np.isfinite(r["auroc_pooled"]) for r in rows if r["label"] == "rel" and r["signal"] == "disagreement")


def test_freeze_verify_and_evaluate_roundtrip(ctx, calib, strong, tmp_path):
    path = str(tmp_path / "frozen.json")
    body = calibrate.freeze(ctx, calib, kinds=("fixed", "r3", "disagreement", "combined"), iters=3, data_dir=DATA,
                            out_path=path)
    assert body["eps"] > 0 and set(body["policies"]) == {"fixed", "r3", "disagreement", "combined"}
    fz = H.load_frozen(path, DATA)
    rows, errs = evaluate.evaluate_split(ctx, strong, fz)
    names = {r["policy"] for r in rows}
    assert {"surrogate_only", "solver_only", "fixed", "r3", "combined"} <= names
    solver_row = next(r for r in rows if r["policy"] == "solver_only")
    assert solver_row["final_mean"] < 1e-6 and abs(solver_row["solver_fraction"] - 1) < 1e-9
    # tampering and missing files are refused (FR-04)
    bad = json.load(open(path)); bad["eps"] *= 2; json.dump(bad, open(path, "w"))
    with pytest.raises(SystemExit): H.load_frozen(path, DATA)
    with pytest.raises(SystemExit): H.load_frozen(str(tmp_path / "missing.json"), DATA)


def test_no_leakage_between_real_splits_and_detects_synthetic_overlap(tmp_path):
    assert H.assert_no_overlap(DATA)
    rng = np.random.default_rng(0)
    for name in ("train", "val", "calib", "test_id", "shift_mild", "shift_strong"):
        u = rng.normal(size=(3, 2, 8)); np.savez(tmp_path / f"{name}.npz", u=u, nu=np.ones(3))
    shared = np.load(tmp_path / "train.npz")["u"].copy()
    np.savez(tmp_path / "calib.npz", u=shared, nu=np.ones(3))
    with pytest.raises(AssertionError): H.assert_no_overlap(str(tmp_path))


def test_adapter_with_random_own_checkpoints(tmp_path):
    torch = pytest.importorskip("torch")
    import model as M
    from lib_adapter import build_ctx
    cfg = dict(width=8, modes=4, layers=2, predict_increment=False)
    for s in range(5):
        torch.manual_seed(s)
        torch.save({"model": M.build(cfg).state_dict(), "cfg": cfg, "seed": s}, tmp_path / f"fno_seed{s}.pt")
    u = np.random.default_rng(0).normal(size=(3, 256)); nu = np.full(3, 0.02)
    c0, paths = build_ctx(str(tmp_path), "own", 0, "cpu")
    cm, _ = build_ctx(str(tmp_path), "own", "mean", "cpu")
    assert len(paths) == 5 and c0.surrogate(u, nu).shape == (3, 256)
    assert c0.ensemble(u, nu).shape == (5, 3, 256) and cm.surrogate(u, nu).shape == (3, 256)
    assert (S.disagreement(c0.ensemble(u, nu)) > 0).all()


def test_steepness_signal_and_policy(ctx, calib):
    out = C.rollout(calib.u[:, 0], calib.nu, P.Threshold("steepness", 1e9), fake_member(0), extra_signals=("steepness",))
    assert np.allclose(out["signals"]["steepness"][:, 0], S.steepness(calib.u[:, 0]))
    assert out["solver_used"].sum() == 0
    out = C.rollout(calib.u[:, 0], calib.nu, P.Threshold("steepness", 0.0), fake_member(0))
    assert out["solver_used"].all()


def test_early_solver_policy_and_tuning(ctx, calib):
    out = C.rollout(calib.u[:, 0], calib.nu, P.EarlySolver(4), fake_member(0))
    expect = np.zeros(20, bool); expect[:4] = True
    assert (out["solver_used"] == expect).all()
    param, out, ok = H.tune_for_target(ctx, calib, "early", eps=1e9, calib_q=None, br=(None, None))
    assert param == 0 and ok                                              # a loose target needs no solver at all
    param, out, ok = H.tune_for_target(ctx, calib, "early", eps=1e-6, calib_q=None, br=(None, None))
    assert ok and param >= 15                                             # a tight target needs most of the run


def test_shared_forward_runs_members_once_per_batch():
    from lib_adapter import shared_forward
    calls = []

    def ens(u, nu):
        calls.append(1)
        return np.stack([u, 3 * u])

    sur, ensemble = shared_forward(ens)
    u, nu = np.ones((2, 4)), np.ones(2)
    assert np.allclose(sur(u, nu), 2 * u)
    assert ensemble(u.copy(), nu.copy()).shape == (2, 2, 4) and len(calls) == 1
    sur(2 * u, nu)
    assert len(calls) == 2


def test_anchor_reset_and_scale():
    u0 = np.full((1, 4), 1.0)
    sig = {"residual_anchor": np.array([10.0])}
    for reset, expect in ((True, 0.0), (False, 5.0)):
        p = P.AnchorStyle(0.5, 0.0, 2, reset=reset)
        p.reset(1, u0)
        assert p.decide(0, 0.05, sig, np.array([0]))[0]
        p.after_solver(np.array([True]))
        assert p.eta[0] == expect
    p = P.AnchorStyle(0.5, 0.0, 2, scale=1e6)
    p.reset(1, u0)
    assert not p.decide(0, 0.05, sig, np.array([0]))[0]


def test_anchor_study_budget_matching_moves_towards_budget(monkeypatch):
    import anchor_study as A
    # fake rollout: solver fraction falls as the knob grows, as for a threshold or the anchor scale
    monkeypatch.setattr(A.H, "run", lambda ctx, data, pol: {"solver_fraction": np.array([1 / (1 + pol.scale)])})
    cfg = dict(a=0.5, knob=1.0, block=1, reset=True)
    for budget in (0.2, 0.5):
        _, out = A.match_budget(None, None, None, "anchor", cfg, budget, 10)
        assert abs(out["solver_fraction"][0] - budget) < 0.05
