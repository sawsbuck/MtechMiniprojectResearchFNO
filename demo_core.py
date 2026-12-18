"""Logic behind the live demo (no UI). run_demo() runs the exact solver, the AI alone, and the hybrid controller."""
import json, os
import numpy as np
import solver as SV, controller as C, harness as H, policies as P
from lib_adapter import build_ctx

X = np.arange(256) / 256
TRAIN_NU = (0.01, 0.03)
KINDS = {"Ensemble disagreement (best signal)": "disagreement", "PDE residual": "residual",
         "Steepness of the wave (free)": "steepness"}
_frozen = None
_ctx = None


def get_ctx():
    global _ctx
    if _ctx is None:
        _ctx = build_ctx("checkpoints_lib", "lib", 0, device="cpu")[0]
    return _ctx


def frozen_param(kind):
    global _frozen
    if _frozen is None:
        _frozen = json.load(open(os.path.join("results", "frozen_policy.json")))["policies"]
    return float(_frozen[kind]["param"])


def make_ic(kind, seed=0, amp=1.0, a1=1.0, a2=0.5, a3=0.25, p2=0.0, p3=0.0):
    if kind == "Random smooth wave (like training)":
        return SV.resample(SV.initial_conditions(np.random.default_rng(int(seed)), 1)[0], 256)
    if kind == "Single sine":
        return amp * np.sin(2 * np.pi * X)
    if kind == "Two bumps":
        return amp * (np.exp(-((X - 0.3) / 0.08) ** 2) - 0.7 * np.exp(-((X - 0.7) / 0.1) ** 2))
    u = a1 * np.sin(2 * np.pi * X) + a2 * np.sin(4 * np.pi * X + p2) + a3 * np.sin(6 * np.pi * X + p3)
    return u


_bt = {}


def budget_threshold(trigger, nu, budget, n=16):
    """Label-free threshold giving roughly `budget` solver use at this viscosity: the (1-budget) quantile of the signal
    over AI-only rollouts of n random training-like waves."""
    key = (trigger, round(float(nu), 4))
    if key not in _bt:
        ctx = get_ctx(); u0 = SV.resample(SV.initial_conditions(np.random.default_rng(12345), n), 256) if False else \
            np.array([SV.resample(w, 256) for w in SV.initial_conditions(np.random.default_rng(12345), n)])
        r = C.rollout(u0, np.full(n, float(nu)), P.SurrogateOnly(), ctx.surrogate, ensemble=ctx.ensemble, steps=20, extra_signals=(trigger,))
        _bt[key] = np.sort(np.nan_to_num(r["signals"][trigger]).ravel())
    v = _bt[key]
    return float(np.quantile(v, min(max(1 - budget, 0.0), 0.999))) if budget < 1 else float(v[0] * 0.5)


def run_demo(u0, nu, trigger="disagreement", caution=1.0, fixed_k=None, budget=None):
    """caution: multiplies the frozen threshold's inverse; 1 = calibrated value, >1 = calls the solver more."""
    ctx = get_ctx()
    u0 = np.asarray(u0, float)[None]; nu_a = np.array([float(nu)])
    ex = [u0[0]]
    adv = C.solver_step()
    for _ in range(20): ex.append(adv(ex[-1][None], nu_a)[0])
    ex = np.array(ex)
    kw = dict(surrogate=ctx.surrogate, ensemble=ctx.ensemble, reference=ex[None], steps=20)
    ai = C.rollout(u0, nu_a, P.SurrogateOnly(), **kw)
    if fixed_k:
        pol = P.FixedInterval(int(fixed_k)); thr = None
    else:
        thr = budget_threshold(trigger, nu, budget) if budget is not None else frozen_param(trigger) / float(caution)
        pol = H.make_policy(trigger, thr)
    hy = C.rollout(u0, nu_a, pol, extra_signals=(trigger,) if not fixed_k else (), **kw)
    sig = hy["signals"].get(trigger)
    return dict(x=X, exact=ex, ai=ai["traj"][0], hybrid=hy["traj"][0], fired=hy["solver_used"][0],
                signal=None if sig is None else np.nan_to_num(sig[0], nan=0.0), threshold=thr,
                err_ai=ai["error"][0], err_hy=hy["error"][0], frac=float(hy["solver_fraction"][0]),
                in_range=TRAIN_NU[0] <= nu <= TRAIN_NU[1])
