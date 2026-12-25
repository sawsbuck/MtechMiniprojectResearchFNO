"""Rollout with correction. One batch of cases advances step by step; a policy decides, per case,
whether the next state comes from the surrogate or the solver."""
import time
import numpy as np
import signals as S
import solver as SV


def solver_step(dt=S.DT):
    return lambda u, nu: SV.advance(u, nu, dt)


def torch_surrogate(model, device="cpu"):
    import torch
    @torch.no_grad()
    def f(u, nu):
        out = model(torch.as_tensor(u, dtype=torch.float32, device=device),
                    torch.as_tensor(nu, dtype=torch.float32, device=device))
        return out.double().cpu().numpy()          # .cpu() also synchronises the GPU for timing
    return f


def torch_ensemble(ens, device="cpu"):
    import torch
    @torch.no_grad()
    def f(u, nu):
        out = ens(torch.as_tensor(u, dtype=torch.float32, device=device),
                  torch.as_tensor(nu, dtype=torch.float32, device=device))
        return out.double().cpu().numpy()          # (M, B, N)
    return f


def rollout(u0, nu, policy, surrogate, solver=None, ensemble=None, reference=None,
            steps=20, dt=S.DT, extra_signals=(), label_local_error=False, floor=None, rollback=0):
    """A non-finite candidate or policy signal always sends that case to the solver (out["fallback"]).
    Policies that decide without looking at the candidate (policy.precommit) skip the surrogate on solver steps.
    Returns dict: traj (B,steps+1,N), fired / solver_used (B,steps) bool, signals {name: (B,steps)},
    error (B,steps) if reference given, solver_fraction (B,), times {component: seconds}.
    rollback=w: when the policy fires at step n, re-solve from the state w steps earlier up to n, so the solver
    also replaces the steps before the trigger. Earlier states are revised in place. Steps already computed by the
    solver from an unchanged state are not repeated. solver_fraction counts every solver step executed, / steps.
    Time components: surrogate, signal (includes ensemble), solver, label (oracle / local error, not part of cost)."""
    u0, nu = np.asarray(u0, float), np.asarray(nu, float)
    solver = solver or solver_step(dt)
    B, N = u0.shape
    if rollback and policy.block > 1:
        raise ValueError("rollback is defined for one-step corrections (block=1)")
    policy.reset(B, u0)
    needed = set(policy.needs) | set(extra_signals) | ({"local_error"} if label_local_error else set())
    if "disagreement" in needed and ensemble is None:
        raise ValueError("disagreement needs an ensemble")
    if ({"residual_r2", "residual_excess"} & needed) and floor is None:
        raise ValueError("residual_r2 / residual_excess need a FloorModel (floor=...)")
    traj = np.empty((B, steps + 1, N)); traj[:, 0] = u0
    sig = {k: np.full((B, steps), np.nan) for k in needed}
    fired = np.zeros((B, steps), bool); used = np.zeros((B, steps), bool)
    fallback = np.zeros((B, steps), bool)     # solver forced by a non-finite candidate or signal
    rem = np.zeros(B, int)
    calls = np.zeros(B, int)                  # solver steps executed, including redone ones
    solved = np.zeros((B, steps), bool)       # traj[:, k+1] is the solver applied to the current traj[:, k]
    times = dict(surrogate=0.0, signal=0.0, solver=0.0, label=0.0)
    clock = time.perf_counter
    wall0 = clock()
    for n in range(steps):
        t = (n + 1) * dt
        state = traj[:, n]
        forced = rem > 0
        idx = np.flatnonzero(~forced)
        nxt = np.empty((B, N)); fire = np.zeros(B, bool)
        # a policy that commits before seeing the candidate needs no surrogate call on its solver steps
        plan = None if (needed or not idx.size) else policy.precommit(n, t, nu[idx], idx)
        if plan is not None:
            plan = np.asarray(plan, bool); fire[idx] = plan
            keep = idx[~plan]
            if keep.size:
                tic = clock(); cand = surrogate(state[keep], nu[keep]); times["surrogate"] += clock() - tic
                nxt[keep] = cand
                bad = ~np.isfinite(cand).all(-1)
                fire[keep] = bad; fallback[keep, n] = bad
        elif idx.size:
            tic = clock(); cand = surrogate(state[idx], nu[idx]); times["surrogate"] += clock() - tic
            s = {}
            tic = clock()
            if {"residual", "residual_r2", "residual_excess"} & needed:
                r1 = S.residual(state[idx], cand, nu[idx], dt)
                if "residual" in needed: s["residual"] = r1
                if "residual_r2" in needed: s["residual_r2"] = r1 / floor(nu[idx], n)
                if "residual_excess" in needed: s["residual_excess"] = np.maximum(r1 - floor(nu[idx], n), 0.0)
            if "steepness" in needed: s["steepness"] = S.steepness(state[idx])
            if "residual_anchor" in needed: s["residual_anchor"] = S.residual_anchor(state[idx], cand, nu[idx], dt)
            if "disagreement" in needed: s["disagreement"] = S.disagreement(ensemble(state[idx], nu[idx]))
            times["signal"] += clock() - tic
            if "local_error" in needed:
                tic = clock(); s["local_error"] = S.local_error(cand, solver(state[idx], nu[idx])); times["label"] += clock() - tic
            for k, v in s.items(): sig[k][idx, n] = v
            bad = ~np.isfinite(cand).all(-1)
            for k in policy.needs: bad |= ~np.isfinite(s[k])
            fire[idx] = np.asarray(policy.decide(n, t, s, idx), bool) | bad
            fallback[idx, n] = bad
            nxt[idx] = cand
        run = forced | fire
        sidx = np.flatnonzero(run)
        if sidx.size and rollback:
            first = max(0, n - rollback)
            start = first + np.argmin(solved[sidx, first:n + 1], axis=1)    # first step the solver has not done
            tic = clock()
            for k in range(first, n):
                m = sidx[start <= k]
                if m.size:
                    traj[m, k + 1] = solver(traj[m, k], nu[m]); calls[m] += 1; solved[m, k] = True
            nxt[sidx] = solver(traj[sidx, n], nu[sidx]); times["solver"] += clock() - tic
        elif sidx.size:
            tic = clock(); nxt[sidx] = solver(state[sidx], nu[sidx]); times["solver"] += clock() - tic
        calls[sidx] += 1; solved[sidx, n] = True
        ended = np.zeros(B, bool)
        rem[forced] -= 1
        ended |= forced & (rem == 0)
        if policy.block > 1: rem[fire] = policy.block - 1
        else: ended |= fire
        if ended.any(): policy.after_solver(ended)
        traj[:, n + 1] = nxt; fired[:, n] = fire; used[:, n] = run
    out = dict(traj=traj, fired=fired, solver_used=used, fallback=fallback, signals=sig, solver_fraction=calls / steps,
               times=times, wall=clock() - wall0)
    if reference is not None:
        ref = np.asarray(reference, float)[:, 1:steps + 1]
        out["error"] = np.linalg.norm(traj[:, 1:] - ref, axis=-1) / np.linalg.norm(ref, axis=-1)
    return out
