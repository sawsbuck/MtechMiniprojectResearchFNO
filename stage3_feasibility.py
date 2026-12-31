"""Stage 3B.0: exact fixed-state risk/cost frontiers, not deployable policies."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import baselines as B
import harness as H
import policies as P
import signals as S
import solver as SV
from stage3_diagnostic import calibration_fingerprint

REGIMES = {"id": (0.010, 0.030, 2026123101),
           "mild": (0.007, 0.010, 2026123102),
           "strong": (0.004, 0.006, 2026123103)}
GENERATORS = ("fno", "solver", "periodic", "greedy_oracle")
SCORES = ("disagreement", "residual", "residual_anchor", "viscosity", "viscosity_time")
N_CASES, STEPS, N_BOOT = 200, 20, 500
TARGET, BUDGET = .10, .50
MIN_ACCEPT, MIN_CASES = 100, 20
FROZEN = Path("research/experiments/stage3b0-tolerance.json")


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def ic_hash(row):
    return hashlib.sha256(np.asarray(row, dtype="<f4").tobytes()).hexdigest()


def generate_fresh(regime, data_dir):
    lo, hi, seed = REGIMES[regime]
    from generate import SPLITS
    if seed in {s[2] for s in SPLITS.values()}:
        raise ValueError("overlapping data seed")
    rng = np.random.default_rng(seed)
    nu = np.exp(rng.uniform(np.log(lo), np.log(hi), N_CASES))
    fine = SV.initial_conditions(rng, N_CASES)
    initial = SV.resample(fine, SV.N_OUT).astype(np.float32)
    fresh = {ic_hash(row) for row in initial}
    if len(fresh) != N_CASES:
        raise ValueError("duplicate fresh initial states")
    for name in SPLITS:
        with np.load(Path(data_dir) / f"{name}.npz") as arr:
            old = {ic_hash(row) for row in arr["u"][:, 0]}
        if fresh & old:
            raise ValueError(f"fresh initial states overlap {name}")
    reference = np.concatenate([SV.trajectory(fine[i:i+50], nu[i:i+50],
                                              n_snap=STEPS, dt_snap=S.DT)
                                for i in range(0, N_CASES, 50)]).astype(np.float32)
    if not np.array_equal(initial, reference[:, 0]):
        raise ValueError("initial/reference mismatch")
    return reference, nu.astype(np.float32), sorted(fresh)


def collect(ensemble, solve, reference, nu, mode, tolerance, viscosity_model):
    """Fully label all candidates from the same state; only greedy oracle uses labels."""
    if mode not in GENERATORS:
        raise ValueError(mode)
    reference, nu = np.asarray(reference, float), np.asarray(nu, float)
    n, length, _ = reference.shape
    steps = length - 1
    scores = {k: np.empty((n, steps)) for k in SCORES}
    scores["viscosity"][:] = B.scores("viscosity", nu, steps)
    scores["viscosity_time"][:] = B.scores("viscosity_time", nu, steps, viscosity_model)
    error = np.empty((n, steps))
    global_error = np.empty_like(error)
    actions = np.zeros((n, steps), bool)
    invalid = np.zeros_like(actions)
    state = reference[:, 0].copy()
    for t in range(steps):
        preds = ensemble(state, nu)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            candidate = np.asarray(preds, float).mean(0)
            scores["disagreement"][:, t] = S.disagreement(preds)
            scores["residual"][:, t] = S.residual(state, candidate, nu)
            scores["residual_anchor"][:, t] = S.residual_anchor(state, candidate, nu)
        numerical = solve(state, nu)
        if not np.isfinite(numerical).all():
            raise FloatingPointError("invalid numerical oracle")
        invalid[:, t] = ~np.isfinite(candidate).all(axis=1)
        with np.errstate(invalid="ignore", over="ignore"):
            error[:, t] = S.local_error(candidate, numerical)
        bad = invalid[:, t] | ~np.isfinite(error[:, t]) | (error[:, t] > tolerance)
        if mode == "greedy_oracle":
            use = bad
        else:
            use = invalid[:, t] | (mode == "solver") | ((mode == "periodic") & ((t+1) % 2 == 0))
        actions[:, t] = use
        state = np.where(use[:, None], numerical, candidate)
        ref = reference[:, t+1]
        global_error[:, t] = np.linalg.norm(state-ref, axis=1) / (np.linalg.norm(ref, axis=1)+1e-12)
    if not np.isfinite(global_error).all():
        raise FloatingPointError("nonfinite trajectory errors")
    return dict(error=error, invalid=invalid, actions=actions, trajectory_error=global_error, **scores)


class ThresholdPool:
    """Exact acceptance rule score <= tau; ties cannot be split.

    Each bootstrap uses integer trajectory multiplicities and re-optimizes over
    the same complete set of groups, including groups absent in a resample.
    """
    def __init__(self, score, bad, invalid):
        self.shape = score.shape
        if score.ndim != 2 or bad.shape != score.shape or invalid.shape != score.shape:
            raise ValueError("candidate matrices must match")
        valid = np.isfinite(score) & ~invalid
        self.taus, self.group = np.unique(score[valid], return_inverse=True)
        self.case = np.broadcast_to(np.arange(score.shape[0])[:, None], score.shape)[valid]
        self.bad = bad[valid].astype(int)
        self.first = np.full(score.shape[0], len(self.taus), dtype=int)
        np.minimum.at(self.first, self.case, self.group)

    def frontier(self, weights):
        weights = np.asarray(weights, int)
        n = int(weights.sum() * self.shape[1])
        w = weights[self.case]
        g = len(self.taus)
        # Prepend acceptance of zero candidates. A score-nonfinite or invalid
        # candidate is never admitted, even at the last finite threshold.
        accept = np.r_[0, np.cumsum(np.bincount(self.group, weights=w, minlength=g))].astype(int)
        bad = np.r_[0, np.cumsum(np.bincount(self.group, weights=w*self.bad, minlength=g))].astype(int)
        counts = np.bincount(self.first, weights=weights, minlength=g+1)[:g]
        cases = np.r_[0, np.cumsum(counts)].astype(int)
        risk = np.divide(bad, accept, out=np.full(g+1, np.nan), where=accept>0)
        cost = (n-accept)/n
        return dict(tau=np.r_[-np.inf, self.taus], accepted=accept, bad=bad,
                    accepting_cases=cases, risk=risk, cost=cost)


def optimum(frontier, min_accept=MIN_ACCEPT, min_cases=MIN_CASES, target=TARGET, budget=BUDGET):
    f = frontier
    support = (f["accepted"] >= min_accept) & (f["accepting_cases"] >= min_cases)
    at_budget = np.flatnonzero(support & (f["cost"] <= budget))
    at_risk = np.flatnonzero(support & (f["risk"] <= target))
    # Deterministic tie-break: at budget minimize risk then cost;
    # at target minimize cost then risk.
    i = min(at_budget, key=lambda k: (f["risk"][k], f["cost"][k])) if at_budget.size else None
    j = min(at_risk, key=lambda k: (f["cost"][k], f["risk"][k])) if at_risk.size else None
    stats = dict(best_risk_at_budget=float(f["risk"][i]) if i is not None else None,
                 cost_at_best_risk=float(f["cost"][i]) if i is not None else None,
                 min_cost_at_target=float(f["cost"][j]) if j is not None else None,
                 risk_at_min_cost=float(f["risk"][j]) if j is not None else None,
                 accepted_at_best_risk=int(f["accepted"][i]) if i is not None else None,
                 accepting_cases_at_best_risk=int(f["accepting_cases"][i]) if i is not None else None)
    stats["joint_feasible"] = bool(i is not None and f["risk"][i] <= target)
    return stats


def oracle(total, bad, forced=0, target=TARGET, budget=BUDGET):
    """Optimistic fixed-pool oracle; no support constraint. Invalid candidates are bad."""
    if not 0 <= forced <= bad <= total or total <= 0:
        raise ValueError("invalid counts")
    k = math.floor(budget*total)
    risk = max(0, bad-k)/(total-k) if forced <= k < total else None
    # Avoid round-off at integer boundaries in the fixed 1/10 target.
    required = (10*bad-total+8)//9 if target == .1 else math.ceil((bad-target*total)/(1-target))
    minimum = max(0, forced, required)
    cost = minimum/total if minimum < total else None
    return dict(best_risk_at_budget=risk, min_cost_at_target=cost,
                joint_feasible=bool(risk is not None and risk <= target))


def intervals(rows):
    out = dict(bootstrap_joint_fraction=float(np.mean([r["joint_feasible"] for r in rows])))
    for key in ("best_risk_at_budget", "min_cost_at_target"):
        a = np.array([r[key] for r in rows if r[key] is not None], float)
        out[key+"_bootstrap_finite"] = int(len(a))
        out[key+"_ci95_conditional_finite"] = np.quantile(a, [.025,.975]).tolist() if len(a) else None
    return out


def analyze_pool(pool, tolerance, weights_boot, out, mode):
    bad = pool["invalid"] | ~np.isfinite(pool["error"]) | (pool["error"] > tolerance)
    forced = pool["invalid"]
    actions = pool["actions"]
    n, t = bad.shape
    weights = np.ones(n, int)
    num, invalid_count = int(bad.sum()), int(forced.sum())
    ideal = oracle(n*t, num, invalid_count)
    oracle_draws = [oracle(n*t, int(w@bad.sum(1)), int(w@forced.sum(1))) for w in weights_boot]
    generators = dict(bad_prevalence=float(bad.mean()), bad_candidates=num, total_candidates=n*t,
                      invalid_candidates=invalid_count, generator_solver_fraction=float(actions.mean()),
                      generator_accepted_steps=int((~actions).sum()),
                      generator_accepted_bad_rate=float(bad[~actions].mean()) if (~actions).any() else None,
                      final_mean=float(pool["trajectory_error"][:, -1].mean()),
                      final_p90=float(np.quantile(pool["trajectory_error"][:, -1], .9)))
    summary = dict(generator=mode, **generators, oracle=dict(**ideal, **intervals(oracle_draws)), scores={})
    curves = {}
    k = np.arange(n*t)
    risks = np.maximum(0, num-k)/(n*t-k)
    risks[k<invalid_count] = np.nan
    curves["perfect_label_oracle"] = (k/(n*t), risks)
    with (out / f"frontiers_{mode}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["score","threshold","accepted","bad_accepted","accepting_cases","cost","risk"])
        for i in range(n*t):
            writer.writerow(["perfect_label_oracle","",n*t-i,max(0,num-i),"",k[i]/(n*t),
                             risks[i] if np.isfinite(risks[i]) else ""])
        for score in SCORES:
            grouped = ThresholdPool(pool[score], bad, forced)
            exact = grouped.frontier(weights)
            # Ideal oracle must dominate every finite fixed-pool threshold at
            # its exact rejected count; no floating point budget rounding.
            reject = n*t-exact["accepted"]
            valid = exact["accepted"] > 0
            lower = np.maximum(0,num-reject[valid])/exact["accepted"][valid]
            if np.any(exact["risk"][valid] + 1e-12 < lower):
                raise AssertionError("observable score beats ideal oracle")
            point = optimum(exact)
            draws = [optimum(grouped.frontier(w)) for w in weights_boot]
            summary["scores"][score] = dict(**point, **intervals(draws))
            support = (exact["accepted"] >= MIN_ACCEPT) & (exact["accepting_cases"] >= MIN_CASES)
            curves[score] = (exact["cost"][support], exact["risk"][support])
            for i in range(len(exact["tau"])):
                writer.writerow([score,exact["tau"][i],exact["accepted"][i],exact["bad"][i],
                                 exact["accepting_cases"][i],exact["cost"][i],
                                 exact["risk"][i] if np.isfinite(exact["risk"][i]) else ""])
    return summary, curves


def plot(curves, out, regime):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    for ax, (mode, series) in zip(axes.ravel(), curves.items()):
        for name, (x, y) in series.items():
            keep = np.isfinite(y)
            x, y = x[keep], y[keep]
            order = np.argsort(x)
            ax.step(100*x[order], 100*np.minimum.accumulate(y[order]), where="post",
                    label=name.replace("_"," "), linestyle="--" if name=="perfect_label_oracle" else "-")
        ax.axhline(10,color="black",linestyle=":",linewidth=1)
        ax.axvline(50,color="black",linestyle=":",linewidth=1)
        ax.set_title(mode.replace("_"," "))
        ax.set_xlim(0,100); ax.set_ylim(0,100)
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.supxlabel("Hypothetical solver budget at most (%)")
    fig.supylabel("Minimum accepted violation rate (%)")
    fig.suptitle(f"{regime}: hindsight fixed-pool frontiers (not closed-loop policies)")
    fig.tight_layout()
    fig.savefig(out/"risk_cost_frontiers.png",dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--regime", choices=REGIMES, required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--ckpt", default="checkpoints_lib")
    p.add_argument("--out", default="results/stage3_feasibility")
    a = p.parse_args()
    out = Path(a.out)/a.regime
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(FROZEN.read_text())
    actual = calibration_fingerprint(a.data,a.ckpt)
    if any(frozen.get(k)!=v for k,v in actual.items()) or frozen["target"]!=TARGET or frozen["budget"]!=BUDGET:
        raise ValueError("Stage 3A tolerance/checkpoint/calibration provenance mismatch")
    tolerance = frozen["local_error_tolerance"]
    if not np.isfinite(tolerance) or tolerance<=0:
        raise ValueError("invalid tolerance")
    import torch
    from lib_adapter import build_ctx
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ctx, _ = build_ctx(a.ckpt,"lib","mean",device="cpu")
    calib = H.load_split("calib",a.data)
    base = H.run(ctx,calib,P.SurrogateOnly(),label=True)
    labels = base["signals"]["local_error"]
    if not np.isfinite(labels).all():
        raise ValueError("nonfinite calibration local error")
    model = B.fit_error_model(labels,calib.nu)
    # Fit and record before generating any fresh trajectories.
    write_json(out/"calibration.json", dict(tolerance=frozen,viscosity_time_model=model.tolist()))
    reference, nu, fresh_hashes = generate_fresh(a.regime,a.data)
    np.savez_compressed(out/"fresh_reference.npz",u=reference,nu=nu,t=np.arange(STEPS+1)*S.DT)
    sha = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    write_json(out/"manifest.json",dict(commit=sha,regime=a.regime,viscosity_seed=REGIMES[a.regime],
               cases=N_CASES,steps=STEPS,dt=S.DT,bootstrap=N_BOOT,initial_sha256=fresh_hashes,
               reference_sha256=H.file_sha256(str(out/"fresh_reference.npz")), **actual))
    rng = np.random.default_rng(REGIMES[a.regime][2]+100)
    weights_boot = np.array([np.bincount(rng.integers(0,N_CASES,N_CASES),minlength=N_CASES)
                             for _ in range(N_BOOT)])
    summaries, curves = [], {}
    for mode in GENERATORS:
        # Batch size 50 keeps neural and numerical memory use bounded.
        chunks = [collect(ctx.ensemble, lambda u,v: SV.advance(u,v,S.DT),
                          reference[i:i+50],nu[i:i+50],mode,tolerance,model)
                  for i in range(0,N_CASES,50)]
        pool = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        np.savez_compressed(out/f"pool_{mode}.npz",**pool)
        summary, curves[mode] = analyze_pool(pool,tolerance,weights_boot,out,mode)
        summary["regime"] = a.regime
        summaries.append(summary)
        print("FEASIBILITY",json.dumps(summary,allow_nan=False),flush=True)
    write_json(out/"summary.json",summaries)
    plot(curves,out,a.regime)


if __name__ == "__main__":
    main()
