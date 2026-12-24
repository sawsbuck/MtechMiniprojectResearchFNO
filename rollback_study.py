"""Phase 0 step 4: does re-solving the last w steps beat correcting only the current step, at equal solver cost?

Disagreement trigger, one-step corrections, w in WINDOWS (w = 0 is the existing method). For each split and budget the
threshold is bisected until the solver fraction (all executed solver steps / 20, redone ones included) is near the
budget; matching uses no error labels.

  python rollback_study.py                                      # pilot: member 0, first 50 cases -> results/rollback_pilot
  python rollback_study.py --max-cases 0 --members 0 1 2 3 4    # full -> results/rollback"""
import argparse, csv, os
import numpy as np
import controller as C, harness as H, policies as P
from anchor_study import BUDGETS, TOL, open_loop, signal_range
from stats import bootstrap_ci, paired_wilcoxon

WINDOWS = (0, 1, 3, 5)


def rollout(ctx, data, tau, w):
    return C.rollout(data.u[:, 0], data.nu, P.Threshold("disagreement", tau), ctx.surrogate, solver=ctx.solver,
                     ensemble=ctx.ensemble, reference=data.u, steps=ctx.steps, dt=ctx.dt, rollback=w)


def match(ctx, data, w, budget, lo, hi, iters):
    """Log bisection on the threshold (larger -> fewer solver calls). -> (tau, rollout) closest to the budget."""
    best = None
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi))
        out = rollout(ctx, data, mid, w)
        f = float(out["solver_fraction"].mean())
        if best is None or abs(f - budget) < best[0]: best = (abs(f - budget), mid, out)
        if f > budget: lo = mid
        else: hi = mid
        if best[0] <= 0.005: break
    return best[1], best[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--ckpt", default="checkpoints_lib")
    p.add_argument("--backend", default="lib", choices=["lib", "own"])
    p.add_argument("--members", type=int, nargs="+", default=[0])
    p.add_argument("--windows", type=int, nargs="+", default=list(WINDOWS))
    p.add_argument("--max-cases", type=int, default=50, help="0 = all cases")
    p.add_argument("--iters", type=int, default=9)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    a.out = a.out or ("results/rollback_pilot" if a.max_cases else "results/rollback")
    from lib_adapter import build_ctx
    os.makedirs(a.out, exist_ok=True)
    for k in a.members:
        ctx = build_ctx(a.ckpt, a.backend, k)[0]
        rows, percase = [], {}
        for split in H.TEST_SPLITS:
            data = H.load_split(split, a.data, a.max_cases or None)
            lo, hi = signal_range(open_loop(ctx, data), "disagreement")
            for budget in BUDGETS:
                base = None
                for w in a.windows:
                    tau, out = match(ctx, data, w, budget, lo, hi, a.iters)
                    e = out["error"][:, -1]
                    base = e if base is None else base
                    f = float(out["solver_fraction"].mean())
                    m, ci_lo, ci_hi = bootstrap_ci(e)
                    rows.append(dict(member=k, split=split, budget=budget, window=w, n_cases=len(e), tau=tau,
                                     solver_fraction=f, matched=abs(f - budget) <= TOL,
                                     triggers_per_case=float(out["fired"].sum(1).mean()), final_mean=m, ci_lo=ci_lo,
                                     ci_hi=ci_hi, final_p90=float(np.quantile(e, 0.9)),
                                     mean_error_over_time=float(out["error"].mean()),
                                     wilcoxon_p_vs_first=paired_wilcoxon(e, base)))
                    percase[f"{split}@{budget}@w{w}"] = e
                    print(f"member {k} {split:13s} budget {budget:.1f} w={w}  solver {f:.3f}  "
                          f"triggers {rows[-1]['triggers_per_case']:.1f}  final {m:.3e}  p90 {rows[-1]['final_p90']:.3e}", flush=True)
        with open(f"{a.out}/member{k}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        np.savez(f"{a.out}/percase_member{k}.npz", **percase)


if __name__ == "__main__":
    main()
