"""Protocol B, step 2: apply the FROZEN policy to a split. Refuses to run without a valid frozen policy (FR-04).
python evaluate.py --splits test_id shift_mild shift_strong"""
import argparse, csv, os
import numpy as np
import harness as H, policies as P
from stats import bootstrap_ci


def metrics(name, out, eps):
    e = out["error"][:, -1]
    m, lo, hi = bootstrap_ci(e)
    t = out["times"]
    return dict(policy=name, final_mean=m, ci_lo=lo, ci_hi=hi, final_p90=float(np.quantile(e, 0.9)),
                frac_cases_under_eps=float((e <= eps).mean()), solver_fraction=float(out["solver_fraction"].mean()),
                mean_error_over_time=float(out["error"].mean()), wall_s_per_case=out["wall"] / len(e),
                t_surrogate=t["surrogate"], t_signal=t["signal"], t_solver=t["solver"])


def evaluate_split(ctx, data, frozen, extra_ctx=None):
    """extra_ctx: optional context for the ensemble-mean baseline (surrogate = mean of members)."""
    eps = frozen["eps"]
    ctx = ctx.with_floor(H.make_floor(data))                    # R2 set-up: solver runs at this split's viscosity range
    calib_q = {k: np.asarray(v) for k, v in frozen["calib_q"].items()}
    runs = {"surrogate_only": H.run(ctx, data, P.SurrogateOnly()), "solver_only": H.run(ctx, data, P.SolverOnly())}
    if extra_ctx is not None:
        runs["ensemble_mean_only"] = H.run(extra_ctx, data, P.SurrogateOnly())
    for kind, spec in frozen["policies"].items():
        runs[kind] = H.run(ctx, data, H.make_policy(kind, spec["param"], calib_q, block=spec["block"]))
    rows = [metrics(k, v, eps) for k, v in runs.items()]
    return rows, {k: v["error"] for k, v in runs.items()}


def main():
    from lib_adapter import add_common_args, ctx_from_args, build_ctx
    p = add_common_args(argparse.ArgumentParser())
    p.add_argument("--policy", default="results/frozen_policy.json")
    p.add_argument("--splits", nargs="+", default=list(H.TEST_SPLITS))
    p.add_argument("--no-mean-baseline", action="store_true")
    a = p.parse_args()
    paths = [os.path.join(a.ckpt, f"fno_seed{s}.pt") for s in range(5)]
    frozen = H.load_frozen(a.policy, a.data, paths, a.primary)            # exits here if missing or modified
    ctx, _ = ctx_from_args(a)
    mean_ctx = None if a.no_mean_baseline else build_ctx(a.ckpt, a.backend, "mean")[0]
    os.makedirs(a.out, exist_ok=True)
    print(f"frozen policy verified; target eps = {frozen['eps']:.3e}")
    for name in a.splits:
        rows, errs = evaluate_split(ctx, H.load_split(name, a.data, a.max_cases), frozen, mean_ctx)
        with open(os.path.join(a.out, f"eval_{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        np.savez(os.path.join(a.out, f"percase_{name}.npz"), **errs)
        print(f"\n== {name} ==\n{'policy':20s}{'final err (95% CI)':>34s}{'p90':>10s}{'solver frac':>13s}{'<=eps':>8s}")
        for r in rows:
            print(f"{r['policy']:20s}{r['final_mean']:12.3e} [{r['ci_lo']:.2e},{r['ci_hi']:.2e}]"
                  f"{r['final_p90']:10.2e}{r['solver_fraction']:13.3f}{r['frac_cases_under_eps']:8.2f}")


if __name__ == "__main__":
    main()
