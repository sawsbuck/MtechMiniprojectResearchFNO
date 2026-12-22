"""Protocol A (E3): compare triggers at the SAME solver fraction. Thresholds are matched to a target fraction on the
evaluated split using signals only (no error labels are read). Needs the frozen policy file only for the Combined
policy's calibration percentiles. python matched.py --splits shift_strong --fractions 0.2"""
import argparse, csv, os
import numpy as np
import harness as H, policies as P
from stats import bootstrap_ci, paired_wilcoxon


def matched_split(ctx, data, calib_q, fractions, kinds, iters=5, block=1):
    ctx = ctx.with_floor(H.make_floor(data))
    base = H.open_loop(ctx, data)
    rows, percase = [], {}
    for target in fractions:
        res = {}
        for kind in kinds:
            if kind == "fixed":
                k = max(1, int(round(1 / target)))
                out = H.run(ctx, data, P.FixedInterval(k)); param, f = k, float(out["solver_fraction"].mean())
            elif kind == "early":
                mm = int(round(target * ctx.steps))
                out = H.run(ctx, data, P.EarlySolver(mm)); param, f = mm, float(out["solver_fraction"].mean())
            else:
                param, f, out = H.match_fraction(ctx, data, kind, target, calib_q, H.bracket(kind, base, target),
                                                 iters=iters, block=block)
            res[kind] = (param, f, out["error"][:, -1])
        ref = res.get("fixed")
        for kind, (param, f, e) in res.items():
            m, lo, hi = bootstrap_ci(e)
            rows.append(dict(split=data.name, target_fraction=target, policy=kind, param=param, achieved_fraction=f,
                             final_mean=m, ci_lo=lo, ci_hi=hi, final_p90=float(np.quantile(e, 0.9)),
                             wilcoxon_p_vs_fixed=paired_wilcoxon(e, ref[2]) if ref is not None and kind != "fixed" else float("nan")))
            percase[f"{kind}@{target}"] = e
    return rows, percase


def main():
    from lib_adapter import add_common_args, ctx_from_args
    p = add_common_args(argparse.ArgumentParser())
    p.add_argument("--policy", default="results/frozen_policy.json")
    p.add_argument("--splits", nargs="+", default=list(H.TEST_SPLITS))
    p.add_argument("--fractions", nargs="+", type=float, default=[0.2])
    p.add_argument("--kinds", nargs="+", default=list(H.KINDS))
    p.add_argument("--iters", type=int, default=5)
    a = p.parse_args()
    paths = [os.path.join(a.ckpt, f"fno_seed{s}.pt") for s in range(5)]
    frozen = H.load_frozen(a.policy, a.data, paths, a.primary)
    calib_q = {k: np.asarray(v) for k, v in frozen["calib_q"].items()}
    ctx, _ = ctx_from_args(a)
    os.makedirs(a.out, exist_ok=True)
    for name in a.splits:
        rows, percase = matched_split(ctx, H.load_split(name, a.data, a.max_cases), calib_q, a.fractions, a.kinds, a.iters)
        with open(os.path.join(a.out, f"matched_{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        np.savez(os.path.join(a.out, f"matched_percase_{name}.npz"), **percase)
        print(f"\n== {name} (label-free matching) ==")
        print(f"{'policy':14s}{'target':>8s}{'achieved':>10s}{'final err (95% CI)':>34s}{'p vs fixed':>12s}")
        for r in rows:
            print(f"{r['policy']:14s}{r['target_fraction']:8.2f}{r['achieved_fraction']:10.3f}"
                  f"{r['final_mean']:12.3e} [{r['ci_lo']:.2e},{r['ci_hi']:.2e}]{r['wilcoxon_p_vs_fixed']:12.3g}")


if __name__ == "__main__":
    main()
