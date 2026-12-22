"""Protocol B, step 1: choose each policy's setting on calib ONLY and freeze it (hash-protected).
target eps = half of the 90th percentile of surrogate-only final-time error on calib; each policy gets the cheapest setting
whose calib 90th-percentile final error is <= eps. python calibrate.py"""
import argparse, os
import numpy as np
import harness as H


def freeze(ctx, calib, kinds=H.KINDS, eps=None, iters=8, block=1, ckpt_paths=(), data_dir="data", out_path=None, primary="0"):
    base = H.open_loop(ctx, calib)
    e0 = base["error"][:, -1]
    eps = float(eps) if eps else float(0.5 * np.quantile(e0, 0.9))
    calib_q = {n: H.quantile_table(base["signals"][n]) for n in H.COMBINED_SIGNALS}
    pol = {}
    for kind in kinds:
        br = H.bracket(kind, base)
        param, out, ok = H.tune_for_target(ctx, calib, kind, eps, calib_q, br, iters=iters, block=block)
        pol[kind] = dict(param=param, block=1 if kind == "fixed" else block, feasible=bool(ok),
                         calib_p90=float(np.quantile(out["error"][:, -1], 0.9)),
                         calib_mean_error=float(out["error"][:, -1].mean()),
                         calib_solver_fraction=float(out["solver_fraction"].mean()))
        print(f"{kind:13s} param={param:<12.5g} solver fraction={pol[kind]['calib_solver_fraction']:.3f} "
              f"calib p90 error={pol[kind]['calib_p90']:.3e} (eps {eps:.3e}) feasible={ok}")
    body = dict(primary=str(primary), eps=eps, quantile=0.9, steps=ctx.steps, calib_n=int(len(calib.nu)),
                surrogate_only_calib_p90=float(np.quantile(e0, 0.9)), policies=pol,
                calib_q={k: v.tolist() for k, v in calib_q.items()},
                calib_sha256=H.file_sha256(f"{data_dir}/calib.npz"),
                ckpt_sha256={os.path.basename(p): H.file_sha256(p) for p in ckpt_paths})
    if out_path:
        H.save_frozen(out_path, body)
        print("frozen ->", out_path)
    return body


def main():
    from lib_adapter import add_common_args, ctx_from_args
    p = add_common_args(argparse.ArgumentParser())
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--block", type=int, default=1)
    p.add_argument("--kinds", nargs="+", default=list(H.KINDS))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H.assert_no_overlap(a.data)
    print("leakage check passed: no initial condition is shared between splits")
    ctx, ckpts = ctx_from_args(a)
    calib = H.load_split("calib", a.data, a.max_cases)
    ctx = ctx.with_floor(H.make_floor(calib))
    freeze(ctx, calib, a.kinds, a.eps, a.iters, a.block, ckpts, a.data, os.path.join(a.out, "frozen_policy.json"), a.primary)


if __name__ == "__main__":
    main()
