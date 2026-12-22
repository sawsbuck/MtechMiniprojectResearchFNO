"""E5: cost of each policy against solver-only, same hardware, warm-up excluded, median of repeats.
Two batch sizes: 1 (one case at a time, the latency view) and N (the throughput view). Also micro-benchmarks of the
components and the one-off R2/R3 floor set-up cost.  python timing.py --split test_id"""
import argparse, csv, json, os, platform, time
import numpy as np
import harness as H, policies as P, signals as S


def sub(data, n): return H.Data(data.u[:n], data.nu[:n], data.name)


def time_policy(ctx, data, policy_fn, reps, batch):
    """median wall seconds per case. batch=1 loops over cases one at a time."""
    n = len(data.nu)
    def once():
        t0 = time.perf_counter(); last = None
        if batch == 1:
            fr = []
            for i in range(n):
                last = H.run(ctx, H.Data(data.u[i:i + 1], data.nu[i:i + 1]), policy_fn()); fr.append(last["solver_fraction"][0])
            return (time.perf_counter() - t0) / n, float(np.mean(fr)), None
        last = H.run(ctx, data, policy_fn())
        return (time.perf_counter() - t0) / n, float(last["solver_fraction"].mean()), last["times"]
    once()                                                     # warm-up, not counted
    res = [once() for _ in range(reps)]
    i = int(np.argsort([r[0] for r in res])[len(res) // 2])
    return res[i]


def bench(fn, reps=5):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    from lib_adapter import add_common_args, ctx_from_args, build_ctx
    p = add_common_args(argparse.ArgumentParser())
    p.add_argument("--policy", default="results/frozen_policy.json")
    p.add_argument("--split", default="test_id")
    p.add_argument("--n", type=int, default=50, help="cases in the throughput batch")
    p.add_argument("--n1", type=int, default=5, help="cases run one at a time")
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    paths = [os.path.join(a.ckpt, f"fno_seed{s}.pt") for s in range(5)]
    frozen = H.load_frozen(a.policy, a.data, paths, a.primary)
    import torch
    ctx, _ = ctx_from_args(a)
    mean_ctx = build_ctx(a.ckpt, a.backend, "mean")[0]
    data = H.load_split(a.split, a.data, a.n)
    t0 = time.perf_counter(); floor = H.make_floor(data); floor_setup = time.perf_counter() - t0
    ctx = ctx.with_floor(floor); mean_ctx = mean_ctx.with_floor(floor)
    calib_q = {k: np.asarray(v) for k, v in frozen["calib_q"].items()}
    policies = {"solver_only": (ctx, P.SolverOnly), "surrogate_only": (ctx, P.SurrogateOnly),
                "ensemble_mean_only": (mean_ctx, P.SurrogateOnly)}
    for kind, spec in frozen["policies"].items():
        policies[kind] = (ctx, (lambda k=kind, s=spec: H.make_policy(k, s["param"], calib_q, block=s["block"])))
    info = dict(cpu=platform.processor() or platform.machine(), cores=os.cpu_count(), torch=torch.__version__,
                torch_threads=torch.get_num_threads(), device="cpu" if not torch.cuda.is_available() else "cuda",
                python=platform.python_version(), split=a.split, n_throughput=a.n, n_latency=a.n1,
                floor_setup_s=floor_setup, floor_setup_solver_trajectories=6 * 8)
    rows = []
    for batch, d in ((1, sub(data, a.n1)), (a.n, data)):
        base = None
        for name, (c, pf) in policies.items():
            wall, frac, comps = time_policy(c, d, pf, a.reps, batch)
            base = wall if name == "solver_only" else base
            row = dict(policy=name, batch=batch, wall_s_per_case=wall, solver_fraction=frac,
                       speedup_vs_solver_only=(base / wall) if base else float("nan"))
            if comps: row.update({f"t_{k}_per_case": v / len(d.nu) for k, v in comps.items() if k != "label"})
            rows.append(row)
            print(f"batch {batch:3d}  {name:20s} {1e3*wall:9.1f} ms/case  solver frac {frac:5.2f}  speedup {row['speedup_vs_solver_only']:6.2f}x")
    # component micro-benchmarks on one batch of states
    u, nu = data.u[:, 5], data.nu
    comp = {"solver_interval": bench(lambda: ctx.solver(u, nu) if ctx.solver else H.C.solver_step()(u, nu)),
            "one_member_forward": bench(lambda: ctx.surrogate(u, nu)),
            "five_member_forward": bench(lambda: ctx.ensemble(u, nu)),
            "residual_R1": bench(lambda: S.residual(u, data.u[:, 6], nu))}
    comp = {k: v / len(nu) for k, v in comp.items()}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "timing.csv"), "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("policy", "batch"), k))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    json.dump(dict(info=info, components_s_per_case=comp), open(os.path.join(a.out, "timing_info.json"), "w"), indent=1)
    print("components (ms per case):", {k: round(1e3 * v, 3) for k, v in comp.items()})
    print("floor set-up (one-off, solver runs): %.1fs" % floor_setup)


if __name__ == "__main__":
    main()
