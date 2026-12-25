"""Cheap baselines that never look at the surrogate's output: random, viscosity-only and viscosity+time.
All three are a solver mask (cases, steps) built before the rollout (policies.Schedule). Fitting and threshold
tuning use calib only.

  viscosity      solve the whole trajectory when nu < threshold
  viscosity_time solve step n when the predicted one-step error exp(a_n + b_n log nu) > threshold; a_n, b_n are
                 least-squares fits to calib one-step errors (surrogate-only rollout, one primary at a time)
  random         the same number m of random steps in every case

Equal budget: exactly round(f * cases * steps) solver steps for the two viscosity policies (ties broken by case
order), exactly round(f * steps) per case for random, averaged over RANDOM_SEEDS.
Frozen: cheapest threshold / m whose calib p90 final error is <= eps.

  python baselines.py                 # all five members and the ensemble mean -> results/audit"""
import argparse, csv, json, os
import numpy as np
import harness as H, policies as P
from stats import bootstrap_ci, paired_wilcoxon

RANDOM_SEEDS = (0, 1, 2, 3, 4)


def fit_error_model(local_error, nu):
    """local_error (cases, steps), nu (cases,) -> (steps, 2): slope and intercept of log error against log nu."""
    x = np.log(nu)
    y = np.log(np.maximum(local_error, 1e-12))
    return np.stack([np.polyfit(x, y[:, n], 1) for n in range(y.shape[1])])


def scores(kind, nu, steps, model=None):
    """Higher score = more in need of the solver."""
    if kind == "viscosity":
        return np.repeat(-np.log(nu)[:, None], steps, 1)
    return model[:steps, 1] + model[:steps, 0] * np.log(nu)[:, None]


def top_k(score, fraction):
    """Mask with exactly round(fraction * size) True entries, at the highest scores."""
    k = int(round(fraction * score.size))
    mask = np.zeros(score.size, bool)
    mask[np.argsort(-score.ravel(), kind="stable")[:k]] = True
    return mask.reshape(score.shape)


def random_mask(cases, steps, m, seed):
    order = np.random.default_rng(seed).random((cases, steps)).argsort(1).argsort(1)
    return order < m


def tune_threshold(ctx, calib, score, eps, q=0.9):
    """Cheapest threshold (fire when score > tau) whose calib q-quantile final error is <= eps. Bisection over the
    distinct scores, which assumes more solver steps never hurt; the returned setting is always one that was run."""
    taus = np.concatenate([[np.inf], np.unique(score)[::-1], [-np.inf]])     # cheapest first
    lo, hi, best = 0, len(taus) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        out = H.run(ctx, calib, P.Schedule(score > taus[mid]))
        if np.quantile(out["error"][:, -1], q) <= eps:
            best, hi = (float(taus[mid]), out), mid - 1
        else:
            lo = mid + 1
    return best if best else (float("-inf"), out)


def tune_random(ctx, calib, eps, q=0.9):
    """Smallest m (bisection over 0..steps) whose calib p90 final error, averaged over seeds, is <= eps."""
    B, lo, hi = len(calib.nu), 0, ctx.steps          # m = steps is solver-only, always feasible
    while lo < hi:
        m = (lo + hi) // 2
        outs = [H.run(ctx, calib, P.Schedule(random_mask(B, ctx.steps, m, s))) for s in RANDOM_SEEDS]
        if np.quantile(np.mean([o["error"][:, -1] for o in outs], 0), q) <= eps:
            hi = m
        else:
            lo = m + 1
    return lo


def row(protocol, split, budget, policy, errors, fraction, eps):
    m, lo, hi = bootstrap_ci(errors)
    return dict(protocol=protocol, split=split, budget=budget, policy=policy, solver_fraction=fraction,
                final_mean=m, ci_lo=lo, ci_hi=hi, final_p90=float(np.quantile(errors, 0.9)),
                frac_cases_under_eps=float((errors <= eps).mean()))


def run_primary(ctx, calib, splits, eps, budgets):
    base = H.run(ctx, calib, P.SurrogateOnly(), label=True)
    model = fit_error_model(base["signals"]["local_error"], calib.nu)
    tau = {k: tune_threshold(ctx, calib, scores(k, calib.nu, ctx.steps, model), eps)[0]
           for k in ("viscosity", "viscosity_time")}
    m_rand = tune_random(ctx, calib, eps)
    rows, percase = [], {}
    for data in splits:
        B, T = len(data.nu), ctx.steps

        def add(protocol, budget, name, masks):
            outs = [H.run(ctx, data, P.Schedule(mk)) for mk in masks]
            e = np.mean([o["error"][:, -1] for o in outs], 0)
            f = float(np.mean([o["solver_fraction"].mean() for o in outs]))
            rows.append(row(protocol, data.name, budget, name, e, f, eps))
            percase[f"{protocol}|{data.name}|{budget}|{name}"] = e

        for k in ("viscosity", "viscosity_time"):
            s = scores(k, data.nu, T, model)
            add("frozen", "", k, [s > tau[k]])
            for f in budgets:
                add("matched", f, k, [top_k(s, f)])
        add("frozen", "", "random", [random_mask(B, T, m_rand, s) for s in RANDOM_SEEDS])
        for f in budgets:
            add("matched", f, "random", [random_mask(B, T, int(round(f * T)), s) for s in RANDOM_SEEDS])
    settings = dict(tau=tau, random_steps=m_rand, error_model=model.tolist())
    return rows, percase, settings


def main():
    from lib_adapter import build_ctx
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--ckpt", default="checkpoints_lib")
    p.add_argument("--backend", default="lib", choices=["lib", "own"])
    p.add_argument("--out", default="results/audit")
    p.add_argument("--max-cases", type=int, default=None)
    p.add_argument("--primaries", nargs="+", default=["0", "1", "2", "3", "4", "mean"])
    p.add_argument("--merge-only", action="store_true", help="join the per-primary files into baselines.csv")
    a = p.parse_args()
    if a.merge_only:
        return merge(a.out, a.primaries)
    eps = json.load(open("results/seeds/run_config.json"))["eps"]
    H.assert_no_overlap(a.data)
    calib = H.load_split("calib", a.data, a.max_cases)
    splits = [H.load_split(s, a.data, a.max_cases) for s in H.TEST_SPLITS]
    os.makedirs(a.out, exist_ok=True)
    for prim in a.primaries:
        ctx = build_ctx(a.ckpt, a.backend, prim if prim == "mean" else int(prim))[0]
        rows, percase, settings = run_primary(ctx, calib, splits, eps, (0.2, 0.5))
        np.savez(os.path.join(a.out, f"baselines_percase_{prim}.npz"), **percase)
        json.dump(dict(eps=eps, max_cases=a.max_cases, settings=settings, rows=[dict(primary=prim, **r) for r in rows]),
                  open(os.path.join(a.out, f"baselines_{prim}.json"), "w"), indent=1)
        print("done primary", prim, flush=True)


def merge(out, primaries):
    parts = [json.load(open(os.path.join(out, f"baselines_{k}.json"))) for k in primaries]
    rows = [r for part in parts for r in part["rows"]]
    with open(os.path.join(out, "baselines.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
