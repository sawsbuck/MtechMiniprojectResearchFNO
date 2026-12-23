"""Phase 0 step 3: give the ANCHOR-style baseline a fair tuning, and give the other triggers the same solver-block choice.

Paper (arXiv 2512.19643v2): a = 0.1, gamma = 2 for 1D Burgers; the solver runs a fixed number of steps after a
trigger (about 10 of their 100 steps, i.e. about 2 of our 20).
  paper       those constants, no tuning, blocks of 1 and 2 steps
  anchor      a, block, reset and gamma chosen on calib only (cheapest calib solver fraction with p90 <= eps)
  disagreement, residual    block and threshold chosen on calib by the same rule
Frozen: the calib choice applied to the test splits. Matched: one knob moved per split until the solver fraction
hits the budget (label-free): anchor moves `scale`, the others move the threshold.

  python anchor_study.py --max-cases 20     # quick pass -> results/anchor_quick
  python anchor_study.py                    # -> results/anchor  (finished members are skipped)
The full a/block/reset grid costs over an hour per member on 2 CPU cores. --reuse-choice 0 applies member 0's
choice to the others; anchor_full_grid in member*.json records which members searched the full grid."""
import argparse, csv, itertools, json, os
import numpy as np
import harness as H, policies as P
from stats import bootstrap_ci

A_GRID, BLOCKS, RESETS = (0.01, 0.1, 0.5, 1.0), (1, 2, 5), (True, False)
GAMMA_RANGE = (0.0, 30.0)
BUDGETS, TOL = (0.2, 0.5), 0.05


def bisect(ctx, data, make, lo, hi, log, more_solver_when_up, needs_more_solver, iters):
    """Move the knob towards the value where needs_more_solver(out) flips. -> list of (knob, out) tried."""
    tried = []
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi) if log else 0.5 * (lo + hi))
        out = H.run(ctx, data, make(mid))
        tried.append((mid, out))
        if needs_more_solver(out) == more_solver_when_up: lo = mid
        else: hi = mid
    return tried


def tune(ctx, calib, make, lo, hi, log, up, eps, iters):
    """-> (knob, calib solver fraction, calib p90) of the cheapest feasible setting, or None."""
    p90 = lambda o: float(np.quantile(o["error"][:, -1], 0.9))
    tried = bisect(ctx, calib, make, lo, hi, log, up, lambda o: p90(o) > eps, iters)
    ok = [(float(o["solver_fraction"].mean()), p90(o), k) for k, o in tried if p90(o) <= eps]
    if not ok: return None
    f, q, k = min(ok)
    return k, f, q


def open_loop(ctx, data):
    return H.run(ctx, data, P.SurrogateOnly(), extra=("residual", "disagreement"))


def signal_range(base, name):
    s = base["signals"][name]; s = s[np.isfinite(s) & (s > 0)]
    return float(s.min()), float(s.max()) * 1.01


def select(ctx, calib, eps, iters, anchor_grid=None):
    base = open_loop(ctx, calib)
    best = {}

    def consider(family, cfg, make, lo, hi, log, up):
        r = tune(ctx, calib, make, lo, hi, log, up, eps, iters)
        if r is None: return
        key = (r[1], r[2])                                  # solver fraction, then p90
        if family not in best or key < best[family][0]:
            best[family] = (key, dict(cfg, knob=r[0], calib_solver_fraction=r[1], calib_p90=r[2]))

    for a, block, reset in anchor_grid or itertools.product(A_GRID, BLOCKS, RESETS):
        consider("anchor", dict(a=a, block=block, reset=reset),
                 lambda g: P.AnchorStyle(a, g, block, reset=reset), *GAMMA_RANGE, False, True)
    for name in ("disagreement", "residual"):
        lo, hi = signal_range(base, name)
        for block in BLOCKS:
            consider(name, dict(block=block), lambda tau: P.Threshold(name, tau, block=block), lo, hi, True, False)
    return {k: v[1] for k, v in best.items()}


def policy(family, cfg, knob=None, scale=1.0):
    if family.startswith("paper"): return P.AnchorStyle(0.1, 2.0, cfg["block"], reset=True)
    knob = cfg["knob"] if knob is None else knob
    if family == "anchor": return P.AnchorStyle(cfg["a"], cfg["knob"], cfg["block"], scale=scale, reset=cfg["reset"])
    return P.Threshold(family, knob, block=cfg["block"])


def row(protocol, split, budget, family, out, cfg, knob):
    e = out["error"][:, -1]
    m, lo, hi = bootstrap_ci(e)
    return dict(protocol=protocol, split=split, budget=budget, policy=family, block=cfg["block"], knob=knob,
                solver_fraction=float(out["solver_fraction"].mean()), final_mean=m, ci_lo=lo, ci_hi=hi,
                final_p90=float(np.quantile(e, 0.9)))


def match_budget(ctx, data, base, family, cfg, budget, iters):
    """Move one knob until the solver fraction is near `budget`. -> (knob, rollout) closest to it."""
    if family == "anchor":      # knob = log scale on the threshold; larger -> FEWER solver calls
        make, lo, hi = (lambda s: policy("anchor", cfg, scale=s)), 1e-4, 1e4
    else:                       # knob = threshold; larger -> fewer solver calls
        make = lambda t: policy(family, cfg, knob=t)
        lo, hi = signal_range(base, family)
    frac = lambda o: float(o["solver_fraction"].mean())
    tried = bisect(ctx, data, make, lo, hi, True, False, lambda o: frac(o) < budget, iters)
    return min(tried, key=lambda t: abs(frac(t[1]) - budget))


def member_config(k, eps, a, ctx):
    calib = H.load_split("calib", a.data, a.max_cases)
    grid = None
    if a.reuse_choice is not None and k != a.reuse_choice:     # keep that member's (a, block, reset); tune only gamma
        c = json.load(open(f"{a.out}/member{a.reuse_choice}.json"))["chosen"]["anchor"]
        grid = [(c["a"], c["block"], c["reset"])]
    chosen = select(ctx, calib, eps, a.iters, grid)
    for b in (1, 2): chosen[f"paper_block{b}"] = dict(block=b)
    return chosen, grid is None


def run_member(k, eps, a, prior=None):
    """prior: an earlier result for this member; its tuning and frozen rows are kept, matched rows are redone."""
    from lib_adapter import build_ctx
    ctx = build_ctx(a.ckpt, a.backend, k)[0]
    if prior: chosen, full = prior["chosen"], prior.get("anchor_full_grid", True)   # first files lack the key; they ran the full grid
    else: chosen, full = member_config(k, eps, a, ctx)
    rows = [r for r in prior["rows"] if r["protocol"] == "frozen"] if prior else []
    for split in H.TEST_SPLITS:
        data = H.load_split(split, a.data, a.max_cases)
        base = open_loop(ctx, data)
        for fam, cfg in chosen.items():
            if not prior:
                rows.append(row("frozen", split, "", fam, H.run(ctx, data, policy(fam, cfg)), cfg, cfg.get("knob", "")))
            if fam.startswith("paper"): continue
            for budget in BUDGETS:
                knob, out = match_budget(ctx, data, base, fam, cfg, budget, a.match_iters)
                rows.append(row("matched", split, budget, fam, out, cfg, knob))
        print(f"member {k}: {split} done", flush=True)
    return dict(chosen=chosen, anchor_full_grid=full, matched_version=2, rows=rows)


def summarise(done):
    groups = {}
    for k, d in done.items():
        for r in d["rows"]:
            groups.setdefault((r["protocol"], r["split"], r["budget"], r["policy"]), []).append(r)
    out = []
    for (protocol, split, budget, fam), rs in groups.items():
        x = lambda v: np.array([r[v] for r in rs], float)
        out.append(dict(protocol=protocol, split=split, budget=budget, policy=fam, n_members=len(rs),
                        solver_fraction_mean=x("solver_fraction").mean(), final_mean_mean=x("final_mean").mean(),
                        final_mean_std=x("final_mean").std(ddof=1) if len(rs) > 1 else np.nan,
                        final_p90_mean=x("final_p90").mean(),
                        members_matched=int((np.abs(x("solver_fraction") - budget) <= TOL).sum()) if protocol == "matched" else ""))
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--ckpt", default="checkpoints_lib")
    p.add_argument("--backend", default="lib", choices=["lib", "own"])
    p.add_argument("--seeds", default="results/seeds", help="source of the shared target")
    p.add_argument("--members", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", default=None)
    p.add_argument("--max-cases", type=int, default=None)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--match-iters", type=int, default=10)
    p.add_argument("--reuse-choice", type=int, default=None,
                   help="other members reuse this member's anchor (a, block, reset) and tune only gamma")
    a = p.parse_args()
    a.out = a.out or ("results/anchor_quick" if a.max_cases else "results/anchor")
    H.assert_no_overlap(a.data)
    eps = json.load(open(f"{a.seeds}/run_config.json"))["eps"]
    os.makedirs(a.out, exist_ok=True)
    done = {}
    for k in a.members:
        path = f"{a.out}/member{k}.json"
        old = json.load(open(path)) if os.path.exists(path) else None
        if not old or old.get("matched_version") != 2:
            res = dict(run_member(k, eps, a, old), eps=eps, max_cases=a.max_cases)
            json.dump(res, open(path, "w"), indent=1)
        done[k] = json.load(open(path))
    write(f"{a.out}/per_member.csv", [dict(member=k, **r) for k, d in done.items() for r in d["rows"]])
    write(f"{a.out}/chosen.csv", [dict(member=k, policy=n, a=c.get("a", ""), block=c["block"], reset=c.get("reset", ""),
                                       knob=c.get("knob", ""), calib_solver_fraction=c.get("calib_solver_fraction", ""),
                                       calib_p90=c.get("calib_p90", "")) for k, d in done.items() for n, c in d["chosen"].items()])
    write(f"{a.out}/summary.csv", summarise(done))
    print("written to", a.out)


if __name__ == "__main__":
    main()
