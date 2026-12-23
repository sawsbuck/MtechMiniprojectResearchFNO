"""Repeat the study with each of the 5 members as the primary surrogate, then report mean and spread across members.
Disagreement always uses all 5 members. Every member gets its own thresholds, chosen on calib only, against ONE shared
target eps (default: mean over members of half the surrogate-only calib p90), so the members are comparable.

  python run_seeds.py --max-cases 20 --iters 4     # quick pass, written to results/seeds_quick
  python run_seeds.py                              # full run, written to results/seeds
  python run_seeds.py --aggregate-only             # rebuild the summaries from existing per-member files

Finished stages are skipped on re-run (safe after a Colab disconnect); --force redoes them."""
import argparse, csv, glob, json, os, subprocess, sys
import numpy as np
import harness as H, policies as P

MEMBERS = (0, 1, 2, 3, 4)


def shared_eps(a):
    from lib_adapter import build_ctx
    calib = H.load_split("calib", a.data, a.max_cases)
    per = {}
    for k in MEMBERS:
        ctx = build_ctx(a.ckpt, a.backend, k)[0]
        e = H.run(ctx, calib, P.SurrogateOnly())["error"][:, -1]
        per[k] = float(0.5 * np.quantile(e, 0.9))
    return float(np.mean(list(per.values()))), per


def stage(done, cmd, force):
    if os.path.exists(done) and not force:
        print("skip (done):", done); return
    if os.path.exists(done): os.remove(done)
    print(">>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable] + cmd, check=True)
    open(done, "w").close()


def run_member(k, eps, a):
    d = os.path.join(a.out, f"seed{k}"); os.makedirs(d, exist_ok=True)
    pol = os.path.join(d, "frozen_policy.json")
    com = ["--primary", str(k), "--data", a.data, "--ckpt", a.ckpt, "--backend", a.backend, "--out", d]
    if a.max_cases: com += ["--max-cases", str(a.max_cases)]
    stage(f"{d}/signals.done", ["signal_quality.py"] + com, a.force)
    stage(f"{d}/calibrate.done", ["calibrate.py", "--eps", repr(eps), "--iters", str(a.iters)] + com, a.force)
    stage(f"{d}/evaluate.done", ["evaluate.py", "--policy", pol] + com, a.force)
    stage(f"{d}/matched.done", ["matched.py", "--policy", pol, "--iters", str(a.match_iters), "--fractions"]
          + [str(f) for f in a.fractions] + com, a.force)


def summarise(records, keys, values):
    """records: dicts with 'member'. -> one row per key combination: mean, std (ddof=1), min, max of each value."""
    groups = {}
    for r in records:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    rows = []
    for key, rs in groups.items():
        row = dict(zip(keys, key), n_members=len(rs))
        for v in values:
            x = np.array([float(r[v]) for r in rs]); x = x[np.isfinite(x)]
            row.update({f"{v}_mean": float(x.mean()) if x.size else np.nan,
                        f"{v}_std": float(x.std(ddof=1)) if x.size > 1 else np.nan,
                        f"{v}_min": float(x.min()) if x.size else np.nan,
                        f"{v}_max": float(x.max()) if x.size else np.nan})
        rows.append(row)
    return rows


def read_members(out, pattern):
    recs = []
    for k in MEMBERS:
        for path in sorted(glob.glob(os.path.join(out, f"seed{k}", pattern))):
            split = os.path.basename(path).split("_", 1)[1][:-4]
            for r in csv.DictReader(open(path)):
                recs.append(dict(r, member=k, split=r.get("split", split)))
    return recs


def write(path, rows):
    if not rows: return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def disagreement_rank(matched, tol=0.05):
    """For each split and budget: how often disagreement has the lowest error among policies that reached the budget."""
    cells = {}
    for r in matched:
        if abs(float(r["achieved_fraction"]) - float(r["target_fraction"])) <= tol:
            cells.setdefault((r["split"], r["target_fraction"], r["member"]), {})[r["policy"]] = float(r["final_mean"])
    out = {}
    for (split, tgt, member), res in cells.items():
        c = out.setdefault((split, tgt), dict(split=split, target_fraction=tgt, members_matched=0, members_best=0, best_per_member=[]))
        best = min(res, key=res.get)
        c["best_per_member"].append(f"{member}:{best}")
        if "disagreement" in res:
            c["members_matched"] += 1; c["members_best"] += best == "disagreement"
    return [dict(c, best_per_member=" ".join(sorted(c["best_per_member"]))) for c in out.values()]


def aggregate(out, tol=0.05):
    missing = [k for k in MEMBERS for s in ("signals", "calibrate", "evaluate", "matched")
               if not os.path.exists(os.path.join(out, f"seed{k}", f"{s}.done"))]
    if missing:
        raise SystemExit(f"not aggregating: unfinished stages for members {sorted(set(missing))}")
    sq = read_members(out, "signal_quality.csv")
    for r in sq: r["split"] = r["split"] or "?"
    ev = read_members(out, "eval_*.csv")
    mt = read_members(out, "matched_*.csv")
    for r in mt: r["matched"] = abs(float(r["achieved_fraction"]) - float(r["target_fraction"])) <= tol
    mrows = summarise(mt, ["split", "target_fraction", "policy"], ["achieved_fraction", "final_mean"])
    for row in mrows:
        row["members_matched"] = sum(r["matched"] for r in mt if all(r[k] == row[k] for k in ("split", "target_fraction", "policy")))
    cal = []
    for k in MEMBERS:
        fz = json.load(open(os.path.join(out, f"seed{k}", "frozen_policy.json")))
        cal += [dict(v, member=k, policy=n, feasible_n=float(v["feasible"])) for n, v in fz["policies"].items()]
    res = {"signals": summarise(sq, ["split", "label", "signal"], ["auroc_within_step", "auroc_pooled", "spearman_within_step"]),
           "calibration": summarise(cal, ["policy"], ["param", "calib_solver_fraction", "calib_p90", "feasible_n"]),
           "eval": summarise(ev, ["split", "policy"], ["final_mean", "final_p90", "solver_fraction", "frac_cases_under_eps"]),
           "matched": mrows, "disagreement_rank": disagreement_rank(mt, tol)}
    for name, rows in res.items():
        write(os.path.join(out, f"summary_{name}.csv"), rows)
    return res


def show(res):
    pm = lambda r, v, f: f"{r[v + '_mean']:{f}} +/- {r[v + '_std']:{f}}"
    print("\n== signal quality: within-step AUROC, label=rel ==")
    for r in res["signals"]:
        if r["label"] == "rel": print(f"{r['split']:13s}{r['signal']:18s}{pm(r, 'auroc_within_step', '.3f')}")
    print("\n== frozen policies (Protocol B) ==")
    for r in res["eval"]:
        print(f"{r['split']:13s}{r['policy']:20s}err {pm(r, 'final_mean', '.2e')}   solver {pm(r, 'solver_fraction', '.2f')}")
    print("\n== equal budget (Protocol A) ==")
    for r in res["matched"]:
        print(f"{r['split']:13s}{float(r['target_fraction']):4.2f} {r['policy']:14s}err {pm(r, 'final_mean', '.2e')}"
              f"   matched {r['members_matched']}/{r['n_members']}")
    print("\n== is disagreement the best matched trigger? ==")
    for r in res["disagreement_rank"]:
        print(f"{r['split']:13s}{float(r['target_fraction']):4.2f}  best in {r['members_best']}/{r['members_matched']}   ({r['best_per_member']})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--ckpt", default="checkpoints_lib")
    p.add_argument("--backend", default="lib", choices=["lib", "own"])
    p.add_argument("--out", default=None)
    p.add_argument("--max-cases", type=int, default=None)
    p.add_argument("--iters", type=int, default=8, help="calibration bisection steps")
    p.add_argument("--match-iters", type=int, default=5)
    p.add_argument("--fractions", nargs="+", type=float, default=[0.2, 0.5])
    p.add_argument("--eps", type=float, default=None, help="override the shared target")
    p.add_argument("--force", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--members", type=int, nargs="+", default=list(MEMBERS),
                   help="run only these members (for parallel machines); combine later with --aggregate-only")
    a = p.parse_args()
    a.out = a.out or ("results/seeds_quick" if a.max_cases else "results/seeds")
    os.makedirs(a.out, exist_ok=True)
    if not a.aggregate_only:
        H.assert_no_overlap(a.data)
        cfg_path = os.path.join(a.out, "run_config.json")
        cfg = {k: getattr(a, k) for k in ("data", "ckpt", "backend", "max_cases", "iters", "match_iters", "fractions")}
        old = json.load(open(cfg_path)) if os.path.exists(cfg_path) else None
        if old and not a.force and (old["args"] != cfg or (a.eps and a.eps != old["eps"])):
            raise SystemExit(f"{a.out} was made with different settings; use --force or another --out")
        if old and not a.force:
            eps = old["eps"]
        else:
            for f in glob.glob(os.path.join(a.out, "seed*", "*.done")): os.remove(f)
            auto, per = shared_eps(a)
            eps = a.eps or auto
            json.dump(dict(args=cfg, eps=eps, half_p90_per_member=per), open(cfg_path, "w"), indent=1)
        print(f"shared target eps = {eps:.4e}")
        for k in a.members:
            run_member(k, eps, a)
        if set(a.members) != set(MEMBERS):
            return
    show(aggregate(a.out))
    print("\nsummaries written to", a.out)


if __name__ == "__main__":
    main()
