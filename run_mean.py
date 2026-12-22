"""Phase 0 step 2: the ensemble mean as a first-class candidate predictor, run through the same pipeline as the members.

  python run_mean.py --max-cases 20 --iters 4     # quick pass, written to results/mean_quick
  python run_mean.py                              # full run, written to results/mean

Two targets, because a threshold only means something if the target is not already met without the solver:
  shared/  eps = the target used for the five members (results/seeds/run_config.json), directly comparable
  own/     eps = half of the mean's OWN surrogate-only calib p90 (the rule each member target came from)
Signal quality and equal-budget matching do not depend on eps and are run once (under shared/).
Finished stages are skipped on re-run; --force redoes them."""
import argparse, csv, json, os
import numpy as np
import harness as H, policies as P
from run_seeds import stage


def own_eps(a):
    from lib_adapter import build_ctx
    ctx = build_ctx(a.ckpt, a.backend, "mean")[0]
    e = H.run(ctx, H.load_split("calib", a.data, a.max_cases), P.SurrogateOnly())["error"][:, -1]
    return float(0.5 * np.quantile(e, 0.9))


def compare(out, seeds):
    """Mean-as-predictor next to the member average (results/seeds), same policy / split / target."""
    rd = lambda p: list(csv.DictReader(open(p)))
    mem = {(r["split"], r["policy"]): r for r in rd(f"{seeds}/summary_eval.csv")}
    rows = []
    for split in H.TEST_SPLITS:
        for r in rd(f"{out}/shared/eval_{split}.csv"):
            m = mem.get((split, r["policy"]))
            if m is None: continue
            rows.append(dict(protocol="frozen", split=split, budget="", policy=r["policy"],
                             mean_error=float(r["final_mean"]), mean_solver_fraction=float(r["solver_fraction"]),
                             member_error=float(m["final_mean_mean"]), member_solver_fraction=float(m["solver_fraction_mean"])))
    mm = {(r["split"], float(r["target_fraction"]), r["policy"]): r for r in rd(f"{seeds}/summary_matched.csv")}
    for split in H.TEST_SPLITS:
        for r in rd(f"{out}/shared/matched_{split}.csv"):
            m = mm[(split, float(r["target_fraction"]), r["policy"])]
            rows.append(dict(protocol="matched", split=split, budget=float(r["target_fraction"]), policy=r["policy"],
                             mean_error=float(r["final_mean"]), mean_solver_fraction=float(r["achieved_fraction"]),
                             member_error=float(m["final_mean_mean"]), member_solver_fraction=float(m["achieved_fraction_mean"])))
    with open(f"{out}/compare_mean_vs_members.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--ckpt", default="checkpoints_lib")
    p.add_argument("--backend", default="lib", choices=["lib", "own"])
    p.add_argument("--seeds", default="results/seeds", help="finished five-member run (source of the shared target)")
    p.add_argument("--out", default=None)
    p.add_argument("--max-cases", type=int, default=None)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--match-iters", type=int, default=5)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    a.out = a.out or ("results/mean_quick" if a.max_cases else "results/mean")
    H.assert_no_overlap(a.data)
    shared = json.load(open(f"{a.seeds}/run_config.json"))["eps"]
    targets = dict(shared=shared, own=own_eps(a))
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(max_cases=a.max_cases, iters=a.iters, match_iters=a.match_iters, eps=targets),
              open(f"{a.out}/run_config.json", "w"), indent=1)
    for name, eps in targets.items():
        d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True)
        print(f"== target {name}: eps = {eps:.4e}")
        pol = os.path.join(d, "frozen_policy.json")
        com = ["--primary", "mean", "--data", a.data, "--ckpt", a.ckpt, "--backend", a.backend, "--out", d]
        if a.max_cases: com += ["--max-cases", str(a.max_cases)]
        stage(f"{d}/calibrate.done", ["calibrate.py", "--eps", repr(eps), "--iters", str(a.iters)] + com, a.force)
        stage(f"{d}/evaluate.done", ["evaluate.py", "--policy", pol, "--no-mean-baseline"] + com, a.force)
        if name == "shared":
            stage(f"{d}/signals.done", ["signal_quality.py"] + com, a.force)
            stage(f"{d}/matched.done", ["matched.py", "--policy", pol, "--iters", str(a.match_iters),
                                        "--fractions", "0.2", "0.5"] + com, a.force)
    compare(a.out, a.seeds)
    print("comparison written to", f"{a.out}/compare_mean_vs_members.csv")


if __name__ == "__main__":
    main()
