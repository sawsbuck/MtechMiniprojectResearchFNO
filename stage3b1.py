"""Stage 3B.1: deterministic fixed-pool tolerance/cost reanalysis (NumPy only)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import zipfile
import numpy as np

SOURCE = "d28388b9d60dfce6c550b661fe9090912b7fd233"
ARCHIVES = {
    "id": "71bd4a50e471fcdd268be65cfc33d6c7cb6334cad473077a1cecc8da145a5ff9",
    "mild": "2a7625e9437bd2d15b09e98d1ee12dd305c28defca264983cbe63d605aabd0c1",
    "strong": "564908158f606be80b0f1c82d18962f231f5b70ff950d2cc71ab1a23eb69683b",
}
SEEDS = dict(id=2026123101, mild=2026123102, strong=2026123103)
GENERATORS = ("fno", "solver", "periodic", "greedy_oracle")
SCORES = ("disagreement", "residual", "residual_anchor", "viscosity", "viscosity_time")
MULTIPLIERS = (.25, .5, .75, 1., 1.25, 1.5, 2., 3., 4., 8.)
BUDGETS = tuple(range(0, 100, 5))
N_CASES, STEPS, BOOT = 200, 20, 500
ALPHA = .1
MIN_ACCEPT, MIN_CASES = 100, 20


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    with Path(path).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def oracle_minimum(n, bad, forced):
    """Optimistic number of required corrections, or None (no acceptance)."""
    assert 0 <= forced <= bad <= n
    k = max(forced, 0, (10*bad-n+8)//9)
    return k if k < n else None


def oracle_at(n, bad, forced, k):
    if k < forced or k >= n:
        return None
    return max(0, bad-k)/(n-k)


def violation(error, invalid, epsilon):
    return invalid | ~np.isfinite(error) | (error > epsilon)


def exact_points(score, bad, invalid, min_accept=MIN_ACCEPT, min_cases=MIN_CASES):
    """Each tied finite score group is indivisible; unsupported points omitted."""
    n, t = bad.shape
    x = score.ravel()
    valid = np.flatnonzero(np.isfinite(x) & ~invalid.ravel())
    order = valid[np.argsort(x[valid], kind="stable")]
    if len(order) == 0:
        return np.array([], int), np.array([], int)
    x = x[order]
    end = np.r_[np.flatnonzero(x[1:] != x[:-1]), len(x)-1]
    accepted = end+1
    bad_accepted = np.cumsum(bad.ravel()[order])[end]
    # First appearance of each original trajectory in the sorted candidate list.
    first = np.full(n, len(order), dtype=int)
    np.minimum.at(first, order//t, np.arange(len(order)))
    cases = np.searchsorted(np.sort(first), end, side="right")
    keep = (accepted >= min_accept) & (cases >= min_cases)
    return accepted[keep], bad_accepted[keep]


def score_summary(n, bad_total, accepted, bad_accepted, budgets=BUDGETS):
    cost = n-accepted
    risk = bad_accepted/accepted
    assert np.all(risk + 1e-12 >= np.maximum(0, bad_total-cost)/accepted)
    target = 10*bad_accepted <= accepted
    minimum = int(cost[target].min()) if target.any() else None
    best = {}
    for b in budgets:
        keep = cost <= (b*n)//100
        best[b] = float(risk[keep].min()) if keep.any() else None
    return minimum, best


def check_equal(actual, expected, what):
    if actual is None or expected is None:
        if actual is not expected:
            raise ValueError(f"{what}: {actual} != {expected}")
    elif not np.isclose(actual, expected, atol=1e-12, rtol=0):
        raise ValueError(f"{what}: {actual} != {expected}")


def verify_reference(root, manifest, frozen, regime, seen):
    assert manifest["commit"] == SOURCE and manifest["regime"] == regime
    assert manifest["cases"] == N_CASES and manifest["steps"] == STEPS
    assert manifest["bootstrap"] == BOOT and manifest["dt"] == .05
    assert manifest["viscosity_seed"][2] == SEEDS[regime]
    for k in ("calib_sha256", "checkpoint_sha256"):
        assert manifest[k] == frozen[k]
    path = root/"fresh_reference.npz"
    assert sha(path) == manifest["reference_sha256"]
    with np.load(path, allow_pickle=False) as a:
        assert a["u"].shape == (N_CASES, STEPS+1, 256)
        assert a["nu"].shape == (N_CASES,)
        hashes = sorted(hashlib.sha256(np.asarray(row,dtype="<f4").tobytes()).hexdigest()
                        for row in a["u"][:,0])
    assert hashes == manifest["initial_sha256"]
    assert len(set(hashes)) == N_CASES and not seen.intersection(hashes)
    seen.update(hashes)


def pool_read(path):
    with np.load(path, allow_pickle=False) as a:
        p = {k: a[k] for k in a.files}
    assert set(p) == {"error", "invalid", "actions", "trajectory_error", *SCORES}
    assert all(v.shape == (N_CASES, STEPS) for v in p.values())
    assert p["invalid"].dtype == bool and p["actions"].dtype == bool
    assert np.all(p["error"][np.isfinite(p["error"])] >= 0)
    return p


def timing_rows(csv_path, info_path):
    rows = list(csv.DictReader(Path(csv_path).open()))
    by = {(int(r["batch"]),r["policy"]):r for r in rows}
    out = []
    for batch in (1,50):
        s = float(by[batch,"solver_only"]["wall_s_per_case"])
        p = float(by[batch,"ensemble_mean_only"]["wall_s_per_case"])
        out.append(dict(source="audit_wall_standalone",batch=batch,predictor="ensemble_mean",
                        solver_cost=s,predictor_indicator_cost=p,raw_break_even=1-p/s))
    c = json_read(info_path)["components_s_per_case"]
    s = c["solver_interval"]
    for pred, cost in (("ensemble_mean_no_extra_indicator",c["five_member_forward"]),
                       ("single_forward_plus_R1",c["one_member_forward"]+c["residual_R1"])):
        out.append(dict(source="audit_component",batch="not recorded per component",
                        predictor=pred,solver_cost=s,predictor_indicator_cost=cost,raw_break_even=1-cost/s))
    return out


def run(archives, frozen_path, timing_path, info_path, out):
    out.mkdir(parents=True, exist_ok=True)
    frozen = json_read(frozen_path)
    eps0 = frozen["local_error_tolerance"]
    assert eps0 == .0011859748975344873 and frozen["target"] == ALPHA and frozen["budget"] == .5
    timing = timing_rows(timing_path, info_path)
    ceiling = timing[1]["raw_break_even"]
    summary, grid, prevalence = [], [], []
    seen = set()
    checks = 0
    n=N_CASES*STEPS
    for regime, digest in ARCHIVES.items():
        zpath = archives/f"{regime}.zip"
        if sha(zpath) != digest:
            raise ValueError(f"archive digest mismatch: {regime}")
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(zpath) as z:
            root = Path(tmp)/"results"/"stage3_feasibility"/regime
            # Only read the expected fixed archive member paths.
            wanted = ["manifest.json","summary.json","fresh_reference.npz",
                      *[f"pool_{g}.npz" for g in GENERATORS]]
            root.mkdir(parents=True)
            for name in wanted:
                (root/name).write_bytes(z.read(f"results/stage3_feasibility/{regime}/{name}"))
            verify_reference(root,json_read(root/"manifest.json"),frozen,regime,seen)
            archived = {r["generator"]:r for r in json_read(root/"summary.json")}
            assert set(archived)==set(GENERATORS)
            rng = np.random.default_rng(SEEDS[regime]+100)
            weights = np.array([np.bincount(rng.integers(0,N_CASES,N_CASES),minlength=N_CASES)
                                for _ in range(BOOT)])
            for generator in GENERATORS:
                p=pool_read(root/f"pool_{generator}.npz")
                old=archived[generator]
                invalid = p["invalid"]
                forced=int(invalid.sum())
                assert forced == old["invalid_candidates"]
                assert np.isclose(p["actions"].mean(),old["generator_solver_fraction"])
                for m in MULTIPLIERS:
                    eps = eps0*m
                    bad=violation(p["error"],invalid,eps)
                    total=int(bad.sum())
                    oracle=oracle_minimum(n,total,forced)
                    oracle_bests={b:oracle_at(n,total,forced,b*n//100) for b in BUDGETS}
                    draws=weights@bad.sum(1)
                    force_draw=weights@invalid.sum(1)
                    mins=[oracle_minimum(n,int(x),int(y)) for x,y in zip(draws,force_draw)]
                    finite=np.array([x/n for x in mins if x is not None])
                    lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else (None,None)
                    plo,phi=np.quantile(draws/n,[.025,.975])
                    feasible=np.mean([v is not None and v<=n//2 for v in mins])
                    row=dict(regime=regime,generator=generator,multiplier=m,epsilon=eps,
                             bad_count=total,prevalence=total/n,prevalence_ci_low=plo,
                             prevalence_ci_high=phi,oracle_cost=None if oracle is None else oracle/n,
                             oracle_cost_ci_low=lo,oracle_cost_ci_high=hi,
                             oracle_cost_finite_boot=len(finite),oracle_joint_boot_fraction=feasible)
                    prevalence.append(row)
                    selectors=[("oracle",oracle,oracle_bests)]
                    for score in SCORES:
                        a, ba = exact_points(p[score],bad,invalid)
                        minimum,best=score_summary(n,total,a,ba)
                        selectors.append((score,minimum,best))
                    if m==1:
                        check_equal(total/n,old["bad_prevalence"],f"{regime}/{generator}/prevalence")
                    for score,minimum,best in selectors:
                        cost=None if minimum is None else minimum/n
                        if m==1:
                            prior=old["oracle"] if score=="oracle" else old["scores"][score]
                            check_equal(cost,prior["min_cost_at_target"],f"{regime}/{generator}/{score}/minimum")
                            check_equal(best[50],prior["best_risk_at_budget"],f"{regime}/{generator}/{score}/risk")
                            assert (cost is not None and cost<=.5)==prior["joint_feasible"]
                            checks+=1
                        summary.append(dict(regime=regime,generator=generator,multiplier=m,epsilon=eps,
                                            selector=score,prevalence=total/n,min_cost_at_target=cost,
                                            best_risk_at_50=best[50],joint_10_50=cost is not None and cost<=.5,
                                            gap_to_oracle=None if cost is None or oracle is None else cost-oracle/n,
                                            illustrative_batch50_window=cost is not None and cost<ceiling))
                        for b,risk in best.items():
                            grid.append(dict(regime=regime,generator=generator,multiplier=m,epsilon=eps,
                                             selector=score,budget=b/100,best_risk=risk,
                                             joint_feasible=risk is not None and risk<=ALPHA))
    assert len(seen)==600 and checks==72
    write_csv(out/"summary.csv",summary)
    write_csv(out/"budget_grid.csv",grid)
    write_csv(out/"prevalence.csv",prevalence)
    write_csv(out/"timing_bounds.csv",timing)
    provenance=dict(source_commit=SOURCE,source_run=52919453682,archives=ARCHIVES,
                    protocol="94d0ef6994038f7bfdbd0610c018411463c83405",verified_anchor_selector_points=checks,
                    unique_ic_hashes=len(seen),summary_rows=len(summary),grid_rows=len(grid),
                    python=platform.python_version(),numpy=np.__version__,frozen_tolerance=eps0,
                    timing_sha256=sha(timing_path),timing_info_sha256=sha(info_path),
                    frozen_config_sha256=sha(frozen_path))
    (out/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(json.dumps(provenance,indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archives",type=Path,required=True,help="directory with id.zip, mild.zip, strong.zip")
    ap.add_argument("--frozen",type=Path,default=Path("research/experiments/stage3b0-tolerance.json"))
    ap.add_argument("--timing",type=Path,default=Path("results/audit/timing.csv"))
    ap.add_argument("--timing-info",type=Path,default=Path("results/audit/timing_info.json"))
    ap.add_argument("--out",type=Path,default=Path("results/stage3b1"))
    a=ap.parse_args()
    run(a.archives,a.frozen,a.timing,a.timing_info,a.out)


if __name__=="__main__":
    main()
