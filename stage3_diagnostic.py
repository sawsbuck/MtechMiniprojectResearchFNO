"""Stage 3A: exploratory closed-loop local-risk diagnostic (no online adaptation).

See STAGE3_DIAGNOSTIC.md for the fixed protocol. Uses calibration labels only to
choose tolerance, score grid and thresholds; all-step labels on other splits
are offline evaluation only. Never use wall timings from these labelled runs.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import baselines as B
import harness as H
import policies as P

TARGET = 0.10
BUDGET = 0.50
MIN_ACCEPT = 100
MIN_CASES = 20
QUANTILES = (0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0)
PRIMARIES = ("0", "1", "2", "3", "4", "mean")
KINDS = ("disagreement", "viscosity", "viscosity_time")
BOOTSTRAPS = 2000


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tau_json(t):
    return float(t) if np.isfinite(t) else ("inf" if t > 0 else "-inf")


def finite_tolerance(arrays):
    labels = np.concatenate([np.asarray(a).ravel() for a in arrays])
    if not labels.size or not np.isfinite(labels).all():
        raise ValueError("nonfinite or missing calibration error labels")
    return float(np.quantile(labels, 0.90)), int(labels.size)


def risk_counts(out, tolerance):
    used = np.asarray(out["solver_used"], dtype=bool)
    if used.ndim != 2 or not used.size:
        raise ValueError("expected a nonempty case-by-step solver mask")
    labels = np.asarray(out["signals"]["local_error"], dtype=float)
    if labels.shape != used.shape:
        raise ValueError("local-error and solver mask shapes differ")
    if not np.allclose(out["solver_fraction"], used.mean(axis=1)):
        raise ValueError("this diagnostic requires one-step correction without rollback")
    accepted = ~used
    # Nonfinite accepted labels are violations, never silently dropped.
    bad = (~np.isfinite(labels)) | (labels > tolerance)
    return accepted.sum(axis=1), (accepted & bad).sum(axis=1), used.sum(axis=1)


def cluster_ci(accept, bad, n_boot=BOOTSTRAPS):
    """Descriptive trajectory-cluster percentile bootstrap, not a risk guarantee."""
    if not accept.sum():
        return None, None
    rng = np.random.default_rng(20261225)
    indices = rng.integers(0, len(accept), size=(n_boot, len(accept)))
    den = accept[indices].sum(axis=1)
    num = bad[indices].sum(axis=1)
    valid = den > 0
    if not valid.any():
        return None, None
    lo, hi = np.quantile(num[valid] / den[valid], (0.025, 0.975))
    return float(lo), float(hi)


def summarize(out, tolerance, with_ci=True):
    accept, bad, used = risk_counts(out, tolerance)
    total = int(accept.sum() + used.sum())
    n_accept = int(accept.sum())
    n_bad = int(bad.sum())
    risk = n_bad / n_accept if n_accept else None
    solver_fraction = int(used.sum()) / total
    final = np.asarray(out["error"][:, -1], dtype=float)
    if not np.isfinite(final).all():
        raise ValueError("nonfinite final trajectory error")
    lo, hi = cluster_ci(accept, bad) if with_ci else (None, None)
    adequate = n_accept >= MIN_ACCEPT and int((accept > 0).sum()) >= MIN_CASES
    summary = dict(n_cases=len(accept), total_steps=total, accepted_steps=n_accept,
                   accepting_cases=int((accept > 0).sum()), bad_accepted_steps=n_bad,
                   accepted_bad_rate=risk, risk_ci_low=lo, risk_ci_high=hi,
                   solver_steps=int(used.sum()), solver_fraction=solver_fraction,
                   fallback_steps=int(np.asarray(out["fallback"]).sum()),
                   adequate_support=adequate,
                   empirical_target_met=bool(adequate and risk is not None and risk <= TARGET),
                   empirical_target_and_budget_met=bool(adequate and risk is not None and
                                                       risk <= TARGET and solver_fraction <= BUDGET),
                   final_mean=float(final.mean()), final_p90=float(np.quantile(final, .90)))
    return summary, dict(accepted=accept, bad=bad, solver=used, final_error=final)


def threshold_grid(score):
    score = np.asarray(score, float)
    finite = score[np.isfinite(score)]
    if not finite.size:
        raise ValueError("no finite calibration scores")
    return np.unique(np.r_[-np.inf, np.quantile(finite, QUANTILES), np.inf])


def select_candidate(rows):
    """Only receives calibration rows. Search all grid points, no monotonicity assumption."""
    feasible = [r for r in rows if r["empirical_target_met"]]
    if not feasible:
        return None
    # Minimize observed deployment solver fraction; break ties by lower risk,
    # then lower threshold, without consulting any evaluation data.
    return min(feasible, key=lambda r: (r["solver_fraction"], r["accepted_bad_rate"], float(r["tau"])))


def policy_for(kind, tau, data, steps, error_model):
    if kind == "disagreement":
        return P.Threshold("disagreement", float(tau), block=1)
    if kind not in KINDS:
        raise ValueError(kind)
    return P.Schedule(B.scores(kind, data.nu, steps, error_model) > float(tau))


def evaluate(ctx, data, kind, tau, error_model, tolerance, with_ci=True):
    # Only existing frozen policies are used. Their decisions use scores or
    # scheduled masks, never the evaluator's local_error labels.
    out = H.run(ctx, data, policy_for(kind, tau, data, ctx.steps, error_model), label=True)
    return summarize(out, tolerance, with_ci)


def fit_policy_grid(ctx, calib, tolerance):
    if calib.name != "calib":
        raise ValueError("threshold fitting requires the calibration split")
    base = H.run(ctx, calib, P.SurrogateOnly(), extra=("disagreement",), label=True)
    labels = base["signals"]["local_error"]
    if not np.isfinite(labels).all():
        raise ValueError("invalid calibration labels for viscosity+time fit")
    model = B.fit_error_model(labels, calib.nu)
    fitted, grid_rows = {}, []
    for kind in KINDS:
        score = (base["signals"]["disagreement"] if kind == "disagreement" else
                 B.scores(kind, calib.nu, ctx.steps, model))
        rows = []
        for tau in threshold_grid(score):
            row, _ = evaluate(ctx, calib, kind, tau, model, tolerance, with_ci=False)
            row = dict(kind=kind, tau=tau_json(tau), **row)
            rows.append(row)
            print("GRID", json.dumps({k: row[k] for k in ("kind", "tau", "solver_fraction", "accepted_bad_rate", "accepted_steps", "empirical_target_met")}), flush=True)
        grid_rows += rows
        best = select_candidate(rows)
        fitted[kind] = dict(tau=best["tau"] if best else "-inf", feasible=bool(best))
    return model, fitted, grid_rows


def legacy_specs(primary, data_dir, paths):
    specs = []
    freezes = [("legacy_shared", "results/mean/shared/frozen_policy.json"),
               ("legacy_own", "results/mean/own/frozen_policy.json")] if primary == "mean" else [
                   ("legacy_shared", f"results/seeds/seed{primary}/frozen_policy.json")]
    for protocol, path in freezes:
        fz = H.load_frozen(path, data_dir, paths, primary)
        spec = fz["policies"]["disagreement"]
        if spec["block"] != 1:
            raise ValueError("unexpected block size in frozen legacy policy")
        specs.append((protocol, "disagreement", float(spec["param"]), None, bool(spec["feasible"])))
    p = Path(f"results/audit/baselines_{primary}.json")
    legacy = json.loads(p.read_text())["settings"]
    for kind in ("viscosity", "viscosity_time"):
        specs.append(("legacy_shared", kind, float(legacy["tau"][kind]), np.asarray(legacy["error_model"]), None))
    return specs


def calibration_fingerprint(data_dir, ckpt_dir):
    return dict(calib_sha256=H.file_sha256(str(Path(data_dir) / "calib.npz")),
                checkpoint_sha256={f"fno_seed{i}.pt": H.file_sha256(str(Path(ckpt_dir) / f"fno_seed{i}.pt")) for i in range(5)})


def make_tolerance(data_dir, ckpt_dir, path):
    from lib_adapter import build_ctx
    H.assert_no_overlap(data_dir)
    calib = H.load_split("calib", data_dir)
    arrays = []
    for prim in PRIMARIES[:-1]:
        ctx, _ = build_ctx(ckpt_dir, "lib", int(prim), device="cpu")
        out = H.run(ctx, calib, P.SurrogateOnly(), label=True)
        arrays.append(out["signals"]["local_error"])
        print(f"TOLERANCE_MEMBER {prim} labels={arrays[-1].size}", flush=True)
    tolerance, labels = finite_tolerance(arrays)
    payload = dict(local_error_tolerance=tolerance, label_count=labels,
                   calibration_cases=len(calib.nu), target=TARGET, budget=BUDGET,
                   **calibration_fingerprint(data_dir, ckpt_dir))
    write_json(path, payload)
    print("TOLERANCE", json.dumps(payload), flush=True)


def csv_write(path, rows):
    if not rows:
        raise ValueError("empty diagnostic output")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_primary(primary, data_dir, ckpt_dir, tolerance_file, out_dir):
    from lib_adapter import build_ctx
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(Path(tolerance_file).read_text())
    fp = calibration_fingerprint(data_dir, ckpt_dir)
    if any(frozen.get(k) != v for k, v in fp.items()) or frozen.get("target") != TARGET or frozen.get("budget") != BUDGET:
        raise ValueError("calibration tolerance provenance mismatch")
    tolerance = float(frozen["local_error_tolerance"])
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid error tolerance")
    ctx, paths = build_ctx(ckpt_dir, "lib", primary if primary == "mean" else int(primary), device="cpu")
    calib = H.load_split("calib", data_dir)
    model, fitted, grid_rows = fit_policy_grid(ctx, calib, tolerance)
    specs = legacy_specs(primary, data_dir, paths)
    specs += [("local_frozen", kind, float(fitted[kind]["tau"]), model, fitted[kind]["feasible"]) for kind in KINDS]
    csv_write(out_dir / "calibration_grid.csv", grid_rows)
    # Persist calibration choices before evaluating any shifted trajectories.
    write_json(out_dir / "frozen_local_policy.json", dict(primary=primary, tolerance=frozen, target=TARGET,
               budget=BUDGET, min_accepted_steps=MIN_ACCEPT, min_accepting_cases=MIN_CASES,
               score_quantiles=QUANTILES, policies=fitted, viscosity_time_model=model.tolist()))
    rows, per_case = [], {}
    for split_name in ("calib",) + H.TEST_SPLITS:
        data = calib if split_name == "calib" else H.load_split(split_name, data_dir)
        for protocol, kind, tau, error_model, feasible in specs:
            row, arr = evaluate(ctx, data, kind, tau, error_model, tolerance)
            row = dict(primary=primary, split=split_name, protocol=protocol, kind=kind,
                       tau=tau_json(tau), calibration_feasible=feasible, local_error_tolerance=tolerance, **row)
            rows.append(row)
            for k, v in arr.items():
                per_case[f"{split_name}|{protocol}|{kind}|{k}"] = v
            print("RESULT", json.dumps(row, allow_nan=False), flush=True)
    csv_write(out_dir / "summary.csv", rows)
    np.savez_compressed(out_dir / "per_case.npz", **per_case)
    write_json(out_dir / "summary.json", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--ckpt", default="checkpoints_lib")
    p.add_argument("--tolerance", default="stage3-tolerance.json")
    p.add_argument("--out", default="results/stage3_diagnostic")
    p.add_argument("--primary", choices=PRIMARIES)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.prepare == bool(a.primary):
        p.error("specify exactly one of --prepare and --primary")
    import torch
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.prepare:
        make_tolerance(a.data, a.ckpt, a.tolerance)
    else:
        run_primary(a.primary, a.data, a.ckpt, a.tolerance, Path(a.out) / a.primary)


if __name__ == "__main__":
    main()
