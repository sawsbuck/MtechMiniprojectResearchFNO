"""E2: how well does each signal flag bad steps? Evaluated on the states a surrogate-only rollout actually visits.
Two labels: 'abs' = local error above the 90th percentile of calib local errors (fixed across splits), and
'rel' = above the 90th percentile of the split's OWN local errors (ranking the worst steps within the split; needed under
shift, where almost every step exceeds the calib threshold). Within-step AUROC is pair-weighted (steps with few bad
examples count less) and all AUROCs carry case-level bootstrap CIs. Trivial baselines (viscosity, step index, state
steepness) show whether a signal beats a free predictor.  python signal_quality.py"""
import argparse, csv, os
import numpy as np
from scipy import stats as st
import harness as H, policies as P
from stats import auroc

SIGNALS = ("residual", "residual_r2", "residual_excess", "disagreement")
BASELINES = ("base_inv_nu", "base_early_step", "base_steepness")


def steepness(u):
    n = u.shape[-1]
    k = 2j * np.pi * np.arange(n // 2 + 1)
    return np.abs(np.fft.irfft(k * np.fft.rfft(u), n)).max(-1)


def collect(ctx, data):
    out = H.run(ctx, data, P.SurrogateOnly(), extra=SIGNALS, label=True)
    sig = out["signals"]
    B, T = sig["local_error"].shape
    rec = dict(step=np.tile(np.arange(T), (B, 1)).ravel(), case=np.repeat(np.arange(B), T), T=T,
               **{k: v.ravel() for k, v in sig.items()})
    rec["base_inv_nu"] = np.repeat(1.0 / data.nu, T)
    rec["base_early_step"] = -rec["step"].astype(float)
    rec["base_steepness"] = steepness(out["traj"][:, :-1]).ravel()
    return rec


def within_step_auroc(score, label, step):
    num = den = 0.0
    for s in np.unique(step):
        m = step == s
        a = auroc(score[m], label[m])
        if np.isfinite(a):
            w = label[m].sum() * (~label[m]).sum()
            num += w * a; den += w
    return num / den if den else float("nan")


def spearman(a, b):
    return float(st.spearmanr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else float("nan")


def within_step_spearman(score, err, step):
    v = [spearman(score[step == s], err[step == s]) for s in np.unique(step)]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def boot(fn, rec, label, name, n_boot=100, seed=0):
    rng = np.random.default_rng(seed)
    T = rec["T"]; B = rec["case"].max() + 1
    vals = []
    for _ in range(n_boot):
        cs = rng.integers(0, B, B)
        idx = (cs[:, None] * T + np.arange(T)).ravel()
        v = fn(rec[name][idx], label[idx], rec["step"][idx])
        if np.isfinite(v): vals.append(v)
    return (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if len(vals) > 10 else (np.nan, np.nan)


def table(split, rec, thr_abs):
    rows = []
    for lab_name, thr in (("abs", thr_abs), ("rel", float(np.quantile(rec["local_error"], 0.9)))):
        label = rec["local_error"] > thr
        for name in SIGNALS + BASELINES:
            pooled = lambda s, l, st_: auroc(s, l)
            p = auroc(rec[name], label); w = within_step_auroc(rec[name], label, rec["step"])
            plo, phi = boot(pooled, rec, label, name); wlo, whi = boot(within_step_auroc, rec, label, name)
            rows.append(dict(split=split, label=lab_name, signal=name, bad_rate=float(label.mean()),
                             auroc_pooled=p, pooled_lo=plo, pooled_hi=phi,
                             auroc_within_step=w, within_lo=wlo, within_hi=whi,
                             spearman_pooled=spearman(rec[name], rec["local_error"]),
                             spearman_within_step=within_step_spearman(rec[name], rec["local_error"], rec["step"])))
    return rows


def show(rows):
    f = lambda x: "  nan" if not np.isfinite(x) else f"{x:5.2f}"
    print(f"{'split':13s}{'label':6s}{'signal':17s}{'bad%':>6s}  {'AUROC pooled [95% CI]':26s}{'AUROC within-step [95% CI]':30s}{'Spearman pooled/within':>24s}")
    for r in rows:
        print(f"{r['split']:13s}{r['label']:6s}{r['signal']:17s}{100*r['bad_rate']:6.1f}  "
              f"{f(r['auroc_pooled'])} [{f(r['pooled_lo'])},{f(r['pooled_hi'])}]      "
              f"{f(r['auroc_within_step'])} [{f(r['within_lo'])},{f(r['within_hi'])}]          "
              f"{f(r['spearman_pooled'])} / {f(r['spearman_within_step'])}")


def main():
    from lib_adapter import add_common_args, ctx_from_args
    p = add_common_args(argparse.ArgumentParser())
    p.add_argument("--splits", nargs="+", default=["calib", "test_id", "shift_mild", "shift_strong"])
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ctx, _ = ctx_from_args(a)
    calib = H.load_split("calib", a.data, a.max_cases)
    rec_c = collect(ctx.with_floor(H.make_floor(calib)), calib)
    thr = float(np.quantile(rec_c["local_error"], 0.9))
    print(f"abs bad-step threshold (calib 90th percentile of local error): {thr:.3e}")
    rows = []
    for name in a.splits:
        d = calib if name == "calib" else H.load_split(name, a.data, a.max_cases)
        rec = rec_c if name == "calib" else collect(ctx.with_floor(H.make_floor(d)), d)
        rows += table(name, rec, thr)
    path = os.path.join(a.out, "signal_quality.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    show(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
