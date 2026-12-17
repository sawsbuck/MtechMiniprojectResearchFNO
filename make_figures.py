"""Figures and tables from results/. Skips any figure whose input files are missing.  python make_figures.py"""
import csv, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"; OUT = os.path.join(R, "figures")
os.makedirs(OUT, exist_ok=True)
# Okabe-Ito colour-blind-safe palette
COL = {"disagreement": "#0072B2", "residual": "#D55E00", "residual_r2": "#E69F00", "residual_excess": "#CC79A7",
       "base_steepness": "#009E73", "base_inv_nu": "#999999", "base_early_step": "#56B4E9",
       "surrogate_only": "#666666", "solver_only": "#000000", "ensemble_mean_only": "#56B4E9",
       "fixed": "#999999", "residual_p": "#D55E00", "r2": "#E69F00", "r3": "#CC79A7", "disagreement_p": "#0072B2",
       "steepness": "#009E73", "combined": "#CC79A7", "anchor": "#8C564B"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
SPLITS = ["test_id", "shift_mild", "shift_strong"]


def read(path):
    if not os.path.exists(path): return None
    return list(csv.DictReader(open(path)))


def f(x):
    try: return float(x)
    except (TypeError, ValueError): return float("nan")


def fig_signal_quality():
    rows = read(f"{R}/signal_quality.csv")
    if not rows: return
    sigs = ["disagreement", "residual", "residual_r2", "residual_excess", "base_steepness", "base_inv_nu"]
    names = {"disagreement": "ensemble disagreement", "residual": "residual R1", "residual_r2": "R2 (floor-normalised)",
             "residual_excess": "R3 (excess)", "base_steepness": "baseline: steepness", "base_inv_nu": "baseline: 1/viscosity"}
    splits = ["calib", "test_id", "shift_mild", "shift_strong"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    w = 0.13
    for i, s in enumerate(sigs):
        v, lo, hi = [], [], []
        for sp in splits:
            r = next((r for r in rows if r["split"] == sp and r["label"] == "rel" and r["signal"] == s), None)
            a = f(r["auroc_within_step"]); v.append(a); lo.append(a - f(r["within_lo"])); hi.append(f(r["within_hi"]) - a)
        ax.bar(np.arange(len(splits)) + (i - 2.5) * w, v, w, yerr=[lo, hi], color=COL[s], label=names[s], capsize=1.5,
               error_kw={"lw": 0.8})
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set_xticks(range(len(splits))); ax.set_xticklabels(splits); ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("within-step AUROC, worst-10% steps"); ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    ax.set_title("Which signal flags the worst surrogate steps? (95% bootstrap CI)")
    fig.tight_layout(); fig.savefig(f"{OUT}/signal_quality.png"); plt.close(fig)


def fig_tradeoff():
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), sharey=True)
    ok = False; seen = {}
    eps = json.load(open(f"{R}/frozen_policy.json"))["eps"] if os.path.exists(f"{R}/frozen_policy.json") else None
    for ax, sp in zip(axes, SPLITS):
        rows = read(f"{R}/eval_{sp}.csv")
        if not rows: continue
        ok = True
        for r in rows:
            p = r["policy"]
            h = ax.scatter(f(r["solver_fraction"]), max(f(r["final_mean"]), 3e-8), color=COL.get(p, "#333"), s=40, zorder=3,
                           edgecolor="white", linewidth=0.5)
            seen.setdefault(p, h)
        if eps: ax.axhline(eps, color="k", lw=0.7, ls="--")
        ax.set_yscale("log"); ax.set_title(sp); ax.set_xlabel("solver fraction"); ax.set_xlim(-0.05, 1.08)
    if not ok: plt.close(fig); return
    axes[0].set_ylabel("final-time relative error")
    fig.legend(seen.values(), [k.replace("_only", "") for k in seen], loc="lower center", ncol=6, fontsize=7.5, frameon=False)
    fig.suptitle("Frozen policies: error against solver use (dashed = target; solver-only and fixed sit at the 3e-8 reference-rounding floor)", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(f"{OUT}/tradeoff.png"); plt.close(fig)


def fig_error_over_time():
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), sharey=True)
    ok = False; handles = {}
    for ax, sp in zip(axes, SPLITS):
        p = f"{R}/percase_{sp}.npz"
        if not os.path.exists(p): continue
        ok = True
        d = np.load(p)
        for k in d.files:
            if k == "solver_only": continue
            h, = ax.plot(np.arange(1, d[k].shape[1] + 1), d[k].mean(0), color=COL.get(k, "#333"), lw=1.4)
            handles.setdefault(k, h)
        ax.set_yscale("log"); ax.set_title(sp); ax.set_xlabel("rollout step")
    if not ok: plt.close(fig); return
    axes[0].set_ylabel("mean relative error")
    fig.legend(handles.values(), [k.replace("_only", "") for k in handles], loc="lower center", ncol=6, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{OUT}/error_over_time.png"); plt.close(fig)


def fig_matched():
    targets = sorted({f(r["target_fraction"]) for sp in SPLITS for r in (read(f"{R}/matched_{sp}.csv") or [])})
    if not targets: return
    fig, axes = plt.subplots(len(targets), 3, figsize=(11, 3.6 * len(targets)), sharey=True, squeeze=False)
    for i, tgt in enumerate(targets):
        for j, sp in enumerate(SPLITS):
            ax = axes[i][j]
            rows = [r for r in (read(f"{R}/matched_{sp}.csv") or []) if f(r["target_fraction"]) == tgt]
            if not rows: ax.axis("off"); continue
            x = np.arange(len(rows)); v = [f(r["final_mean"]) for r in rows]
            lo = [f(r["final_mean"]) - f(r["ci_lo"]) for r in rows]; hi = [f(r["ci_hi"]) - f(r["final_mean"]) for r in rows]
            bars = ax.bar(x, v, yerr=[lo, hi], color=[COL.get(r["policy"], "#333") for r in rows], capsize=2)
            for bar, r in zip(bars, rows):                       # hatch policies that could not reach the target budget
                if abs(f(r["achieved_fraction"]) - tgt) > 0.05: bar.set_hatch("//"); bar.set_alpha(0.55)
            ax.set_xticks(x); ax.set_xticklabels([f"{r['policy']} ({f(r['achieved_fraction']):.2f})" for r in rows], fontsize=6.5, rotation=45, ha="right")
            ax.set_yscale("log"); ax.set_title(f"{sp}, budget {tgt:.1f}")
            if j == 0: ax.set_ylabel("final-time relative error")
    fig.suptitle("Equal solver budget (achieved fraction in brackets; hatched = could not reach the budget, not comparable)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{OUT}/matched.png"); plt.close(fig)


def fig_timing():
    rows = read(f"{R}/timing.csv")
    if not rows: return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, b in zip(axes, sorted({r["batch"] for r in rows}, key=int)):
        rs = [r for r in rows if r["batch"] == b]
        ax.bar(range(len(rs)), [1e3 * f(r["wall_s_per_case"]) for r in rs], color=[COL.get(r["policy"], "#333") for r in rs])
        ax.set_xticks(range(len(rs))); ax.set_xticklabels([r["policy"].replace("_only", "") for r in rs], rotation=45, ha="right", fontsize=7)
        ax.set_title(f"batch of {b} case(s)"); ax.set_ylabel("ms per case (20 steps)")
    fig.tight_layout(); fig.savefig(f"{OUT}/timing.png"); plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_signal_quality, fig_tradeoff, fig_error_over_time, fig_matched, fig_timing):
        fn()
    print("figures:", sorted(os.listdir(OUT)))
