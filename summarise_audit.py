"""Equal-budget comparison: new baselines (results/audit) next to the stored disagreement and fixed-interval runs.
Writes results/audit/summary_vs_disagreement.csv.  python summarise_audit.py"""
import csv
import numpy as np
from stats import paired_wilcoxon

BASE = ("viscosity", "viscosity_time", "random")
rows = []
for split in ("test_id", "shift_mild", "shift_strong"):
    for budget in (0.2, 0.5):
        for group, prims in (("members", "01234"), ("mean", ["mean"])):
            vals, wins = {}, {k: 0 for k in BASE + ("fixed",)}
            sig = dict(wins)
            for p in prims:
                stored = "results/mean/shared" if p == "mean" else f"results/seeds/seed{p}"
                old = np.load(f"{stored}/matched_percase_{split}.npz")
                new = np.load(f"results/audit/baselines_percase_{p}.npz")
                d = old[f"disagreement@{budget}"]
                vals.setdefault("disagreement", []).append(d.mean())
                for k in wins:
                    e = old[f"fixed@{budget}"] if k == "fixed" else new[f"matched|{split}|{budget}|{k}"]
                    vals.setdefault(k, []).append(e.mean())
                    lower = d.mean() < e.mean()
                    wins[k] += bool(lower)
                    sig[k] += bool(lower and paired_wilcoxon(d, e) < 0.05)
            for k, v in vals.items():
                rows.append(dict(split=split, budget=budget, primary=group, policy=k, final_mean=float(np.mean(v)),
                                 disagreement_lower=wins.get(k, ""), disagreement_lower_p05=sig.get(k, ""),
                                 n=len(prims)))
with open("results/audit/summary_vs_disagreement.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
if __name__ == "__main__":
    for r in rows:
        print(f"{r['split']:13s}{r['budget']} {r['primary']:8s}{r['policy']:15s}{r['final_mean']:.2e}  "
              f"dis lower {r['disagreement_lower']}/{r['n']} sig {r['disagreement_lower_p05']}")
