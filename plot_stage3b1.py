"""Plot the frozen Stage 3B.1 summary (requires matplotlib)."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--directory",type=Path,default=Path("results/stage3b1"))
    a=ap.parse_args()
    rows=list(csv.DictReader((a.directory/"summary.csv").open()))
    timing=list(csv.DictReader((a.directory/"timing_bounds.csv").open()))
    cap=float(timing[1]["raw_break_even"])
    fig, axes=plt.subplots(3,4,figsize=(15,10),sharex=True,sharey=True)
    for i,regime in enumerate(("id","mild","strong")):
        for j,gen in enumerate(("fno","solver","periodic","greedy_oracle")):
            ax=axes[i,j]
            for score,color,label in (
                ("oracle","black","Perfect selection"),
                ("disagreement","#00689d","Disagreement"),
                ("residual","#d48b2a","R1"),
                ("residual_anchor","#16845c","Normalized residual"),
                ("viscosity","#a16497","Viscosity"),
                ("viscosity_time","#857971","Viscosity + time")):
                r=[r for r in rows if (r["regime"],r["generator"],r["selector"])==(regime,gen,score)]
                x=[float(q["multiplier"]) for q in r]
                y=[100*float(q["min_cost_at_target"]) if q["min_cost_at_target"] else np.nan for q in r]
                ax.plot(x,y,color=color,marker="o",ms=3,lw=1.4,ls="--" if score=="oracle" else "-",label=label)
            ax.axhline(50,color="#555",ls=":",lw=1,label="50% benchmark")
            ax.axhline(100*cap,color="#b52222",ls="-.",lw=1,label="Illustrative batch-50 ceiling")
            ax.axvline(1,color="#999",ls=":",lw=1)
            ax.set_xscale("log",base=2); ax.set_xlim(.23,8.7); ax.set_ylim(-3,103)
            ax.set_xticks([.25,.5,1,2,4,8],labels=["¼","½","1","2","4","8"])
            ax.grid(alpha=.18)
            if i==0: ax.set_title("FNO" if gen=="fno" else gen.replace("_"," ").title())
            if j==0: ax.set_ylabel({"id":"ID","mild":"Mild shift","strong":"Strong shift"}[regime]+"\nMinimum correction (%)")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.94),ncol=4,fontsize=10,frameon=False)
    fig.suptitle("Stage 3B.1 | Minimum correction for 10% accepted-step violation risk",fontsize=16,y=.98)
    fig.supxlabel("Local tolerance multiplier relative to historical ε₀  (log scale)", y=.048)
    fig.text(.5,.015,"Missing points = no supported acceptance at target; perfect selection ignores support. Hindsight fixed pools; timing ceiling is modeled, not measured.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.89))
    fig.savefig(a.directory/"feasibility_map.png",dpi=120)
    plt.close(fig)
if __name__=="__main__":
    main()
