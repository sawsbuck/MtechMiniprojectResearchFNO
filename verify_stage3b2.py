"""Independent audit of Stage 3B.2 downloaded archives (no model execution)."""
import argparse,csv,hashlib,json
from pathlib import Path
import zipfile
import io
import numpy as np
from scipy.stats import spearmanr

REGIMES=("id","mild","strong")
SEEDS=dict(id=2026123201,mild=2026123202,strong=2026123203)
SOURCE="4b867f4a6aac1fbceea3137e3b208653a2b0166e"
EPS0=.0011859748975344873
N,T,BOOT=100,20,1000

def eq(a,b,what):
    if a is None or b is None:
        assert a is b,what
    else:
        assert np.allclose(a,b,rtol=1e-10,atol=1e-12,equal_nan=True),what

def load_npz(data):
    with np.load(io.BytesIO(data),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def sha(data):return hashlib.sha256(data).hexdigest()
def ic_hash(row):return sha(np.asarray(row,dtype="<f4").tobytes())

def verify(archives,out,expected_sha=None):
    seen=set(); prior=None;calibration=None;fingerprints=None
    counts=dict(regimes=0,raw_policy_runs=0,policy_summaries=0,paired_comparisons=0,
                counterfactual_branches=0,timing_repeats=0,timing_summaries=0)
    summaries={};warnings=[]
    for regime in REGIMES:
        path=archives/f"{regime}.zip"
        digest=sha(path.read_bytes())
        if expected_sha is not None: assert digest==expected_sha[regime],f"archive digest {regime}"
        with zipfile.ZipFile(path) as z:
            pref=f"results/stage3b2/{regime}/"
            read=lambda name:z.read(pref+name)
            j=lambda name:json.loads(read(name))
            m=j("manifest.json")
            assert m["regime"]==regime and m["seed"]==SEEDS[regime] and m["commit"]==SOURCE
            assert m["n"]==N and m["steps"]==T and m["eps0"]==EPS0
            assert m["protocol"]=="55c9dde578fa17aa58628d7c9401c550c273ce36"
            refbytes=read("reference.npz");calbytes=read("calibration.npz")
            assert sha(refbytes)==m["reference_sha256"] and sha(calbytes)==m["calibration_file_sha256"]
            prev=z.read("research/experiments/stage3b2-prior-ics.json")
            assert sha(prev)==m["prior_hash_file_sha256"]
            prior_now={s for values in json.loads(prev).values() for s in values}
            assert len(prior_now)==600
            if prior is None: prior=prior_now
            else: assert prior==prior_now
            fp=(m["calib_sha256"],m["checkpoint_sha256"])
            if fingerprints is None:fingerprints=fp
            else:assert fp==fingerprints
            ref=load_npz(refbytes);cal=load_npz(calbytes);raw=load_npz(read("per_case.npz"))
            assert ref["u"].shape==(N,T+1,256)
            assert np.isfinite(ref["u"]).all()
            h=[ic_hash(x) for x in ref["u"][:,0]]
            assert h==m["hashes"] and len(set(h))==N and not seen.intersection(h) and not prior.intersection(h)
            seen.update(h)
            if calibration is None:calibration=cal
            else:
                for k in calibration:
                    if not np.allclose(calibration[k],cal[k],rtol=1e-5,atol=1e-8):
                        warnings.append(f"{regime}: calibration arrays differ at {k} across runners")
            for name in ("disagreement","residual_anchor","local_label"):
                for t in range(T):
                    for r in range(1,T-t):
                        eq(cal["threshold_"+name][t,r],np.quantile(cal["sorted_"+name][:,t],1-r/(T-t)),
                           f"calibration quantiles {regime}/{name}/{t}/{r}")
            accuracy=j("accuracy.json");paired=j("paired.json");counter=j("counter.json")
            timings=j("timing.json");repeats=list(csv.DictReader(io.StringIO(read("timing_repeats.csv").decode())))
            assert len(accuracy)==28 and len(paired)==14 and len(timings)==20 and len(repeats)==60
            rng=np.random.default_rng(SEEDS[regime]+100)
            idx=rng.integers(0,N,size=(BOOT,N)) # matches sequential rng.integers calls
            by={}
            for r in accuracy:
                kind,k,seed=r["policy"],r["k"],r["seed"]
                key=f"{kind}_{k}"+(f"_seed{seed}" if seed is not None else "")
                metric={a.split("__metric_",1)[1]:b for a,b in raw.items() if a.startswith(key+"__metric_")}
                assert metric and all(np.isfinite(x).all() for x in metric.values())
                if kind=="random" and seed is None:
                    for name,x in metric.items():
                        eq(x,np.mean([raw[f"random_{k}_seed{s}__metric_{name}"] for s in range(5)],0),key+"/"+name)
                else:
                    action=raw[key+"__action"]; fallback=raw[key+"__fallback"];pred=raw[key+"__predicted"]
                    evald=raw[key+"__evaluated"];local=raw[key+"__local"];decision=raw[key+"__decision_solver"]
                    assert action.shape==(N,T) and action.dtype==bool
                    assert np.all(evald) and np.all(~fallback|action) and np.all(~decision|evald)
                    if not fallback.any(): assert np.all(action.sum(1)==k),f"quota {regime}/{key}"
                    eq(metric["used"],action.sum(1),key+" used")
                    eq(metric["accept"],(~action).sum(1),key+" accepted")
                    eq(metric["predicted"],pred.sum(1),key+" predicted")
                    eq(metric["fallback"],fallback.sum(1),key+" fallback")
                    eq(metric["actual_solver"],evald.sum(1),key+" actual solve")
                    eq(metric["offline_solver_extra"],(evald&~(action|decision)).sum(1),key+" offline solve")
                    eq(metric["decision_solver_extra"],(decision&~action).sum(1),key+" decision solve")
                    bad=np.stack([((~action)&(~np.isfinite(local)|(local>m*EPS0))).sum(1) for m in (1,2,3)],axis=1)
                    eq(metric["bad"],bad,key+" bad")
                    if kind!="local_label": assert not decision.any()
                    counts["raw_policy_runs"]+=1
                assert np.all(metric["bad"]<=metric["accept"][:,None])
                eq(metric["used"].mean()/T,r["correction_fraction"],key+" correction")
                eq(metric["final"].mean(),r["mean_final"],key+" final mean")
                eq(np.quantile(metric["final"],.9),r["p90_final"],key+" final p90")
                eq(metric["time_mean"].mean(),r["mean_time_error"],key+" mean in time")
                eq(metric["time_max"].mean(),r["mean_max_error"],key+" max in time")
                eq(np.quantile(metric["final"][idx].mean(1),[.025,.975]),r["final_ci95"],key+" bootstrap")
                for j2 in range(3):
                    den=metric["accept"].sum()
                    risk=metric["bad"][:,j2].sum()/den if den else None
                    eq(risk,r["risk"][j2],key+" accepted risk")
                    denom=metric["accept"][idx].sum(1);ok=denom>0
                    ci=np.quantile(metric["bad"][:,j2][idx].sum(1)[ok]/denom[ok],[.025,.975]) if ok.any() else None
                    eq(ci,r["risk_ci95"][j2],key+" risk CI")
                by[(kind,k,seed)]=metric
                counts["policy_summaries"]+=1
            for r in paired:
                diff=by[(r["policy"],r["k"],None)]["final"]-by[("periodic",r["k"],None)]["final"]
                eq(diff.mean(),r["mean_difference"],"paired mean")
                eq(np.quantile(diff[idx].mean(1),[.025,.975]),r["ci95"],"paired CI")
                eq((diff<0).mean(),r["win_fraction"],"paired wins")
                counts["paired_comparisons"]+=1
            valid=raw["counter__valid"];benefit=raw["counter__benefit"][valid];local=raw["counter__local_error"][valid]
            assert benefit.shape[1]==T and int(valid.sum())==counter["valid_cases"]
            if valid.any():
                correlations=np.asarray([spearmanr(l,v).statistic for l,v in zip(local,benefit)
                                         if len(np.unique(l))>1 and len(np.unique(v))>1])
                eq(float(correlations.mean()) if len(correlations) else None,counter["spearman_mean"],"counter rank")
                eq((benefit<0).mean(),counter["harmful_fraction"],"counter harmful")
                eq(benefit.mean(0),counter["mean_benefit_by_step"],"counter by step")
                regret=benefit.max(1)-benefit[np.arange(len(benefit)),np.argmax(local,axis=1)]
                eq(regret.mean(),counter["regret_mean"],"counter regret")
            counts["counterfactual_branches"]+=N*T
            for time_row in timings:
                batch,kind,k=time_row["batch"],time_row["policy"],time_row["k"]
                vals=[float(r["wall_s_per_case"]) for r in repeats
                      if (int(r["batch"]),r["policy"],int(r["k"]))==(batch,kind,k)]
                base=[float(r["wall_s_per_case"]) for r in repeats if int(r["batch"])==batch and r["policy"]=="solver"]
                assert len(vals)==len(base)==3 and all(v>0 for v in vals)
                eq(np.median(vals),time_row["median_s_per_case"],"timing median")
                eq(np.median(base)/np.median(vals),time_row["speedup"],"timing speedup")
                counts["timing_summaries"]+=1
            counts["timing_repeats"]+=len(repeats)
            counts["regimes"]+=1
            summaries[regime]=dict(artifact_sha256=digest,manifest=m,accuracy=accuracy,paired=paired,
                                   counter=counter,timing=timings)
    assert len(seen)==300
    result=dict(source_commit=SOURCE,source_run=52951976274,verified=counts,distinct_new_ics=len(seen),
                warnings=warnings,regimes=summaries,
                limitation="Verify summaries from recorded per-case arrays, not an independent rerun; individual full predicted states were not archived.")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(verified=counts,distinct_new_ics=len(seen),warnings=warnings),indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archives",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("results/stage3b2/verified.json"))
    p.add_argument("--digests",type=Path,help="JSON map regime -> published archive SHA256")
    a=p.parse_args();verify(a.archives,a.out,json.loads(a.digests.read_text()) if a.digests else None)
