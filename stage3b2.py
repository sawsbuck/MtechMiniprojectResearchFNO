"""Stage 3B.2: exploratory closed-loop correction placement, counterfactuals and CPU costs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import signals as S
import solver as SV

REGIMES = {"id": (.010,.030,2026123201), "mild": (.007,.010,2026123202),
           "strong": (.004,.006,2026123203)}
N, T, BATCH, BOOT = 100, 20, 50, 1000
BUDGETS = (4, 10)
RAND_SEEDS = (0,1,2,3,4)
SCHEDULES = ("periodic", "early", "late", "random", "viscosity_time")
ADAPTIVE = ("disagreement", "residual_anchor", "local_label")
FROZEN = Path("research/experiments/stage3b0-tolerance.json")
PRIOR = Path("research/experiments/stage3b2-prior-ics.json")
PROTOCOL = "55c9dde578fa17aa58628d7c9401c550c273ce36"


def write_json(path, x):
    Path(path).write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")


def write_csv(path, rows):
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def file_hash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def ic_hash(u):
    return hashlib.sha256(np.asarray(u,dtype="<f4").tobytes()).hexdigest()


def reference_data(regime,data_dir,prior):
    from generate import SPLITS
    lo,hi,seed=REGIMES[regime]
    if seed in {v[2] for v in SPLITS.values()} | {2026123101,2026123102,2026123103}:
        raise ValueError("seed overlap")
    rng=np.random.default_rng(seed)
    nu=np.exp(rng.uniform(np.log(lo),np.log(hi),N))
    fine=SV.initial_conditions(rng,N)
    u0=SV.resample(fine,SV.N_OUT).astype(np.float32)
    hashes=[ic_hash(row) for row in u0]
    previous={x for xs in prior.values() for x in xs}
    if len(previous)!=600 or len(set(hashes))!=N or previous.intersection(hashes):
        raise ValueError("Stage 3B.0 or new IC overlap")
    for name in SPLITS:
        with np.load(Path(data_dir)/f"{name}.npz",allow_pickle=False) as a:
            if set(hashes).intersection(ic_hash(row) for row in a["u"][:,0]):
                raise ValueError("historical IC overlap: "+name)
    ref=np.concatenate([SV.trajectory(fine[i:i+BATCH],nu[i:i+BATCH],n_snap=T,dt_snap=S.DT)
                        for i in range(0,N,BATCH)]).astype(np.float32)
    if not np.array_equal(ref[:,0],u0):
        raise ValueError("reference IC mismatch")
    return ref,nu.astype(np.float32),hashes


def mask_for(kind,k,nu,steps,model=None,seed=0):
    n=len(nu)
    if not 0<=k<=steps:
        raise ValueError("invalid budget")
    out=np.zeros((n,steps),bool)
    if kind=="periodic":
        indices=np.floor((np.arange(k)+.5)*steps/k).astype(int) if k else []
        out[:,indices]=True
    elif kind=="early":
        out[:,:k]=True
    elif kind=="late":
        out[:,steps-k:]=True
    elif kind=="random":
        ranks=np.argsort(np.random.default_rng(seed).random((n,steps)),axis=1,kind="stable")
        np.put_along_axis(out,ranks[:,:k],True,axis=1)
    elif kind=="viscosity_time":
        pred=model[None,:,1]+np.log(nu)[:,None]*model[None,:,0]
        ranks=np.argsort(-pred,axis=1,kind="stable")
        np.put_along_axis(out,ranks[:,:k],True,axis=1)
    elif kind=="fno":
        if k!=0: raise ValueError("FNO budget")
    elif kind=="solver":
        if k!=steps: raise ValueError("solver budget")
        out[:]=True
    else:
        raise ValueError(kind)
    assert np.all(out.sum(1)==k)
    return out


def threshold_table(scores):
    """Per-step calibration quantiles indexed by remaining planned corrections."""
    scores=np.asarray(scores,float)
    if scores.ndim!=2 or not np.isfinite(scores).all():
        raise ValueError("invalid calibration scores")
    steps=scores.shape[1]
    out=np.zeros((steps,steps+1),float)
    for t in range(steps):
        left=steps-t
        for r in range(1,left):
            out[t,r]=np.quantile(scores[:,t],1-r/left)
    return out


def run_policy(u0,nu,ensemble,solve,steps,k,kind,mask=None,thresholds=None,label=False):
    """Same predictor for every policy. Offline labels never change actions except local_label.
    Physical solver work = selected updates + label-only updates. No model call on precommitted
    solver cases; no inference caching. Selected updates and label work share solver evaluations."""
    u0,nu=np.asarray(u0,float),np.asarray(nu,float)
    n=len(nu)
    if (u0.ndim!=2 or len(u0)!=n or not 0<=k<=steps or
        (mask is None and (kind not in ADAPTIVE or thresholds is None))):
        raise ValueError("invalid rollout inputs")
    if kind=="local_label" and not label:
        raise ValueError("nondeployable local-label policy cannot run in deployment mode")
    if mask is not None and (mask.shape!=(n,steps) or not np.all(mask.sum(1)==k)):
        raise ValueError("schedule shape/quota mismatch")
    traj=np.empty((n,steps+1,u0.shape[1]),float); traj[:,0]=u0
    action=np.zeros((n,steps),bool)
    fallback=np.zeros_like(action); predicted=np.zeros_like(action); evaluated=np.zeros_like(action)
    decision_solver=np.zeros_like(action)
    local=np.full((n,steps),np.nan)
    for t in range(steps):
        state=traj[:,t]
        left=steps-t
        rem=k-action[:,:t].sum(1)
        pre=(mask[:,t] if mask is not None else rem>=left).copy()
        use=pre.copy()
        nxt=np.empty_like(state)
        numerical=np.empty_like(state)
        num_done=np.zeros(n,bool)
        idx=np.flatnonzero(~pre)
        if len(idx):
            preds=np.asarray(ensemble(state[idx],nu[idx]),float)
            if preds.ndim!=3 or preds.shape[1:]!=state[idx].shape:
                raise ValueError("ensemble shape mismatch")
            cand=preds.mean(0)
            nxt[idx]=cand; predicted[idx,t]=True
            bad=~np.isfinite(cand).all(1)
            use[idx[bad]]=True; fallback[idx[bad],t]=True
            if mask is None:
                opt=(rem[idx]>0)&~bad
                j=idx[opt]
                if len(j):
                    if kind=="disagreement":
                        score=S.disagreement(preds[:,opt])
                    elif kind=="residual_anchor":
                        score=S.residual_anchor(state[j],cand[opt],nu[j])
                    elif kind=="local_label":
                        numerical[j]=solve(state[j],nu[j]); num_done[j]=True
                        decision_solver[j,t]=True
                        score=S.local_error(cand[opt],numerical[j])
                    else:
                        raise ValueError(kind)
                    bad_score=~np.isfinite(score)
                    fallback[j[bad_score],t]=True
                    use[j]=bad_score|(score>thresholds[t,rem[j]])
        # In the evaluation path, label accepted steps from the exact same current state.
        need=(use|((~use)&label))&~num_done
        j=np.flatnonzero(need)
        if len(j):
            numerical[j]=solve(state[j],nu[j]);num_done[j]=True
        if not np.isfinite(numerical[num_done]).all():
            raise FloatingPointError("nonfinite numerical update")
        accept=~use
        if label and accept.any():
            local[accept,t]=S.local_error(nxt[accept],numerical[accept])
        nxt[use]=numerical[use]
        if not np.isfinite(nxt).all():
            raise FloatingPointError("nonfinite accepted trajectory")
        action[:,t]=use; evaluated[:,t]=num_done;traj[:,t+1]=nxt
    if mask is None and not fallback.any() and not np.all(action.sum(1)==k):
        raise AssertionError("adaptive quota violated without fallback")
    if mask is not None and not np.array_equal(action,mask|fallback):
        raise AssertionError("schedule violated")
    if not np.all(evaluated|~action):
        raise AssertionError("solver selected without evaluation")
    return dict(traj=traj,action=action,fallback=fallback,predicted=predicted,
                evaluated=evaluated,decision_solver=decision_solver,local=local)


def calibrate(ensemble,solve,u0,nu,steps,batch):
    """FNO-only calibration rollouts; reject invalid calibration samples rather than change threshold protocol."""
    parts=[]
    for i in range(0,len(nu),batch):
        state=np.asarray(u0[i:i+batch],float).copy(); v=np.asarray(nu[i:i+batch],float)
        scores={name:np.empty((len(v),steps)) for name in ADAPTIVE}
        for t in range(steps):
            preds=ensemble(state,v);cand=np.asarray(preds,float).mean(0)
            num=solve(state,v)
            scores["disagreement"][:,t]=S.disagreement(np.asarray(preds,float))
            scores["residual_anchor"][:,t]=S.residual_anchor(state,cand,v)
            scores["local_label"][:,t]=S.local_error(cand,num)
            state=cand
        if not all(np.isfinite(x).all() for x in scores.values()):
            raise ValueError("nonfinite calibration scores")
        parts.append(scores)
    scores={name:np.concatenate([x[name] for x in parts]) for name in ADAPTIVE}
    thresholds={name:threshold_table(x) for name,x in scores.items()}
    model=np.stack([np.polyfit(np.log(nu),np.log(np.maximum(scores["local_label"][:,t],1e-12)),1)
                    for t in range(steps)])
    return scores,thresholds,model


def error_trajectory(traj,reference):
    ref=np.asarray(reference,float)[:,1:]
    return np.linalg.norm(traj[:,1:]-ref,axis=-1)/(np.linalg.norm(ref,axis=-1)+1e-12)


def metrics(raw,reference,eps0):
    err=error_trajectory(raw["traj"],reference); accept=~raw["action"]
    bad=np.stack([(accept&(~np.isfinite(raw["local"])|(raw["local"]>m*eps0))).sum(1)
                  for m in (1,2,3)],axis=1)
    return dict(final=err[:,-1],time_mean=err.mean(1),time_max=err.max(1),used=raw["action"].sum(1),
                accept=accept.sum(1),bad=bad,fallback=raw["fallback"].sum(1),
                predicted=raw["predicted"].sum(1),actual_solver=raw["evaluated"].sum(1),
                decision_solver_extra=(raw["decision_solver"] & ~raw["action"]).sum(1),
                offline_solver_extra=(raw["evaluated"] & ~(raw["action"]|raw["decision_solver"])).sum(1))


def merge_chunks(chunks):
    return {k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}


def average_seeds(metrics_list):
    return {k:np.mean([v[k] for v in metrics_list],axis=0) for k in metrics_list[0]}


def summarize(m,weights):
    acc=m["accept"]; b=m["bad"]; n=len(acc)
    a=acc.sum()
    risk=[float(x/a) if a else None for x in b.sum(0)]
    draws=weights@acc
    intervals=[]
    for j in range(3):
        valid=draws>0
        vals=(weights@b[:,j])[valid]/draws[valid]
        intervals.append(np.quantile(vals,[.025,.975]).tolist() if len(vals) else None)
    return dict(n_cases=n,mean_final=float(m["final"].mean()),p90_final=float(np.quantile(m["final"],.9)),
                mean_time_error=float(m["time_mean"].mean()),mean_max_error=float(m["time_max"].mean()),
                correction_fraction=float(m["used"].mean()/T),max_corrections=float(m["used"].max()),
                fallback_mean=float(m["fallback"].mean()),cases_with_fallback=int((m["fallback"]>0).sum()),
                accepted_steps=float(a),bad_steps=b.sum(0).tolist(),risk=risk,risk_ci95=intervals,
                joint_10_50=bool(risk[0] is not None and risk[0]<=.1 and m["used"].mean()/T<=.5),
                predictor_steps=float(m["predicted"].mean()),actual_solver_steps=float(m["actual_solver"].mean()),
                extra_decision_solver_steps=float(m["decision_solver_extra"].mean()),
                offline_only_solver_steps=float(m["offline_solver_extra"].mean()),
                final_ci95=np.quantile((weights@m["final"])/n,[.025,.975]).tolist())


def paired(m,periodic,weights):
    diff=m["final"]-periodic["final"]
    return dict(mean_difference=float(diff.mean()),ci95=np.quantile((weights@diff)/len(diff),[.025,.975]).tolist(),
                win_fraction=float((diff<0).mean()),tie_fraction=float((diff==0).mean()))


def single_corrections(ensemble,solve,base,reference,nu):
    """Counterfactual one-solver-step branches from each FNO-only state, then FNO-only."""
    n,tmax=base["action"].shape
    benefit=np.empty((n,tmax)); extra=np.zeros((n,tmax),int)
    baseline=error_trajectory(base["traj"],reference)[:,-1]
    ref=np.asarray(reference,float)[:,-1]
    for t in range(tmax):
        state=solve(base["traj"][:,t],nu)
        for _ in range(t+1,tmax):
            cand=np.asarray(ensemble(state,nu),float).mean(0)
            bad=~np.isfinite(cand).all(1)
            if bad.any():
                cand[bad]=solve(state[bad],nu[bad]);extra[bad,t]+=1
            state=cand
        if not np.isfinite(state).all():
            raise FloatingPointError("invalid counterfactual state")
        final=np.linalg.norm(state-ref,axis=1)/(np.linalg.norm(ref,axis=1)+1e-12)
        benefit[:,t]=baseline-final
    # Exclude cases with forced corrections in any of the branches to preserve a paired complete grid.
    valid=(~base["fallback"].any(1)) & (~(extra>0).any(1)) & np.isfinite(base["local"]).all(1)
    return dict(benefit=benefit,local_error=base["local"],valid=valid,extra_fallback=extra)


def counter_summary(x,weights):
    from scipy.stats import rankdata
    valid=x["valid"];benefit=x["benefit"][valid];local=x["local_error"][valid]
    count=int(valid.sum())
    if count==0:
        return dict(valid_cases=0,excluded_cases=len(valid),spearman_mean=None)
    a,b=rankdata(local,axis=1),rankdata(benefit,axis=1)
    a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    d=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    corr=np.divide((a*b).sum(1),d,out=np.full(count,np.nan),where=d>0)
    rc=np.arange(count); biggest=benefit[rc,np.argmax(local,axis=1)];best=benefit.max(1)
    regret=best-biggest
    # Bootstrap all original trajectories, dropping invalid cases within each resample.
    w=weights[:,valid];den=w.sum(1);keep=den>0
    def ci(v):
        finite=np.isfinite(v);ww=w[:,finite];dd=ww.sum(1);ok=dd>0
        return np.quantile((ww[ok]@v[finite])/dd[ok],[.025,.975]).tolist() if ok.any() else None
    return dict(valid_cases=count,excluded_cases=len(valid)-count,
                defined_spearman=int(np.isfinite(corr).sum()),
                spearman_mean=float(np.nanmean(corr)) if np.isfinite(corr).any() else None,
                spearman_ci95=ci(corr),harmful_fraction=float((benefit<0).mean()),
                harmful_fraction_ci95=ci((benefit<0).mean(1)),
                mean_benefit_by_step=benefit.mean(0).tolist(),
                biggest_local_mean_benefit=float(biggest.mean()),best_hindsight_mean_benefit=float(best.mean()),
                regret_mean=float(regret.mean()),regret_ci95=ci(regret),
                exact_best_fraction=float((regret<=1e-12).mean()))


def time_configurations(ensemble,solve,reference,nu,thresholds,model):
    """Identical cases per batch, randomized repeat order, warm measurements. No reference labels timed."""
    configs=[("fno",0),("solver",T)]+[(p,k) for k in BUDGETS for p in
             ("periodic","viscosity_time","disagreement","residual_anchor")]
    records=[]
    for batch,n in ((1,10),(50,50)):
        def execute(kind,k,lab=False):
            chunks=[]
            full_mask=mask_for(kind,k,nu[:n],T,model) if kind not in ADAPTIVE else None
            for i in range(0,n,batch):
                chunks.append(run_policy(reference[i:i+batch,0],nu[i:i+batch],ensemble,solve,T,k,kind,
                              mask=None if full_mask is None else full_mask[i:i+batch],
                              thresholds=thresholds.get(kind),label=lab))
            return merge_chunks(chunks)
        baselines={}
        for kind,k in configs:
            warm=execute(kind,k,False)
            measured=execute(kind,k,True)
            if not np.array_equal(warm["action"],measured["action"]) or not np.allclose(
                    warm["traj"],measured["traj"],rtol=1e-6,atol=1e-7):
                raise AssertionError("timing vs label mode mismatch")
            baselines[(kind,k)]=warm
        rng=np.random.default_rng(20261232+batch)
        for rep in range(3):
            for idx in rng.permutation(len(configs)):
                kind,k=configs[idx]
                start=time.perf_counter();out=execute(kind,k,False);elapsed=time.perf_counter()-start
                warm=baselines[(kind,k)]
                if not np.array_equal(out["action"],warm["action"]) or not np.allclose(out["traj"],warm["traj"],rtol=1e-6,atol=1e-7):
                    raise AssertionError("nondeterministic timing run")
                if not np.array_equal(out["evaluated"],out["action"]):
                    raise AssertionError("timed deployment has unexpected label work")
                records.append(dict(batch=batch,n_cases=n,rep=rep,policy=kind,k=k,wall_s_per_case=elapsed/n,
                                    correction_fraction=float(out["action"].mean()),
                                    fallback_count=int(out["fallback"].sum()),
                                    predictor_steps_per_case=float(out["predicted"].sum()/n)))
    summaries=[]
    for batch in (1,50):
        base=np.median([r["wall_s_per_case"] for r in records if r["batch"]==batch and r["policy"]=="solver"])
        for kind,k in configs:
            r=[r for r in records if r["batch"]==batch and r["policy"]==kind and r["k"]==k]
            med=float(np.median([x["wall_s_per_case"] for x in r]))
            summaries.append(dict(batch=batch,policy=kind,k=k,median_s_per_case=med,speedup=float(base/med),
                                  correction_fraction=r[0]["correction_fraction"],fallback_count=r[0]["fallback_count"]))
    return records,summaries


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--regime",required=True,choices=REGIMES)
    ap.add_argument("--data",default="data");ap.add_argument("--ckpt",default="checkpoints_lib")
    ap.add_argument("--out",default="results/stage3b2")
    args=ap.parse_args()
    regime=args.regime;out=Path(args.out)/regime;out.mkdir(parents=True,exist_ok=True)
    frozen=json.loads(FROZEN.read_text())
    from stage3_diagnostic import calibration_fingerprint
    actual=calibration_fingerprint(args.data,args.ckpt)
    if any(frozen.get(k)!=v for k,v in actual.items()) or frozen["target"]!=.1 or frozen["budget"]!=.5:
        raise ValueError("checkpoint/calibration mismatch")
    eps0=frozen["local_error_tolerance"]
    if eps0!=.0011859748975344873:
        raise ValueError("original tolerance mismatch")
    import torch
    import controller as C
    from model_lib import Ensemble
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    start=time.perf_counter()
    ens=Ensemble([str(Path(args.ckpt)/f"fno_seed{i}.pt") for i in range(5)],"cpu")
    ensemble=C.torch_ensemble(ens,"cpu")  # no shared-forward cache; one call per candidate batch
    load_s=time.perf_counter()-start
    solve=lambda u,v:SV.advance(u,v,S.DT)
    with np.load(Path(args.data)/"calib.npz",allow_pickle=False) as data:
        start=time.perf_counter()
        scores,thresholds,model=calibrate(ensemble,solve,data["u"][:,0],data["nu"].astype(float),T,BATCH)
    calibration_s=time.perf_counter()-start
    np.savez_compressed(out/"calibration.npz",**{f"sorted_{k}":np.sort(v,axis=0) for k,v in scores.items()},
                        **{f"threshold_{k}":v for k,v in thresholds.items()},viscosity_time_model=model)
    ref,nu,hashes=reference_data(regime,args.data,json.loads(PRIOR.read_text()))
    np.savez_compressed(out/"reference.npz",u=ref,nu=nu,t=np.arange(T+1)*S.DT)
    manifest=dict(regime=regime,commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  protocol=PROTOCOL,seed=REGIMES[regime][2],n=N,steps=T,dt=S.DT,eps0=eps0,
                  hashes=hashes,prior_hash_file_sha256=file_hash(PRIOR),reference_sha256=file_hash(out/"reference.npz"),
                  calibration_file_sha256=file_hash(out/"calibration.npz"),model_load_s=load_s,calibration_s=calibration_s,
                  platform=platform.platform(),processor=platform.processor(),cores=os.cpu_count(),
                  cpu_name=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),None)
                    if Path("/proc/cpuinfo").exists() else None,
                  python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,threads=torch.get_num_threads(),**actual)
    write_json(out/"manifest.json",manifest)
    rng=np.random.default_rng(REGIMES[regime][2]+100)
    weights=np.array([np.bincount(rng.integers(0,N,N),minlength=N) for _ in range(BOOT)])
    all_metrics={};rows=[];pairs=[];raw_arrays={}
    def collect(kind,k,seed=0):
        mask=mask_for(kind,k,nu,T,model,REGIMES[regime][2]+seed) if kind not in ADAPTIVE else None
        raw=merge_chunks([run_policy(ref[i:i+BATCH,0],nu[i:i+BATCH],ensemble,solve,T,k,kind,
                                    mask=None if mask is None else mask[i:i+BATCH],
                                    thresholds=thresholds.get(kind),label=True)
                          for i in range(0,N,BATCH)])
        m=metrics(raw,ref,eps0)
        key=f"{kind}_{k}"+(f"_seed{seed}" if kind=="random" else "")
        for field,a in raw.items():
            if field!="traj": raw_arrays[f"{key}__{field}"]=a
        for field,a in m.items(): raw_arrays[f"{key}__metric_{field}"]=a
        return m,raw
    def report(kind,k,m,seed=None):
        r=dict(regime=regime,policy=kind,k=k,seed=seed,**summarize(m,weights))
        rows.append(r);print("POLICY "+json.dumps(r,allow_nan=False),flush=True)
    m,base=collect("fno",0);report("fno",0,m)
    m,_=collect("solver",T);report("solver",T,m)
    for k in BUDGETS:
        for kind in (*SCHEDULES,*ADAPTIVE):
            if kind=="random":
                seeds=[]
                for seed in RAND_SEEDS:
                    v,_=collect(kind,k,seed);seeds.append(v);report(kind,k,v,seed)
                m=average_seeds(seeds)
                for key,x in m.items(): raw_arrays[f"random_{k}__metric_{key}"]=x
            else:
                m,_=collect(kind,k)
            all_metrics[k,kind]=m;report(kind,k,m)
        periodic=all_metrics[k,"periodic"]
        for kind in (*SCHEDULES,*ADAPTIVE):
            if kind=="periodic": continue
            m=all_metrics[k,kind]
            r=dict(regime=regime,k=k,policy=kind,comparison="policy-minus-periodic",**paired(m,periodic,weights))
            pairs.append(r);print("PAIR "+json.dumps(r,allow_nan=False),flush=True)
    cf=merge_chunks([single_corrections(ensemble,solve,{k:v[i:i+BATCH] for k,v in base.items()},
                                      ref[i:i+BATCH],nu[i:i+BATCH]) for i in range(0,N,BATCH)])
    counter=dict(regime=regime,**counter_summary(cf,weights))
    print("COUNTER "+json.dumps(counter,allow_nan=False),flush=True)
    # Save accuracy/placement outputs before timing; workflow preserves partial artifacts if a job fails.
    np.savez_compressed(out/"per_case.npz",**raw_arrays,**{f"counter__{k}":v for k,v in cf.items()})
    write_json(out/"accuracy.json",rows);write_json(out/"paired.json",pairs);write_json(out/"counter.json",counter)
    times,timing=time_configurations(ensemble,solve,ref,nu,thresholds,model)
    for r in timing: print("TIMING "+json.dumps(dict(regime=regime,**r)),flush=True)
    write_csv(out/"timing_repeats.csv",times);write_json(out/"timing.json",timing)


if __name__=="__main__":
    main()
