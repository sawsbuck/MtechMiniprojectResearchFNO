import numpy as np
import stage3b2 as b


def fno(u,nu): return np.stack((u+1,u+1))
def solve(u,nu): return u+2


def test_schedules_exact_nested_and_distinct_timing():
    nu=np.ones(7)
    for kind in (*b.SCHEDULES,"fno","solver"):
        ks=(0,) if kind=="fno" else (20,) if kind=="solver" else (4,10)
        masks=[b.mask_for(kind,k,nu,20,np.tile([0.,0.],(20,1)),seed=99) for k in ks]
        for k,mask in zip(ks,masks):
            assert mask.shape==(7,20) and np.all(mask.sum(1)==k)
        if kind=="random": assert np.all(~masks[0]|masks[1])
    assert np.flatnonzero(b.mask_for("periodic",4,nu,20)[0]).tolist()==[2,7,12,17]
    assert np.flatnonzero(b.mask_for("late",4,nu,20)[0]).tolist()==[16,17,18,19]


def test_precommitted_updates_skip_prediction_and_labels_do_not_change_states():
    u=np.ones((3,2));v=np.ones(3)
    mask=b.mask_for("early",2,v,4)
    no=b.run_policy(u,v,fno,solve,4,2,"early",mask=mask)
    yes=b.run_policy(u,v,fno,solve,4,2,"early",mask=mask,label=True)
    assert np.array_equal(no["predicted"],~mask)
    assert np.array_equal(no["evaluated"],mask)
    assert np.all(yes["evaluated"])
    assert np.array_equal(no["traj"],yes["traj"])
    assert np.array_equal(no["action"],yes["action"])
    assert np.allclose(yes["local"][:,2:],[[1/7,1/8]]*3)
    assert np.all(no["traj"][:,-1]==7)


def test_adaptive_deadline_guard_preserves_quota():
    u=np.ones((2,3));v=np.ones(2)
    high=np.full((7,8),1e10)
    low=np.full((7,8),-1e10)
    for table,wanted in ((high,[5,6]),(low,[0,1])):
        x=b.run_policy(u,v,fno,solve,7,2,"disagreement",thresholds=table)
        assert np.flatnonzero(x["action"][0]).tolist()==wanted
        assert np.all(x["action"].sum(1)==2)
        assert np.array_equal(x["action"],x["evaluated"])


def test_invalid_prediction_fallback_is_counted_even_over_budget():
    u=np.ones((2,3));v=np.ones(2)
    def broken(x,nu):
        return np.full((2,*x.shape),np.nan)
    x=b.run_policy(u,v,broken,solve,3,0,"fno",mask=b.mask_for("fno",0,v,3),label=True)
    assert x["fallback"].all() and x["action"].all()
    assert x["evaluated"].all() and x["predicted"].all()
    assert np.isfinite(x["traj"]).all()


def test_label_policy_reuses_correction_solve_and_counts_decision_work():
    u=np.ones((2,3));v=np.ones(2)
    threshold=np.full((4,5),1e10)
    x=b.run_policy(u,v,fno,solve,4,2,"local_label",thresholds=threshold,label=True)
    assert np.all(x["decision_solver"][:,:2]) and not x["decision_solver"][:,2:].any()
    assert np.all(x["evaluated"])
    assert np.array_equal(x["action"],b.mask_for("late",2,v,4))
    try:
        b.run_policy(u,v,fno,solve,4,2,"local_label",thresholds=threshold,label=False)
    except ValueError:
        pass
    else:
        raise AssertionError("nondeployable local policy was accepted")


def test_thresholds_use_calibration_remaining_fraction():
    scores=np.tile(np.arange(5)[:,None],(1,4))
    t=b.threshold_table(scores)
    assert t[0,1]==3 and t[0,2]==2 and t[0,3]==1
    assert t[2,1]==2


def test_single_correction_counterfactual_matches_actual_schedule():
    u=np.ones((3,2));v=np.ones(3)
    def nonlinear(u,nu): return np.stack((u*1.1,u*1.1))
    def exact(u,nu): return u*1.15
    ref=np.stack([u*1.15**t for t in range(5)],axis=1)
    base=b.run_policy(u,v,nonlinear,exact,4,0,"fno",mask=b.mask_for("fno",0,v,4),label=True)
    cf=b.single_corrections(nonlinear,exact,base,ref,v)
    for t in range(4):
        mask=np.zeros((3,4),bool);mask[:,t]=True
        branch=b.run_policy(u,v,nonlinear,exact,4,1,"periodic",mask=mask,label=True)
        benefit=b.error_trajectory(base["traj"],ref)[:,-1]-b.error_trajectory(branch["traj"],ref)[:,-1]
        assert np.allclose(cf["benefit"][:,t],benefit)
    assert cf["valid"].all()


def test_counter_summary_keeps_harmful_and_undefined_ranks():
    x=dict(benefit=np.array([[1.,0.,-1.],[2.,2.,2.],[3.,0.,0.]]),
           local_error=np.array([[0.,1.,2.],[0.,1.,2.],[2.,0.,0.]]),
           valid=np.array([True,True,False]))
    s=b.counter_summary(x,np.ones((4,3),int))
    assert s["valid_cases"]==2 and s["excluded_cases"]==1
    assert s["defined_spearman"]==1 and np.isclose(s["spearman_mean"],-1)
    assert np.isclose(s["harmful_fraction"],1/6)
    assert s["regret_mean"]==1


def test_risk_denominator_is_accepted_steps_and_corrected_invalid_not_violation():
    nu=np.ones(2);u=np.ones((2,3));ref=np.stack([u+t for t in range(21)],axis=1)
    mask=b.mask_for("periodic",10,nu,20)
    raw=b.run_policy(u,nu,fno,solve,20,10,"periodic",mask=mask,label=True)
    m=b.metrics(raw,ref,.001)
    s=b.summarize(m,np.ones((4,2),int))
    assert s["accepted_steps"]==20
    assert s["risk"]==[1.,1.,1.]
    assert s["correction_fraction"]==.5
    assert s["offline_only_solver_steps"]==10
    assert s["extra_decision_solver_steps"]==0
    assert s["actual_solver_steps"]==20
    allsolve=b.run_policy(u,nu,fno,solve,20,20,"solver",mask=b.mask_for("solver",20,nu,20),label=True)
    s2=b.summarize(b.metrics(allsolve,ref,.001),np.ones((4,2),int))
    assert s2["risk"]==[None,None,None]
