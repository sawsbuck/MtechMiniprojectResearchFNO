import itertools
import numpy as np
from stage3b1 import oracle_at, oracle_minimum, exact_points, score_summary, violation


def test_oracle_matches_exhaustive_binary_selection():
    for n in range(1, 9):
        for bad in range(n+1):
            labels=np.arange(n)<bad
            for forced in range(bad+1):
                feasible=[]
                for keep in itertools.product((False,True),repeat=n):
                    if any(keep[:forced]) or not any(keep):
                        continue
                    a=np.array(keep)
                    if 10*labels[a].sum()<=a.sum():
                        feasible.append(n-a.sum())
                assert oracle_minimum(n,bad,forced)==(min(feasible) if feasible else None)


def test_oracle_budget_and_undefined():
    assert oracle_at(10,7,0,5)==.4
    assert oracle_at(10,7,6,5) is None
    assert oracle_at(10,7,0,10) is None
    assert oracle_minimum(10,10,0) is None
    assert oracle_minimum(10,1,0)==0


def test_grouped_thresholds_match_brute_force_with_invalid_and_nonfinite():
    score=np.array([[1.,2.,2.,4.],[1.,np.nan,3.,np.inf],[0.,3.,4.,4.]])
    bad=np.array([[0,1,0,1],[1,0,0,1],[0,1,1,0]],bool)
    invalid=np.zeros_like(bad); invalid[2,0]=True
    bad |= invalid
    a,b=exact_points(score,bad,invalid,min_accept=2,min_cases=2)
    expected=[]
    for tau in np.unique(score[np.isfinite(score)]):
        accepted=np.isfinite(score)&~invalid&(score<=tau)
        if accepted.sum()>=2 and accepted.any(1).sum()>=2:
            expected.append((int(accepted.sum()),int(bad[accepted].sum())))
    assert list(zip(a,b))==list(dict.fromkeys(expected))


def test_exact_score_cost_and_at_most_budget():
    a=np.array([4,10]); b=np.array([0,3])
    minimum, best=score_summary(10,3,a,b,budgets=(0,50,60,95))
    assert minimum==6
    assert best=={0:.3,50:.3,60:0.,95:0.}


def test_empty_pool_and_nonfinite_labels():
    err=np.array([[.05,.1,np.nan,np.inf]])
    invalid=np.array([[True,False,False,False]])
    assert violation(err,invalid,.1).tolist()==[[True,False,True,True]]
    a,b=exact_points(np.full_like(err,np.nan),violation(err,invalid,.1),invalid,1,1)
    assert score_summary(4,3,a,b,budgets=(0,50))==(None,{0:None,50:None})
