import unittest
import tempfile
from pathlib import Path

import numpy as np
import stage3_feasibility as F


class FeasibilityTests(unittest.TestCase):
    def test_oracle_bound_and_boundary(self):
        self.assertAlmostEqual(F.oracle(100,70)["best_risk_at_budget"], .4)
        self.assertAlmostEqual(F.oracle(100,70)["min_cost_at_target"], .67)
        self.assertTrue(F.oracle(100,55)["joint_feasible"])
        self.assertFalse(F.oracle(100,56)["joint_feasible"])
        self.assertIsNone(F.oracle(100,100)["min_cost_at_target"])
        self.assertIsNone(F.oracle(100,70,51)["best_risk_at_budget"])

    def test_tied_scores_exact_thresholds(self):
        s = np.array([[1., 1., 2., 5.],[1., 3., np.nan, 5.]])
        b = np.array([[False, True, True, False],[True, False, True, True]])
        invalid = np.zeros_like(b); invalid[0,3] = True
        front = F.ThresholdPool(s,b,invalid).frontier([1,1])
        for i,t in enumerate(front["tau"]):
            accepted = (s<=t)&np.isfinite(s)&~invalid
            self.assertEqual(front["accepted"][i], accepted.sum())
            self.assertEqual(front["bad"][i], (accepted&b).sum())
            self.assertEqual(front["accepting_cases"][i], accepted.any(1).sum())
        self.assertEqual(front["accepted"][1],3)
        self.assertEqual(front["accepted"][-1],6)
        self.assertTrue(np.isnan(front["risk"][0]))

    def test_weighted_frontier_equals_explicit_cluster_resample(self):
        s = np.array([[1.,2.,2.],[3.,3.,9.],[4.,np.nan,6.]])
        b = s>2
        invalid = np.zeros_like(b)
        weight = [2,0,1]
        f = F.ThresholdPool(s,b,invalid).frontier(weight)
        index = [0,0,2]
        for i,t in enumerate(f["tau"]):
            accept = (s[index]<=t)&np.isfinite(s[index])
            self.assertEqual(f["accepted"][i],accept.sum())
            self.assertEqual(f["bad"][i],(accept & b[index]).sum())
            self.assertEqual(f["accepting_cases"][i],accept.any(1).sum())

    def test_best_under_budget_not_closest_budget(self):
        # Low scores contain both good and bad steps, so risk is non-monotonic.
        s = np.array([[1.,2.,3.,4.]])
        b = np.array([[False, True, False, True]])
        f = F.ThresholdPool(s,b,np.zeros_like(b)).frontier([1])
        opt = F.optimum(f,min_accept=1,min_cases=1,target=.34,budget=.5)
        self.assertAlmostEqual(opt["best_risk_at_budget"],1/3)
        self.assertAlmostEqual(opt["cost_at_best_risk"],.25)
        self.assertAlmostEqual(opt["min_cost_at_target"],.25)

    def test_no_valid_scores_no_free_pass(self):
        s = np.full((2,3),np.nan); b = np.ones_like(s,bool)
        f = F.ThresholdPool(s,b,b).frontier([1,1])
        opt = F.optimum(f,min_accept=1,min_cases=1)
        self.assertIsNone(opt["best_risk_at_budget"])
        self.assertIsNone(opt["min_cost_at_target"])
        self.assertFalse(opt["joint_feasible"])

    def test_collect_same_state_and_actions(self):
        initial = np.ones((2,4))
        ref = np.repeat(initial[:,None,:],4,axis=1)
        nu = np.array([.01,.02])
        ensemble = lambda u,v: np.stack([u+.2,u+.2])
        solve = lambda u,v:u.copy()
        model = np.zeros((3,2))
        fno = F.collect(ensemble,solve,ref,nu,"fno",.1,model)
        expected = .2/np.array([1.,1.2,1.4])
        np.testing.assert_allclose(fno["error"],np.tile(expected,(2,1)),atol=1e-10)
        self.assertFalse(fno["actions"].any())
        for mode in ("solver","greedy_oracle"):
            pool = F.collect(ensemble,solve,ref,nu,mode,.1,model)
            self.assertTrue(pool["actions"].all())
            np.testing.assert_allclose(pool["error"],.2,atol=1e-10)
            np.testing.assert_allclose(pool["trajectory_error"],0.)
        periodic = F.collect(ensemble,solve,ref,nu,"periodic",.1,model)
        np.testing.assert_array_equal(periodic["actions"],[[False,True,False]]*2)
        np.testing.assert_allclose(periodic["error"],np.tile([.2,.2/1.2,.2/1.2],(2,1)),atol=1e-10)

    def test_labels_do_not_change_fno_rollout(self):
        ref = np.ones((2,4,4)); nu = np.array([.01,.02])
        ensemble = lambda u,v:np.stack([u+.2,u+.2])
        model = np.zeros((3,2))
        a = F.collect(ensemble,lambda u,v:u,ref,nu,"fno",.1,model)
        b = F.collect(ensemble,lambda u,v:u+.1,ref,nu,"fno",.1,model)
        np.testing.assert_array_equal(a["actions"],b["actions"])
        np.testing.assert_allclose(a["trajectory_error"],b["trajectory_error"])
        self.assertFalse(np.allclose(a["error"],b["error"]))

    def test_nonfinite_candidates_fallback(self):
        ref = np.ones((2,4,4)); nu = np.array([.01,.02])
        ensemble = lambda u,v:np.full((2,*u.shape),np.nan)
        model = np.zeros((3,2))
        a = F.collect(ensemble,lambda u,v:u,ref,nu,"fno",.1,model)
        self.assertTrue(a["invalid"].all())
        self.assertTrue(a["actions"].all())
        np.testing.assert_allclose(a["trajectory_error"],0.)

    def test_analyze_synthetic_pool(self):
        n,t=20,20
        score=np.tile(np.arange(t),(n,1)).astype(float)
        error=np.where(score>=10,1.,0.)
        pool=dict(error=error,invalid=np.zeros((n,t),bool),
                  actions=np.zeros((n,t),bool),trajectory_error=np.zeros((n,t)),
                  **{k:score.copy() for k in F.SCORES})
        with tempfile.TemporaryDirectory() as d:
            summary,curves=F.analyze_pool(pool,.5,np.ones((2,n),int),Path(d),"fno")
            self.assertTrue(summary["oracle"]["joint_feasible"])
            for k in F.SCORES:
                self.assertTrue(summary["scores"][k]["joint_feasible"])
                self.assertEqual(summary["scores"][k]["best_risk_at_budget"],0.)
            self.assertTrue((Path(d)/"frontiers_fno.csv").exists())
            self.assertIn("perfect_label_oracle",curves)


if __name__=="__main__":
    unittest.main()
