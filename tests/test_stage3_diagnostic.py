import unittest
from unittest.mock import patch

import numpy as np
import harness as H
import policies as P
import stage3_diagnostic as D


def fake_output(use, labels):
    use = np.asarray(use, bool)
    return dict(solver_used=use, solver_fraction=use.mean(axis=1),
                signals={"local_error": np.asarray(labels, float)},
                error=np.zeros(use.shape), fallback=np.zeros(use.shape, bool))


class Stage3DiagnosticTests(unittest.TestCase):
    def test_risk_is_conditional_on_acceptance_and_pooled_by_step(self):
        out = fake_output([[False, True, False], [True, True, False]],
                          [[.1, 100, .3], [100, 100, .4]])
        row, cases = D.summarize(out, .2)
        self.assertEqual(row["accepted_steps"], 3)
        self.assertEqual(row["bad_accepted_steps"], 2)
        self.assertAlmostEqual(row["accepted_bad_rate"], 2 / 3)
        self.assertAlmostEqual(row["solver_fraction"], .5)
        np.testing.assert_array_equal(cases["accepted"], [2, 1])

    def test_solver_only_has_undefined_risk_not_a_free_pass(self):
        row, _ = D.summarize(fake_output([[True, True]], [[.01, .01]]), .1)
        self.assertIsNone(row["accepted_bad_rate"])
        self.assertIsNone(row["risk_ci_high"])
        self.assertFalse(row["empirical_target_met"])

    def test_nonfinite_accepted_label_counted_as_failure(self):
        row, _ = D.summarize(fake_output([[False, True]], [[np.nan, np.inf]]), .1)
        self.assertEqual(row["accepted_bad_rate"], 1.)

    def test_support_and_cost_gate(self):
        out = fake_output(np.zeros((20, 10), bool), np.zeros((20, 10)))
        row, _ = D.summarize(out, .1)
        self.assertTrue(row["empirical_target_and_budget_met"])
        out = fake_output(np.tile([True] * 6 + [False] * 4, (30, 1)), np.zeros((30, 10)))
        row, _ = D.summarize(out, .1)
        self.assertTrue(row["empirical_target_met"])
        self.assertFalse(row["empirical_target_and_budget_met"])

    def test_tolerance_is_shared_pooled_quantile(self):
        tolerance, n = D.finite_tolerance([np.array([0., 1.]), np.array([2., 3.])])
        self.assertEqual(n, 4)
        self.assertAlmostEqual(tolerance, 2.7)
        with self.assertRaises(ValueError):
            D.finite_tolerance([np.array([np.nan])])

    def test_select_least_cost_feasible_even_nonmonotonic(self):
        rows = [dict(tau=1., empirical_target_met=True, solver_fraction=.6, accepted_bad_rate=.01),
                dict(tau=2., empirical_target_met=False, solver_fraction=.4, accepted_bad_rate=.3),
                dict(tau=3., empirical_target_met=True, solver_fraction=.3, accepted_bad_rate=.09)]
        self.assertEqual(D.select_candidate(rows)["tau"], 3.)
        self.assertIsNone(D.select_candidate([rows[1]]))
        grid = D.threshold_grid([1., 1., 1., 2.])
        self.assertTrue(np.isneginf(grid[0]) and np.isposinf(grid[-1]))
        self.assertEqual(len(grid), len(set(grid)))

    def test_fit_refuses_non_calibration_split(self):
        data = H.Data(np.ones((2, 3, 2)), np.full(2, .02), "shift_mild")
        with patch.object(H, "run", side_effect=AssertionError("evaluation must never start")):
            with self.assertRaises(ValueError):
                D.fit_policy_grid(None, data, .1)

    def test_offline_labels_do_not_change_frozen_trajectory_or_solver_mask(self):
        # The surrogate drifts by +.2 each step; the reference solver uses the
        # same CURRENT input (not a clean reference trajectory).
        initial = np.ones((3, 2))
        data = H.Data(np.repeat(initial[:, None, :], 4, axis=1), np.array([.012, .02, .025]), "calib")
        surrogate = lambda u, nu: u + .2
        solver = lambda u, nu: u
        ensemble = lambda u, nu: np.stack([u + .2, u + .2 + nu[:, None]])
        ctx = H.Ctx(surrogate, ensemble, steps=3, solver=solver)
        model = np.zeros((3, 2)); model[:, 0] = -1.
        for kind, tau in [("disagreement", .005), ("viscosity", 4.), ("viscosity_time", 4.)]:
            unlabeled = H.run(ctx, data, D.policy_for(kind, tau, data, 3, model))
            labeled = H.run(ctx, data, D.policy_for(kind, tau, data, 3, model), label=True)
            np.testing.assert_array_equal(labeled["solver_used"], unlabeled["solver_used"])
            np.testing.assert_allclose(labeled["traj"], unlabeled["traj"])
            expected = .2 * np.sqrt(2) / (np.linalg.norm(labeled["traj"][:, :-1], axis=-1) + 1e-12)
            np.testing.assert_allclose(labeled["signals"]["local_error"], expected)


if __name__ == "__main__":
    unittest.main()
