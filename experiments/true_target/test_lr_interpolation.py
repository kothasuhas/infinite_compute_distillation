"""Numerical checks for validation-selected LR interpolation."""
import copy
import unittest

import numpy as np

from experiments.true_target.lr_interpolation import evaluate_lr_curve, interpolate_lr


def quadratic_sweep():
    rows = []
    for lr in [.0003, .001, .003, .006, .01]:
        x = np.log(lr / .002)
        rows.append(dict(name=f"lr{lr}", predicted_tokens=100,
                         lr=lr, final_validation_nll=4 + .2 * x ** 2,
                         test=dict(nll=dict(mean=4.1 + .3 * (x - .4) ** 2),
                                   conditional_kl=dict(mean=.1 + .1 * x ** 2))))
    return rows


class LRInterpolationTest(unittest.TestCase):
    def test_recovers_known_log_quadratic_and_independent_test_value(self):
        estimate = interpolate_lr(quadratic_sweep())
        self.assertEqual(estimate["status"], "interpolated")
        self.assertAlmostEqual(estimate["lr"], .002, places=12)
        self.assertAlmostEqual(estimate["tune_nll"], 4, places=12)
        # The test curve has its own, different optimum; it must not choose LR.
        self.assertAlmostEqual(estimate["test_nll"], 4.1 + .3 * .4 ** 2, places=12)
        self.assertAlmostEqual(estimate["conditional_kl"], .1, places=12)
        for row in quadratic_sweep()[1:4]:
            self.assertAlmostEqual(evaluate_lr_curve(estimate, row["lr"]),
                                   row["final_validation_nll"], places=12)

    def test_test_split_never_changes_selected_lr(self):
        rows = quadratic_sweep()
        changed = copy.deepcopy(rows)
        for index, row in enumerate(changed):
            row["test"]["nll"]["mean"] += index * 10
        self.assertEqual(interpolate_lr(rows)["lr"], interpolate_lr(changed)["lr"])

    def test_boundary_retains_measured_run_and_curve_cannot_extrapolate(self):
        rows = quadratic_sweep()
        for index, row in enumerate(rows):
            row["final_validation_nll"] = 4 + index
        estimate = interpolate_lr(rows)
        self.assertEqual(estimate["status"], "unbracketed_minimum")
        self.assertEqual(estimate["lr"], rows[0]["lr"])
        self.assertEqual(estimate["test_nll"], rows[0]["test"]["nll"]["mean"])
        with self.assertRaises(ValueError):
            evaluate_lr_curve(interpolate_lr(quadratic_sweep()), .01)


if __name__ == "__main__":
    unittest.main()
