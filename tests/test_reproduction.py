"""Recover the published results from measured cells, independently of training artifacts."""
import unittest
import json
import tempfile
from pathlib import Path
import numpy as np
from plotting.common import COMPLETED_METHODS, load_results, PowerScalingLaw


class ReproductionTest(unittest.TestCase):
    def test_all_six_sweeps_recover_saved_lr_vertices_and_kl(self):
        for method in COMPLETED_METHODS:
            with self.subTest(method=method):
                bundle, rows, estimates = load_results(method)
                self.assertEqual(len(estimates), 5)
                reference = bundle['reference_interpolated']
                for actual, expected in zip(estimates, reference):
                    self.assertEqual(actual['predicted_tokens'], expected['predicted_tokens'])
                    self.assertEqual(actual['status'], expected['status'])
                    for key in ['lr', 'tune_nll', 'test_nll', 'conditional_kl']:
                        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-9, atol=1e-10)
                fit = PowerScalingLaw().fit([r['predicted_tokens'] for r in estimates],
                                             [r['conditional_kl'] for r in estimates])
                self.assertAlmostEqual(fit.asymptote, bundle['reference_fits']['kl_free']['asymptote'], places=6)

    def test_partial_teacher_start_cannot_be_presented_as_finished(self):
        # Remove measurements from a finished sweep to simulate an unfinished one.
        bundle, rows, _ = load_results('adamw_seed123')
        partial = dict(bundle, runs=rows[:2])
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'adamw_seed123.json').write_text(json.dumps(partial))
            with self.assertRaisesRegex(RuntimeError, 'incomplete'):
                load_results('adamw_seed123', directory)
            _, subset, estimates = load_results('adamw_seed123', directory, allow_partial=True)
            self.assertEqual(len(subset), 2)
            self.assertLess(len(estimates), 5)



if __name__ == '__main__':
    unittest.main()
