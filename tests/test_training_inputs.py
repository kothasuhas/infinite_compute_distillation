"""DCLM inputs preserve the original rows and cannot change the evaluation split."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from experiments.true_target.data import TokenRows
from experiments.true_target.spec import BATCH, TARGET_SEED, experiment_variant
from experiments.true_target.training_data import student_training_data


class TrainingInputsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original = np.arange(3 * 16, dtype=np.uint16).reshape(3, 16)
        self.original[:, 0] = 1
        self.target = dict(sha256={'weights': 'fixed-teacher'}, dclm_train_sha256='original-dclm')
        for split, sha in [('dclm_train', 'original-dclm'), ('samples_train', 'sample-stream')]:
            folder = self.root / split
            folder.mkdir()
            self.original.tofile(folder / 'tokens.bin')
            (folder / 'metadata.json').write_text(json.dumps(dict(num_sequences=3, context_length=16,
                sha256=sha, target_sha256=self.target['sha256'])))

    def test_dclm_cycles_exact_rows_across_batch_boundary(self):
        rows, info = student_training_data(8, 'dclm', self.target, self.root)
        np.testing.assert_array_equal(rows[2:7]['input_ids'], self.original[[2, 0, 1, 2, 0]])
        np.testing.assert_array_equal(rows[-1]['input_ids'], self.original[1])
        np.testing.assert_array_equal(rows.select(range(4))[:]['input_ids'], self.original[[0, 1, 2, 0]])
        np.testing.assert_array_equal(rows.shuffle(seed=42)[:]['input_ids'], rows.shuffle(seed=42)[:]['input_ids'])
        self.assertEqual(info['unique_predicted_tokens'], 45)
        self.assertEqual(info['predicted_tokens'], 120)
        self.assertEqual(info['repeated_sequences'], 5)

    def test_short_dclm_prefix_is_unchanged_and_samples_cannot_repeat(self):
        rows, _ = student_training_data(2, 'dclm', self.target, self.root)
        np.testing.assert_array_equal(rows[:]['input_ids'], self.original[:2])
        with self.assertRaisesRegex(ValueError, 'Invalid row prefix'):
            student_training_data(4, 'teacher_samples', self.target, self.root)
        plain = TokenRows(self.root / 'samples_train')
        np.testing.assert_array_equal(plain[:]['input_ids'], self.original)

    def test_rejects_different_original_data_or_teacher(self):
        with self.assertRaisesRegex(ValueError, 'exact original'):
            student_training_data(2, 'dclm', dict(self.target, dclm_train_sha256='other-data'), self.root)
        with self.assertRaisesRegex(ValueError, 'different teacher'):
            student_training_data(2, 'teacher_samples', dict(self.target, sha256={}), self.root)

    def test_new_source_has_separate_run_identity(self):
        options = dict(optimizer_name='adamw', batch_size=BATCH, student_seed=TARGET_SEED,
                       objective='teacher_cross_entropy')
        self.assertEqual(experiment_variant(**options), 'adamw_logits_seed42')
        self.assertEqual(experiment_variant(**options, training_source='dclm'), 'adamw_logits_dclm_seed42')
        with self.assertRaises(ValueError):
            experiment_variant(**options, training_source='dclm', initialization='teacher_checkpoint')


if __name__ == '__main__':
    unittest.main()
