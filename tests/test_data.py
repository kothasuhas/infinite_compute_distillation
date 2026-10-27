"""Check disjoint packing across source-batch boundaries."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np


class PackingTest(unittest.TestCase):
    def test_payloads_cross_batches_without_repetition_or_loss(self):
        from experiments.true_target import data
        from settings import WORKDIR
        source = np.arange(3*1024, dtype=np.uint16).reshape(3, 1024)
        source[:, 0] = 1
        expected = source[:, 1:].reshape(-1)[:200*15]
        WORKDIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORKDIR) as directory:
            with patch.object(data, 'DATA', Path(directory)), patch.object(data, 'source_files', return_value=[]), \
                 patch.object(data, 'source_batches', return_value=iter([source[:1], source[1:]])):
                metadata = data.build_split('train', 200)
                rows = np.array(data.TokenRows(Path(directory) / 'dclm_train')[:200]['input_ids'])
                np.testing.assert_array_equal(rows[:, 1:].reshape(-1), expected)
                np.testing.assert_array_equal(rows[:, 0], np.ones(200))
                self.assertEqual(metadata['predicted_tokens'], 3000)


if __name__ == '__main__':
    unittest.main()
