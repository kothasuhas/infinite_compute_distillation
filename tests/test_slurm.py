"""Portable, persistent launch rendering without submitting cluster jobs."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class SlurmTest(unittest.TestCase):
    def test_script_quotes_paths_and_keeps_array_calls(self):
        import settings
        import slurm_launch
        settings.WORKDIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='launcher space ', dir=settings.WORKDIR) as directory:
            root = Path(directory)
            with patch.multiple(settings, SCRIPT_DIR=root / 'scripts', LOG_DIR=root / 'logs',
                                RUNTIME_DIR=root / 'runtime', SLURM_ACCOUNT='example',
                                SLURM_PARTITIONS='gpu-a,gpu-b', REPO=root):
                script = slurm_launch.render_script(['run(tokens=123)', 'run(tokens=456)'],
                    'from example import run', 'gpu', 1, max_concurrent=2, array=True,
                    extra_env={'EXAMPLE': 'value with spaces'}, dependency='afterok:123')
                self.assertIn('#SBATCH --array=0-1%2', script)
                self.assertIn('#SBATCH --dependency=afterok:123', script)
                self.assertIn("export EXAMPLE='value with spaces'", script)
                self.assertIn('run --frozen --extra train python', script)
                sources = list((root / 'scripts').glob('*.py'))
                self.assertEqual(len(sources), 1)
                self.assertIn('run(tokens=456)', sources[0].read_text())

    def test_missing_cluster_config_has_actionable_error(self):
        import settings
        import slurm_launch
        with patch.multiple(settings, SLURM_ACCOUNT='', SLURM_PARTITIONS=''):
            with self.assertRaisesRegex(ValueError, 'ICD_SLURM_ACCOUNT'):
                slurm_launch.queue_info('gpu')

    def test_jag_queue_does_not_inherit_miso_partitions(self):
        import settings
        import slurm_launch
        with patch.multiple(settings, SLURM_ACCOUNT='example',
                            SLURM_PARTITIONS='jag-standard,miso,miso-lo'):
            self.assertEqual(slurm_launch.queue_info('jag'), ('example', 'jag-standard'))
            self.assertEqual(slurm_launch.queue_info('gpu'), ('example', 'jag-standard,miso,miso-lo'))


if __name__ == '__main__':
    unittest.main()
