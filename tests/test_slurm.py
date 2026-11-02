"""Portable, persistent launch rendering without submitting cluster jobs."""
import tempfile
import subprocess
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

    def test_expand_pending_and_unthrottle_preserves_running_cells(self):
        import settings
        import slurm_launch
        queries, mutations = {}, []

        def details(command, **kwargs):
            task = command[-1]
            queries[task] = queries.get(task, 0)+1
            # One pending cell starts between planning and applying the update.
            state = 'RUNNING' if task == '100_1' and queries[task] > 1 else 'PENDING'
            return (f'JobId=500 ArrayJobId=100 UserId={settings.USER}(123) '
                    f'JobState={state} ReqTRES=cpu=2,gres/gpu=1 Partition=jag-standard ExcNodeList=existing1')

        def run(command, **kwargs):
            if command[0] == 'squeue':
                return subprocess.CompletedProcess(command, 0, stdout='100_0|PENDING\n100_1|PENDING\n100_2|RUNNING\n')
            mutations.append(command)
            return subprocess.CompletedProcess(command, 0, stdout='', stderr='')

        with patch.multiple(settings, SLURM_ACCOUNT='example', SLURM_PARTITIONS='jag-standard'), \
                patch.object(slurm_launch.subprocess, 'check_output', side_effect=details), \
                patch.object(slurm_launch.subprocess, 'run', side_effect=run):
            receipt = slurm_launch.update_array_policy('100', 'jag_sc_loprio', exclude='failed1', submit=True)
        self.assertEqual(len(mutations), 2)
        self.assertIn('JobId=100_0', mutations[0])
        self.assertIn('Partition=jag-standard,sc-loprio', mutations[0])
        self.assertIn('ExcNodeList=existing1,failed1', mutations[0])
        self.assertEqual(mutations[-1], ['scontrol', 'update', 'JobId=100', 'ArrayTaskThrottle=0'])
        self.assertEqual(receipt['changes'][1]['skipped_state'], 'RUNNING')
        self.assertTrue(receipt['throttle_applied'])
        self.assertNotIn('100_2', queries)

    def test_finished_tasks_warning_requires_verified_unlimited_state(self):
        import settings
        import slurm_launch
        state = (f'JobId=500 ArrayJobId=100 UserId={settings.USER}(123) '
                 'JobState=PENDING ReqTRES=cpu=2,gres/gpu=1 Account=example '
                 'Partition=jag-standard,sc-loprio ArrayTaskId=1')

        def run(command, **kwargs):
            if command[0] == 'squeue':
                return subprocess.CompletedProcess(command, 0, stdout='100_1|PENDING\n')
            return subprocess.CompletedProcess(command, 1, stdout='', stderr='100_0: Job has already finished\n')

        with patch.multiple(settings, SLURM_ACCOUNT='example'), \
                patch.object(slurm_launch.subprocess, 'run', side_effect=run), \
                patch.object(slurm_launch.subprocess, 'check_output', return_value=state):
            receipt = slurm_launch.update_array_policy('100', 'jag_sc_loprio', submit=True)
            self.assertTrue(receipt['verified_unlimited'])
            self.assertTrue(receipt['changes'][0]['unchanged'])
        with patch.multiple(settings, SLURM_ACCOUNT='example'), \
                patch.object(slurm_launch.subprocess, 'run', side_effect=run), \
                patch.object(slurm_launch.subprocess, 'check_output', return_value=state+' ArrayTaskThrottle=8'):
            with self.assertRaises(subprocess.CalledProcessError):
                slurm_launch.update_array_policy('100', 'jag_sc_loprio', submit=True)


if __name__ == '__main__':
    unittest.main()
