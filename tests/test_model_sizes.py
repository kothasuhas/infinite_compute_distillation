"""Architecture scaling and baseline isolation, including odd-depth models."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.model_sizes.spec import ALL_MODELS, MODELS, architecture_for, parameter_count
from experiments.true_target.spec import (
    BATCH, HORIZONS, LEARNING_RATES, ROOT, experiment_variant,
    experiment_learning_rates, student_id,
)


class ModelSizeSpecTest(unittest.TestCase):
    def setUp(self):
        self.teacher = json.loads((ROOT / 'assets/d8_config.json').read_text())

    def test_original_d8_and_teacher_are_unchanged(self):
        before = json.dumps(self.teacher, sort_keys=True)
        self.assertEqual(architecture_for(self.teacher, 'd8'), self.teacher)
        for model in MODELS:
            architecture_for(self.teacher, model)
        self.assertEqual(json.dumps(self.teacher, sort_keys=True), before)
        self.assertEqual(experiment_variant(), '')
        self.assertEqual(student_id(123, .003), 'd8-t123-lr0.003-seed123')
        self.assertEqual(parameter_count(self.teacher), 34_611_712)

    def test_all_six_sizes_follow_original_recipe(self):
        changing = {'hidden_size', 'intermediate_size', 'num_hidden_layers',
                    'head_dim', 'num_attention_heads', 'num_key_value_heads'}
        counts = []
        for model in ALL_MODELS:
            cfg = architecture_for(self.teacher, model)
            d = int(model[1:])
            self.assertEqual((cfg['hidden_size'], cfg['intermediate_size'],
                              cfg['num_hidden_layers'], cfg['num_attention_heads']),
                             (64*d, 224*d, d, d))
            for key in set(self.teacher)-changing:
                self.assertEqual(cfg[key], self.teacher[key], (model, key))
            counts.append(parameter_count(cfg))
        self.assertEqual(counts, sorted(set(counts)))
        self.assertEqual(counts[0], 15_979_392)
        self.assertEqual(counts[-1], 108_940_032)

    def test_variants_keep_data_horizons_and_baseline_recipe(self):
        for model in MODELS:
            self.assertEqual(experiment_variant(student_model=model), f'adamw_{model}_seed123')
            self.assertEqual(experiment_learning_rates(student_model=model), LEARNING_RATES)
            self.assertTrue(student_id(HORIZONS[0], .003, student_model=model).startswith(model+'-'))
            for kwargs in ({'objective':'teacher_cross_entropy'}, {'batch_size':BATCH//4},
                           {'optimizer_name':'adamh'}, {'student_seed':42},
                           {'initialization':'teacher_checkpoint'}, {'training_source':'dclm'}):
                with self.assertRaises(ValueError):
                    experiment_variant(student_model=model, **kwargs)
        with self.assertRaises(ValueError):
            architecture_for(self.teacher, 'd13')

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('datasets'),
                         'Optional training dependencies required')
    def test_gpu_policy_preserves_baseline_microbatch_on_suitable_hardware(self):
        import settings
        import experiments.model_sizes.launch as launcher
        settings.WORKDIR.mkdir(parents=True, exist_ok=True)
        inventory = ('small|12G,volta\nlarge|24G,ampere\nnew|96G,blackwell\n'
                     'mixed|ampere\nlarge|24G,ampere\n')
        with tempfile.TemporaryDirectory(dir=settings.WORKDIR) as directory, \
                patch.object(launcher, 'OUTPUT', Path(directory)), \
                patch.object(launcher, 'inherited_gpu_options', return_value={}), \
                patch.object(launcher, 'queue_info', return_value=('test', 'gpu')), \
                patch.object(launcher.subprocess, 'check_output', return_value=inventory):
            policy = launcher.prepare_resources()
            self.assertEqual(set(policy['exclude'].split(',')), {'small', 'new'})
            saved = json.loads((Path(directory)/'node_exclusions.json').read_text())
            self.assertEqual(saved['minimum_gpu_memory_gb'], 24)

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('safetensors'),
                         'Optional training dependencies required')
    def test_parameter_counts_match_real_native_architectures(self):
        import torch
        from experiments.true_target.native import Decoder
        for model in ALL_MODELS:
            cfg = architecture_for(self.teacher, model)
            with torch.device('meta'):
                network = Decoder(cfg)
            self.assertEqual(sum(p.numel() for p in network.parameters()), parameter_count(cfg), model)

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                         'Optional training dependencies required')
    def test_training_keeps_json_provenance_and_baseline_loss_configuration(self):
        import torch
        from configs import all_configs
        from experiments.true_target.native import Decoder
        import experiments.true_target.train as training
        import settings
        from copy import deepcopy

        expected = architecture_for(self.teacher, 'd7')
        with torch.device('meta'):
            network = Decoder(expected)
        captured = {}

        class Rows:
            def __len__(self):
                return 65536

        def fake_train(distribution, *args, **kwargs):
            captured.update(kwargs, student_model=distribution.model_name)
            return SimpleNamespace(model=network, path=directory,
                training_outcome=dict(completed_steps=8, total_steps=8))

        settings.WORKDIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=settings.WORKDIR) as directory, \
                patch.dict(all_configs), \
                patch.object(training, 'RESULTS', Path(directory)), \
                patch.object(training, 'frozen_manifest', return_value=dict(
                    architecture=deepcopy(self.teacher), sha256={'model.safetensors':'teacher'})), \
                patch.object(training, 'TokenRows', return_value=Rows()), \
                patch('experiments.true_target.training_data.student_training_data',
                      return_value=(Rows(), {'sha256':'samples'})), \
                patch.object(training, 'train', side_effect=fake_train), \
                patch.object(training, 'nll', return_value=7.0), \
                patch.object(torch.cuda, 'get_device_name', return_value='test device'):
            row = training.train_model('student', tokens=HORIZONS[0], debug=True, student_model='d7')
            # Check the actual in-memory record, before JSON coercion can hide
            # integer keys introduced by transformers' config normalization.
            self.assertEqual(row['student_architecture'], expected)
            self.assertEqual(json.loads(json.dumps(row['student_architecture'])), expected)
            self.assertEqual(row['student_parameter_count'], parameter_count(expected))
        self.assertEqual(captured['student_model'], 'd7')
        self.assertEqual(captured['batch_size'], BATCH)
        self.assertEqual(captured['num_micro_batches'], 4)
        self.assertEqual(captured['model_seed'], 123)
        self.assertEqual(captured['training_objective'], 'sample_nll')
        self.assertIsNone(captured['training_loss_fn'])
        self.assertIsNone(captured['optimizer_factory'])
        self.assertIsNone(captured['data_seed'])


if __name__ == '__main__':
    unittest.main()
