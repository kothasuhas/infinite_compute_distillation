"""Architecture scaling and baseline isolation, including odd-depth models."""
import importlib.util
import json
import unittest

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


if __name__ == '__main__':
    unittest.main()
