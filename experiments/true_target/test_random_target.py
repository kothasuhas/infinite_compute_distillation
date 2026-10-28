"""Random targets are reproducible, untrained, immutable, and seed-dependent."""
from pathlib import Path
import tempfile
import unittest
import torch
from transformers import LlamaConfig
from experiments.random_target.target import freeze_random_target, verify_target


class RandomTargetTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, head_dim=8, vocab_size=11,
            tie_word_embeddings=False, rope_scaling=None).to_dict()

    def test_reproducible_zero_update_target_and_different_seed_control(self):
        first = freeze_random_target(self.root / 'a', seed=42, config=self.config)
        replay = freeze_random_target(self.root / 'b', seed=42, config=self.config)
        control = freeze_random_target(self.root / 'c', seed=123, config=self.config)
        self.assertEqual(first['sha256'], replay['sha256'])
        self.assertNotEqual(first['sha256']['model.safetensors'], control['sha256']['model.safetensors'])
        self.assertEqual(first['training_updates'], 0)
        self.assertEqual(first['training_predicted_tokens'], 0)
        self.assertEqual(first['target_kind'], 'random')
        self.assertTrue(first['verification']['finite_logits'])
        self.assertLess(first['verification']['native_hf_fp32_max_difference'], 3e-5)
        self.assertEqual(verify_target(self.root / 'a'), first)
        self.assertEqual(freeze_random_target(self.root / 'a', seed=42), first)
        with self.assertRaisesRegex(ValueError, 'seed differs'):
            freeze_random_target(self.root / 'a', seed=123)

    def test_changed_weights_are_rejected_without_replacing_the_target(self):
        freeze_random_target(self.root / 'target', config=self.config)
        weights = self.root / 'target/model.safetensors'
        self.assertEqual(weights.stat().st_mode & 0o222, 0)
        weights.chmod(0o644)
        weights.write_bytes(b'corrupt weights')
        with self.assertRaisesRegex(ValueError, 'Random target changed'):
            verify_target(self.root / 'target')
        with self.assertRaisesRegex(ValueError, 'Random target changed'):
            freeze_random_target(self.root / 'target')
        self.assertEqual(weights.read_bytes(), b'corrupt weights')


if __name__ == '__main__':
    unittest.main()
