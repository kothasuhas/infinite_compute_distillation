"""Exact trained-weight copying, unchanged-teacher KL, and fresh student state."""
from types import SimpleNamespace
import unittest

import torch
from transformers import AutoModelForCausalLM, LlamaConfig

from configs import all_configs
from distribution import LMDistribution
from experiments.true_target.logit_distillation import LogitDistillationLoss
from experiments.true_target.native import Decoder
from experiments.true_target.spec import FROZEN, frozen_manifest
from experiments.true_target.teacher_start import copy_exact_state, initialize_from_teacher, validate_teacher_start


class TeacherStartTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(179)

    def test_exact_copy_and_zero_native_kl_with_fresh_optimizer(self):
        config = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                             vocab_size=11, tie_word_embeddings=False, rope_scaling=None)
        original = AutoModelForCausalLM.from_config(config)
        source = {name: value.clone() for name, value in original.state_dict().items()}
        student = SimpleNamespace(model=AutoModelForCausalLM.from_config(config))
        self.assertEqual(copy_exact_state(student, source), len(source))
        for name, value in student.model.state_dict().items():
            self.assertTrue(torch.equal(value, source[name]))
            self.assertNotEqual(value.data_ptr(), source[name].data_ptr())
        teacher = Decoder(config.to_dict())
        teacher.load_state_dict(source, strict=True)
        copy = Decoder(config.to_dict())
        copy.load_state_dict(student.model.state_dict(), strict=True)
        ids = torch.randint(0, 11, (4, 15))
        p = teacher(ids)[0].log_softmax(-1)
        q = copy(ids)[0].log_softmax(-1)
        self.assertTrue(torch.equal(p, q))
        self.assertEqual(float((p.exp() * (p - q)).sum(-1).mean()), 0.)
        optimizer = torch.optim.AdamW(student.model.parameters(), lr=.003, weight_decay=.1)
        self.assertEqual(len(optimizer.state), 0)
        objective = LogitDistillationLoss(teacher)
        objective(student, torch.randint(0, 11, (4, 16))).backward()
        optimizer.step()
        self.assertTrue(any(not torch.equal(value, source[name])
                            for name, value in student.model.state_dict().items()))
        for name, value in teacher.state_dict().items():
            self.assertTrue(torch.equal(value, source[name]))
        self.assertTrue(objective.diagnostics()["teacher_frozen"])

    @unittest.skipUnless((FROZEN / "manifest.json").exists(), "Optional frozen-teacher artifact not installed")
    def test_real_frozen_d8_checkpoint_copies_all_75_tensors_exactly(self):
        config = all_configs["d8"]
        try:
            manifest = frozen_manifest()
            all_configs["d8"] = type(config).from_dict(manifest["architecture"])
            student = LMDistribution("d8")
            student.distribution_init(device="cpu", seed=789, precision="mp")
            record = initialize_from_teacher(student)
            validate_teacher_start(record, manifest)
            self.assertTrue(record["exact"])
            self.assertEqual(record["tensors_compared"], 75)
            self.assertTrue(all(p.requires_grad for p in student.model.parameters()))
            self.assertEqual(frozen_manifest()["sha256"], manifest["sha256"])
        finally:
            all_configs["d8"] = config


if __name__ == "__main__":
    unittest.main()
