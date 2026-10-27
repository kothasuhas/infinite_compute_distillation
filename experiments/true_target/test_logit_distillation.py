"""Check full-distribution gradients, causal alignment, and the frozen teacher."""
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, LlamaConfig

from experiments.true_target.logit_distillation import LogitDistillationLoss, soft_cross_entropy
from experiments.true_target.native import Decoder


class LogitDistillationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(179)

    def test_full_distribution_gradient_and_kl_identity(self):
        student = torch.randn(2, 15, 11, requires_grad=True)
        teacher = torch.randn(2, 15, 11, requires_grad=True)
        loss = soft_cross_entropy(student, teacher)
        loss.backward()
        p = teacher.detach().softmax(-1)
        q = student.detach().softmax(-1)
        torch.testing.assert_close(student.grad, (q - p) / 30, rtol=2e-6, atol=2e-8)
        self.assertIsNone(teacher.grad)
        entropy = -(p * teacher.detach().log_softmax(-1)).sum(-1).mean()
        kl = F.kl_div(student.detach().log_softmax(-1), p, reduction="none").sum(-1).mean()
        torch.testing.assert_close(loss.detach() - entropy, kl, rtol=2e-6, atol=2e-7)
        # Identical distributions have zero student gradient, despite nonzero entropy.
        identical = teacher.detach().clone().requires_grad_()
        soft_cross_entropy(identical, teacher).backward()
        torch.testing.assert_close(identical.grad, torch.zeros_like(identical), rtol=0, atol=2e-8)

    def test_native_teacher_alignment_freezing_and_microbatch_reduction(self):
        config = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                             vocab_size=11, tie_word_embeddings=False, rope_scaling=None)
        reference = AutoModelForCausalLM.from_config(config).eval()
        teacher = Decoder(config.to_dict())
        teacher.load_state_dict(reference.state_dict(), strict=True)
        before = {name: tensor.clone() for name, tensor in teacher.state_dict().items()}
        student = SimpleNamespace(model=AutoModelForCausalLM.from_config(config))
        ids = torch.randint(0, 11, (4, 16))
        ids[:, 0] = 1
        objective = LogitDistillationLoss(teacher)
        loss = objective(student, ids)
        # Full causal sequences and the prefix-only implementation must agree.
        with torch.no_grad():
            p = reference(input_ids=ids, use_cache=False).logits[:, :-1].softmax(-1)
        log_q = student.model(input_ids=ids, use_cache=False).logits[:, :-1].log_softmax(-1)
        expected = -(p * log_q).sum(-1).mean()
        torch.testing.assert_close(loss, expected, rtol=2e-6, atol=2e-7)
        # The final sampled token is a label only and must not affect this soft loss.
        changed = ids.clone()
        changed[:, -1] = (changed[:, -1] + 1) % 11
        torch.testing.assert_close(objective(student, changed), loss, rtol=0, atol=0)
        chunks = [objective(student, chunk) for chunk in ids.chunk(4)]
        torch.testing.assert_close(torch.stack(chunks).mean(), loss)
        optimizer = torch.optim.AdamW(student.model.parameters(), lr=.003)
        loss.backward()
        optimizer.step()
        self.assertTrue(objective.diagnostics()["teacher_frozen"])
        self.assertEqual(objective.diagnostics()["teacher_forward_calls"], 6)
        self.assertEqual(objective.diagnostics()["supervised_positions"], 3 * 4 * 15)
        for name, tensor in teacher.state_dict().items():
            torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
