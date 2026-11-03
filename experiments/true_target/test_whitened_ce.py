"""Check the square-root metric, full-vocabulary CE, gradients, and teacher freezing."""
from types import SimpleNamespace
import unittest

import torch
from transformers import AutoModelForCausalLM, LlamaConfig

from experiments.true_target.logit_distillation import soft_cross_entropy
from experiments.true_target.native import Decoder
from experiments.true_target.whitened_ce import WhitenedLogits, WhitenedCrossEntropyLoss
from experiments.true_target.whitened_mse import WhitenedMSE, center


class WhitenedCETest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(781)

    def test_square_root_matches_dense_metric_and_preserves_vocabulary(self):
        teacher = torch.randn(4, 5, 17)*torch.linspace(.1, 3, 17)
        basis = WhitenedMSE(rank=7).fit(teacher)
        transform = WhitenedLogits(basis)
        matrix = basis.w_perp**.5*torch.eye(17) + basis.U @ torch.diag(
            basis.w.sqrt()-basis.w_perp**.5) @ basis.U.T
        metric = basis.w_perp*torch.eye(17) + basis.U @ torch.diag(
            basis.w-basis.w_perp) @ basis.U.T
        torch.testing.assert_close(matrix @ matrix, metric, rtol=2e-5, atol=2e-6)
        student = torch.randn_like(teacher, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            transformed = transform(student)
        self.assertEqual(transformed.dtype, torch.float32)
        self.assertEqual(transformed.shape, student.shape)
        torch.testing.assert_close(transformed, center(student) @ matrix, rtol=2e-6, atol=2e-6)
        delta = transformed-transform(teacher)
        torch.testing.assert_close(.5*delta.square().sum(-1).mean()/17,
                                   basis(student, teacher), rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(transform(student+torch.randn(4, 5, 1)*10),
                                   transformed, rtol=1e-5, atol=5e-6)

    def test_ce_gradient_is_full_transformed_distribution_and_teacher_is_detached(self):
        teacher = torch.randn(4, 5, 17, requires_grad=True)
        student = torch.randn(4, 5, 17, requires_grad=True)
        basis = WhitenedMSE(rank=7).fit(teacher)
        transform = WhitenedLogits(basis)
        matrix = basis.w_perp**.5*torch.eye(17) + basis.U @ torch.diag(
            basis.w.sqrt()-basis.w_perp**.5) @ basis.U.T
        loss = soft_cross_entropy(transform(student), transform(teacher))
        loss.backward()
        probabilities = transform(teacher.detach()).softmax(-1)
        q = transform(student.detach()).softmax(-1)
        expected = center((q-probabilities) @ matrix)/20
        torch.testing.assert_close(student.grad, expected, rtol=3e-5, atol=2e-7)
        self.assertIsNone(teacher.grad)
        # The optimum is the exact teacher; CE stays at its transformed entropy.
        identical = teacher.detach().clone().requires_grad_()
        same_loss = soft_cross_entropy(transform(identical), transform(teacher))
        same_loss.backward()
        entropy = -(probabilities*transform(teacher.detach()).log_softmax(-1)).sum(-1).mean()
        torch.testing.assert_close(same_loss, entropy)
        torch.testing.assert_close(identical.grad, torch.zeros_like(identical), rtol=0, atol=2e-7)

    def test_native_teacher_causal_alignment_freezing_and_microbatches(self):
        config = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                             vocab_size=17, tie_word_embeddings=False, rope_scaling=None)
        reference = AutoModelForCausalLM.from_config(config).eval()
        teacher = Decoder(config.to_dict())
        teacher.load_state_dict(reference.state_dict(), strict=True)
        before = {name: value.clone() for name, value in teacher.state_dict().items()}
        student = SimpleNamespace(model=AutoModelForCausalLM.from_config(config))
        ids = torch.randint(0, 17, (4, 16))
        with torch.no_grad():
            targets, _ = teacher(ids[:, :-1])
        basis = WhitenedMSE(rank=7).fit(targets)
        objective = WhitenedCrossEntropyLoss(teacher, basis)
        loss = objective(student, ids)
        logits = student.model(ids[:, :-1], use_cache=False).logits
        expected = soft_cross_entropy(objective.transform(logits), objective.transform(targets))
        torch.testing.assert_close(loss, expected)
        micro = torch.stack([objective(student, part) for part in ids.chunk(4)]).mean()
        torch.testing.assert_close(micro, loss, rtol=2e-6, atol=2e-7)
        changed = ids.clone()
        changed[:, -1] = (changed[:, -1]+1) % 17
        torch.testing.assert_close(objective(student, changed), loss, rtol=0, atol=0)
        loss.backward()
        optimizer = torch.optim.AdamW(student.model.parameters(), lr=.001)
        optimizer.step()
        self.assertTrue(objective.diagnostics()['teacher_frozen'])
        self.assertEqual(objective.diagnostics()['unwhitened_kl_weight'], 0)
        self.assertEqual(objective.diagnostics()['mse_weight'], 0)
        self.assertEqual(objective.diagnostics()['teacher_forward_calls'], 6)
        for name, value in teacher.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
