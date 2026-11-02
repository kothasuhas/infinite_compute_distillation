"""Whitening metric, gradients, shift invariance, and optimizer-step scheduling."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, LlamaConfig

from experiments.true_target.native import Decoder
from experiments.true_target.whitened_mse import (
    WhitenedMSE, WhitenedDistillationLoss, aux_weight, center, kl,
)


class WhitenedMSETest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(231)

    def test_dense_metric_and_gradient_shift_invariance(self):
        teacher = (torch.randn(4, 5, 17) * torch.linspace(.1, 3, 17)).requires_grad_()
        student = torch.randn_like(teacher, requires_grad=True)
        aux = WhitenedMSE(rank=7).fit(teacher)
        eye = torch.eye(17)
        metric = aux.U @ torch.diag(aux.w) @ aux.U.T + aux.w_perp * (eye-aux.U @ aux.U.T)
        d = center(student) - center(teacher.detach())
        explicit = .5 * torch.einsum('...i,ij,...j->...', d, metric, d).mean() / 17
        actual = aux(student, teacher)
        torch.testing.assert_close(actual, explicit, rtol=1e-6, atol=1e-6)
        gradient = torch.autograd.grad(explicit, student)[0]
        actual.backward()
        torch.testing.assert_close(student.grad, gradient, rtol=2e-5, atol=1e-7)
        self.assertIsNone(teacher.grad)
        shifted = aux(student.detach()+torch.randn(4, 5, 1)*10,
                      teacher.detach()+torch.randn(4, 5, 1)*10)
        torch.testing.assert_close(shifted, actual, rtol=1e-6, atol=1e-6)
        identical = teacher.detach().clone().requires_grad_()
        zero = aux(identical, teacher)
        zero.backward()
        self.assertEqual(zero.item(), 0)
        torch.testing.assert_close(identical.grad, torch.zeros_like(identical), rtol=0, atol=0)
        self.assertGreater(torch.linalg.eigvalsh(metric).min().item(), 0)

    def test_streamed_full_batch_fit_scale_and_serialization(self):
        logits = torch.randn(12, 3, 17) * torch.linspace(.1, 3, 17)
        full = WhitenedMSE(rank=7).fit(logits)
        chunks = WhitenedMSE(rank=7).fit_batches(logits.chunk(4))
        self.assertEqual(chunks.positions, 36)
        self.assertEqual(chunks.rank, 7)
        torch.testing.assert_close(chunks.eigenvalues, full.eigenvalues)
        # Eigenvector signs are arbitrary; compare the induced quadratic metric.
        student = torch.randn_like(logits)
        torch.testing.assert_close(chunks(student, logits), full(student, logits))
        torch.testing.assert_close((chunks.w.double()*chunks.eigenvalues).sum(),
                                   chunks.eigenvalues.sum(), rtol=1e-6, atol=1e-7)
        self.assertAlmostEqual(chunks.w.log().mean().exp().item(), chunks.w_perp, places=5)
        restored = WhitenedMSE.from_state_dict(chunks.state_dict())
        torch.testing.assert_close(restored(student, logits), chunks(student, logits), rtol=0, atol=0)
        # Whitened loss equals the scaled squared Mahalanobis distance above;
        # it is distinct from KL even though both vanish at the teacher.
        self.assertNotAlmostEqual(kl(student, logits).item(), chunks(student, logits).item())

    def test_schedule_uses_zero_based_optimizer_fraction(self):
        self.assertEqual(aux_weight(0, 100), 4)
        self.assertEqual(aux_weight(50, 100), 4)
        self.assertAlmostEqual(aux_weight(65, 100), 2)
        self.assertEqual(aux_weight(80, 100), 0)
        self.assertEqual(aux_weight(99, 100), 0)

    def test_tiny_models_frozen_teacher_and_ablations(self):
        config = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                             vocab_size=17, tie_word_embeddings=False, rope_scaling=None)
        reference = AutoModelForCausalLM.from_config(config).eval()
        teacher = Decoder(config.to_dict())
        teacher.load_state_dict(reference.state_dict(), strict=True)
        before = {k: v.clone() for k, v in teacher.state_dict().items()}
        student = SimpleNamespace(model=AutoModelForCausalLM.from_config(config))
        ids = torch.randint(0, 17, (4, 16))
        with torch.no_grad():
            targets, _ = teacher(ids[:, :-1])
        aux = WhitenedMSE(rank=7).fit(targets)
        scheduled = WhitenedDistillationLoss('kl_whitened_mse_scheduled', teacher, aux)
        scheduled.set_progress(65, 100)
        loss = scheduled(student, ids)
        logits = student.model(ids[:, :-1], use_cache=False).logits
        torch.testing.assert_close(loss, kl(logits, targets)+2*aux(logits, targets))
        micro = torch.stack([scheduled(student, chunk) for chunk in ids.chunk(4)]).mean()
        torch.testing.assert_close(micro, loss, rtol=1e-6, atol=1e-8)
        self.assertAlmostEqual(scheduled.multiplier, 2)
        scheduled.set_progress(80, 100)
        with patch.object(WhitenedMSE, '__call__', side_effect=AssertionError('inactive MSE')):
            torch.testing.assert_close(scheduled(student, ids), kl(logits, targets))
        pure = WhitenedDistillationLoss('whitened_mse_only', teacher, aux)
        pure.set_progress(99, 100)
        with patch('experiments.true_target.whitened_mse.kl', side_effect=AssertionError('KL in MSE-only')):
            pure_loss = pure(student, ids)
            torch.testing.assert_close(pure_loss, aux(logits, targets))
            pure_loss.backward()
        fixed = WhitenedDistillationLoss('kl_whitened_mse_fixed', teacher, aux)
        fixed.set_progress(99, 100)
        self.assertEqual(fixed.multiplier, 4)
        torch.testing.assert_close(fixed(student, ids), kl(logits, targets)+4*aux(logits, targets))
        self.assertTrue(pure.diagnostics()['teacher_frozen'])
        changed = ids.clone()
        changed[:, -1] = (changed[:, -1]+1) % 17
        torch.testing.assert_close(fixed(student, changed), fixed(student, ids), rtol=0, atol=0)
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
