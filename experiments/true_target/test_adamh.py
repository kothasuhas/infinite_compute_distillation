"""Assignment 2 provenance, routing, Adam parity, and checkpoint continuation."""
import copy
import unittest

import torch

from experiments.true_target.adamh import build_optimizer, provenance
from experiments.true_target.assignment2_hyperball import ADAMH_DEFAULT_ADAM_LR_RATIO
from lr_schedules import build_scheduler


class AdamHTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(179)

    def model(self):
        return torch.nn.Sequential(torch.nn.Embedding(32, 8), torch.nn.Linear(8, 8),
                                   torch.nn.LayerNorm(8), torch.nn.Linear(8, 32, bias=False))

    def optimizer(self, model):
        return build_optimizer(model, "adamh", .003, 0., .9, .95)[0]

    def test_source_and_parameter_routing(self):
        self.assertTrue(provenance()["source_commit"])
        model = self.model()
        opt = self.optimizer(model)
        ids = [id(p) for group in opt.param_groups for p in group["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters()})
        matrices = {id(p) for p in opt.param_groups[0]["params"]}
        self.assertEqual(matrices, {id(model[1].weight), id(model[3].weight)})
        with self.assertRaises(ValueError):
            build_optimizer(model, "adamh", .003, .1, .9, .95)

    def test_matrix_norms_and_adam_fallback_parity(self):
        model = self.model()
        opt = self.optimizer(model)
        matrices = opt.param_groups[0]["params"]
        norms = [p.norm().item() for p in matrices]
        fallback = opt.param_groups[1]
        clones = [torch.nn.Parameter(p.detach().clone()) for p in fallback["params"]]
        adam = torch.optim.Adam(clones, lr=fallback["lr"], betas=(.9, .95), eps=1e-8, foreach=False)
        for _ in range(8):
            for p in model.parameters():
                p.grad = torch.randn_like(p)
            for p, q in zip(fallback["params"], clones):
                q.grad = p.grad.clone()
            opt.step()
            adam.step()
        for p, norm in zip(matrices, norms):
            self.assertAlmostEqual(p.norm().item(), norm, places=5)
        for p, q in zip(fallback["params"], clones):
            torch.testing.assert_close(p, q, rtol=2e-6, atol=2e-7)

    def test_cosine_preserves_group_ratio_and_resume_is_exact(self):
        model = self.model()
        opt = self.optimizer(model)
        scheduler = build_scheduler(opt, "cos", warmup_steps=2, total_steps=12)
        for _ in range(5):
            for p in model.parameters():
                p.grad = torch.randn_like(p)
            opt.step()
            scheduler.step()
            if opt.param_groups[0]["lr"]:
                self.assertAlmostEqual(opt.param_groups[1]["lr"] / opt.param_groups[0]["lr"],
                                       ADAMH_DEFAULT_ADAM_LR_RATIO)
        resumed = copy.deepcopy(model)
        resumed_opt = self.optimizer(resumed)
        resumed_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
        for _ in range(3):
            for p, q in zip(model.parameters(), resumed.parameters()):
                p.grad = torch.randn_like(p)
                q.grad = p.grad.clone()
            opt.step()
            resumed_opt.step()
        for p, q in zip(model.parameters(), resumed.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
