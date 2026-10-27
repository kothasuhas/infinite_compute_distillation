"""MuonH routing, Hyperball/Adam parity, group schedule, and continuation."""
import copy
import unittest

import torch

from experiments.true_target.assignment2_hyperball import AdamH, ADAMH_DEFAULT_ADAM_LR_RATIO
from experiments.true_target.muonh import build_optimizer, provenance
from lr_schedules import build_scheduler


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(32, 8)
        self.hidden = torch.nn.Linear(8, 16)
        self.norm = torch.nn.LayerNorm(16)
        self.lm_head = torch.nn.Linear(16, 32, bias=False)


class MuonHTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(179)

    def optimizer(self, model):
        return build_optimizer(model, "muonh", .01, 0., .9, .95)

    def test_routing_and_provenance(self):
        model = Toy()
        opt, metadata = self.optimizer(model)
        self.assertTrue(provenance()["source_sha256"])
        self.assertEqual(metadata["routing"]["hidden.weight"], "muonh")
        self.assertEqual(metadata["routing"]["lm_head.weight"], "adamh")
        self.assertEqual(metadata["routing"]["embed_tokens.weight"], "adam")
        self.assertEqual(metadata["routing"]["norm.weight"], "adam")
        ids = [id(p) for group in opt.param_groups for p in group["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters()})
        with self.assertRaises(ValueError):
            build_optimizer(model, "muonh", .01, .1, .9, .95)

    def test_norms_head_adamh_and_auxiliary_adam_parity(self):
        model = Toy()
        opt, _ = self.optimizer(model)
        head = torch.nn.Parameter(model.lm_head.weight.detach().clone())
        head_opt = AdamH([dict(params=[head], mode="adamh", lr=.01)], betas=(.9, .95), eps=1e-8)
        fallback = next(group for group in opt.param_groups if group["mode"] == "adam")
        clones = [torch.nn.Parameter(p.detach().clone()) for p in fallback["params"]]
        adam = torch.optim.Adam(clones, lr=fallback["lr"], betas=(.9, .95), eps=1e-8, foreach=False)
        original = [p.norm().item() for p in (model.hidden.weight, model.lm_head.weight)]
        for _ in range(5):
            for p in model.parameters():
                p.grad = torch.randn_like(p)
            head.grad = model.lm_head.weight.grad.clone()
            for p, q in zip(fallback["params"], clones):
                q.grad = p.grad.clone()
            opt.step()
            head_opt.step()
            adam.step()
        for p, norm in zip((model.hidden.weight, model.lm_head.weight), original):
            self.assertAlmostEqual(p.norm().item(), norm, places=5)
        torch.testing.assert_close(model.lm_head.weight, head, rtol=2e-6, atol=2e-7)
        for p, q in zip(fallback["params"], clones):
            torch.testing.assert_close(p, q, rtol=2e-6, atol=2e-7)

    def test_schedule_ratio_and_exact_continuation(self):
        model = Toy()
        opt, _ = self.optimizer(model)
        schedule = build_scheduler(opt, "cos", 2, 12)
        for _ in range(4):
            for p in model.parameters():
                p.grad = torch.randn_like(p)
            opt.step()
            schedule.step()
            lr = next(g["lr"] for g in opt.param_groups if g["mode"] == "muonh")
            for group in opt.param_groups:
                expected = lr * ADAMH_DEFAULT_ADAM_LR_RATIO if group["mode"] == "adam" else lr
                self.assertAlmostEqual(group["lr"], expected)
        replica = copy.deepcopy(model)
        resumed, _ = self.optimizer(replica)
        resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
        for _ in range(3):
            for p, q in zip(model.parameters(), replica.parameters()):
                p.grad = torch.randn_like(p)
                q.grad = p.grad.clone()
            opt.step()
            resumed.step()
        for p, q in zip(model.parameters(), replica.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
