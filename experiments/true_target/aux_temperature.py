"""Logit distillation plus an annealed auxiliary high-temperature KL term (task t015).

loss = H(p_T, q_S) + lambda(t) * T^2 * KL(softmax(z_T/T) || softmax(z_S/T)), on the same
teacher and student logits (no extra forward passes). lambda(t) = lambda0 for the first
HOLD of the updates, then decays linearly to 0 at END; the final objective is exact.
"""
import torch
from torch.nn import functional as F

from experiments.true_target import native
from experiments.true_target.logit_distillation import LogitDistillationLoss, soft_cross_entropy
from experiments.true_target.spec import FROZEN


def tempered_kl(student_logits, teacher_logits, temperature):
    """Average KL(softmax(z_T/T) || softmax(z_S/T)) over positions."""
    log_p = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)
    log_q = F.log_softmax(student_logits.float() / temperature, dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()


class AuxTemperatureDistillationLoss(LogitDistillationLoss):
    def __init__(self, updates, lambda0, temperature=2.0, hold=0.5, end=0.8, teacher=None):
        super().__init__(teacher)
        self.updates, self.lambda0, self.temperature = updates, lambda0, temperature
        self.hold, self.end = hold, end

    def weight(self, step):
        fraction = step / max(1, self.updates)
        if fraction <= self.hold:
            return self.lambda0
        if fraction >= self.end:
            return 0.0
        return self.lambda0 * (self.end - fraction) / (self.end - self.hold)

    def __call__(self, student, input_ids):
        if self.teacher is None:
            self.teacher = native.load_decoder(FROZEN, device=input_ids.device)
        self.teacher.eval()
        prefixes = input_ids[:, :-1]
        with torch.no_grad():
            teacher_logits, cache = self.teacher(prefixes)
            del cache
        logits = student.model(input_ids=prefixes, use_cache=False).logits
        loss = soft_cross_entropy(logits, teacher_logits)
        # One call per update (one microbatch per update in this recipe).
        lam = self.weight(self.calls)
        if lam > 0:
            loss = loss + lam * self.temperature ** 2 * tempered_kl(logits, teacher_logits, self.temperature)
        self.calls += 1
        self.positions += prefixes.numel()
        return loss
