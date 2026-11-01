"""Understanding arm (white box: the teacher's hidden states, not a loop candidate): the
golden recipe's loss (aux_temperature.py) plus an annealed per-layer cosine agreement term.

The teacher's residual stream after each of its 8 blocks comes from the same teacher forward
that produces the soft targets; the student's from forward hooks on its decoder layers
during its training pass. Loss = aux-temperature loss + lambda(t) * mean_{l, positions
1..14} (1 - cos(h_s^l, h_t^l)), lambda decaying linearly from LAMBDA0 to 0 at ANNEAL of the
updates, so the final objective is the recipe's. Tests whether guiding the student into the
teacher's representation basis early removes the from-scratch floor (docs: the floor is the
student settling in its own unit arrangement).
"""
import torch
from torch.nn import functional as F

from experiments.true_target import native
from experiments.true_target.aux_temperature import AuxTemperatureDistillationLoss, tempered_kl
from experiments.true_target.logit_distillation import soft_cross_entropy
from experiments.true_target.spec import FROZEN


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


class LayerCosineAuxLoss(AuxTemperatureDistillationLoss):
    def __init__(self, updates, lambda0, temperature, cosine0, anneal):
        super().__init__(updates, lambda0, temperature)
        self.cosine0, self.anneal = cosine0, anneal
        self._student_hooked = self._teacher_hooked = None
        self._teacher_states, self._student_states = [], []
        self._capture = False

    def cosine_weight(self, step):
        end = self.anneal * self.updates
        return self.cosine0 * max(0.0, 1.0 - step / end) if end > 0 else 0.0

    def _collector(self, states):
        def hook(_module, _inputs, output):
            if self._capture:
                states.append(_hidden(output))
        return hook

    def __call__(self, student, input_ids):
        if self.teacher is None:
            self.teacher = native.load_decoder(FROZEN, device=input_ids.device)
        if self._teacher_hooked is not self.teacher:
            for block in self.teacher.model.layers:
                block.register_forward_hook(self._collector(self._teacher_states))
            self._teacher_hooked = self.teacher
        if self._student_hooked is not student:
            for layer in student.model.model.layers:
                layer.register_forward_hook(self._collector(self._student_states))
            self._student_hooked = student
        self.teacher.eval()
        prefixes = input_ids[:, :-1]
        mu = self.cosine_weight(self.calls)
        self._teacher_states.clear()
        self._student_states.clear()
        self._capture = mu > 0
        with torch.no_grad():
            teacher_logits, cache = self.teacher(prefixes)
            del cache
        logits = student.model(input_ids=prefixes, use_cache=False).logits
        self._capture = False
        teacher_states, student_states = list(self._teacher_states), list(self._student_states)
        self._teacher_states.clear()
        self._student_states.clear()
        loss = soft_cross_entropy(logits, teacher_logits)
        lam = self.weight(self.calls)
        if lam > 0:
            loss = loss + lam * self.temperature ** 2 * tempered_kl(logits, teacher_logits, self.temperature)
        if mu > 0:
            if len(student_states) != len(teacher_states) or not teacher_states:
                raise RuntimeError(f"{len(student_states)} student vs {len(teacher_states)} teacher states")
            cosine = torch.stack([
                F.cosine_similarity(s[:, 1:].float(), t[:, 1:].float().detach(), dim=-1).mean()
                for s, t in zip(student_states, teacher_states)
            ]).mean()
            loss = loss + mu * (1.0 - cosine)
        self.calls += 1
        self.positions += prefixes.numel()
        return loss
