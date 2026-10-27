"""Full-vocabulary, temperature-one distillation on fixed teacher-sampled prefixes."""
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.true_target import native
from experiments.true_target.spec import FROZEN, VOCAB, digest

OBJECTIVE = "teacher_cross_entropy"


def provenance():
    return dict(name=OBJECTIVE, temperature=1.0, vocabulary=VOCAB,
                reduction="mean over all sequences and their 15 next-token positions",
                hard_label_weight=0.0, teacher_inference="native PyTorch, BF16 autocast, FP32 softmax",
                source_sha256=digest(Path(__file__)), native_sha256=digest(Path(native.__file__)))


def soft_cross_entropy(student_logits, teacher_logits):
    """Average H(p_teacher, q_student); the teacher is always detached."""
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 3:
        raise ValueError("Aligned student and teacher logits must have shape [batch, positions, vocabulary]")
    probabilities = F.softmax(teacher_logits.detach().float(), dim=-1)
    log_q = F.log_softmax(student_logits.float(), dim=-1)
    return -(probabilities * log_q).sum(dim=-1).mean()


class LogitDistillationLoss:
    """The teacher stays outside the student module and optimizer parameter tree."""
    def __init__(self, teacher=None):
        self.teacher = teacher
        if teacher is not None:
            teacher.requires_grad_(False).eval()
        self.calls = 0
        self.positions = 0

    def __call__(self, student, input_ids):
        if self.teacher is None:
            self.teacher = native.load_decoder(FROZEN, device=input_ids.device)
        self.teacher.eval()
        prefixes = input_ids[:, :-1]
        # no_grad (rather than inference_mode) permits the resulting soft targets
        # to be saved by the student's backward pass.
        with torch.no_grad():
            teacher_logits, cache = self.teacher(prefixes)
            del cache
        logits = student.model(input_ids=prefixes, use_cache=False).logits
        loss = soft_cross_entropy(logits, teacher_logits)
        self.calls += 1
        self.positions += prefixes.numel()
        return loss

    def diagnostics(self):
        teacher = self.teacher
        return dict(teacher_forward_calls=self.calls, supervised_positions=self.positions,
                    teacher_frozen=teacher is not None and not teacher.training
                                   and all(not p.requires_grad and p.grad is None for p in teacher.parameters()))
