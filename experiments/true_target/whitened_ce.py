"""Cross-entropy between teacher and student softmaxes of whitened logits."""
from pathlib import Path
import math

import torch

from experiments.true_target import native, whitened_mse
from experiments.true_target.logit_distillation import LogitDistillationLoss, soft_cross_entropy
from experiments.true_target.spec import (
    BATCH, FROZEN, PAYLOAD, VOCAB, WHITENED_CE_OBJECTIVE, digest,
)

OBJECTIVE = WHITENED_CE_OBJECTIVE


class WhitenedLogits:
    """Apply the symmetric square root of the existing fixed MSE metric."""
    def __init__(self, basis):
        self.U = basis.U.detach()
        self.sqrt_perp = math.sqrt(basis.w_perp)
        self.sqrt_weight_minus_perp = basis.w.detach().sqrt() - self.sqrt_perp

    def __call__(self, logits):
        # A = sqrt(w_perp) I + U diag(sqrt(w)-sqrt(w_perp)) U.T.
        # Preserve vocabulary coordinates; do not softmax just the K projections.
        with torch.autocast(logits.device.type, enabled=False):
            z = whitened_mse.center(logits.float())
            return self.sqrt_perp*z + ((z @ self.U)*self.sqrt_weight_minus_perp) @ self.U.T


def provenance():
    return dict(name=OBJECTIVE, temperature=1.0, vocabulary=VOCAB,
                rank=whitened_mse.RANK, alpha=1.0,
                objective='H(softmax(A centered_teacher_logits), softmax(A centered_student_logits))',
                transform='symmetric sqrt of normalized whitened-MSE metric; full vocabulary',
                whitening_basis='same first-effective-batch basis as whitened MSE',
                fit_sequences=BATCH, fit_positions=BATCH*PAYLOAD,
                projection='FP32 outside autocast', coefficient=1.0, auxiliary_schedule='none',
                unwhitened_kl_weight=0.0, mse_weight=0.0, hard_label_weight=0.0,
                teacher_inference='native PyTorch, BF16 autocast, FP32 softmax',
                source_sha256=digest(Path(__file__)), native_sha256=digest(Path(native.__file__)),
                basis_source_sha256=digest(Path(whitened_mse.__file__)))


class WhitenedCrossEntropyLoss(LogitDistillationLoss):
    def __init__(self, teacher=None, basis=None):
        super().__init__(teacher)
        self.transform = WhitenedLogits(basis) if basis is not None else None
        self.basis_info = None

    def __call__(self, student, input_ids):
        if self.teacher is None:
            self.teacher = native.load_decoder(FROZEN, device=input_ids.device)
        self.teacher.eval()
        if self.transform is None:
            basis, self.basis_info = whitened_mse.ensure_basis(self.teacher, input_ids.device)
            self.transform = WhitenedLogits(basis)
        prefixes = input_ids[:, :-1]
        with torch.no_grad():
            teacher_logits, cache = self.teacher(prefixes)
            del cache
            transformed_teacher = self.transform(teacher_logits)
        student_logits = student.model(input_ids=prefixes, use_cache=False).logits
        transformed_student = self.transform(student_logits)
        loss = soft_cross_entropy(transformed_student, transformed_teacher)
        self.calls += 1
        self.positions += prefixes.numel()
        return loss

    def diagnostics(self):
        return dict(super().diagnostics(), whitening=self.basis_info,
                    objective=OBJECTIVE, coefficient=1.0,
                    unwhitened_kl_weight=0.0, mse_weight=0.0)
