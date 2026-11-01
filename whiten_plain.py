"""Understanding arm: the golden recipe's distillation loss with its annealed auxiliary term
replaced by a centered-logit MSE, optionally whitened in the eigenbasis of the teacher's
centered-logit second moment (the loop's cand-005/009 auxiliary, without its depth growth
and prefix sharing, so it runs at every budget with the recipe's 1024 rows per update).

loss = H(p_T, q_S) + lambda(t) * mse_w, lambda = LAMBDA0 for the first HOLD of the updates,
then linearly to 0 at END. mse_w = 0.5 * (sum_k w_k a_k^2 + w_perp * (||D||^2 - ||a||^2)) / V
with D the vocabulary-centered logit error, a = D @ U, U the top-RANK eigenvectors of the
teacher's centered-logit second moment, w_k = c * lambda_k^-alpha (normalized so a
teacher-shaped error costs what it costs in the Euclidean MSE), w_perp their geometric mean;
alpha = 0 is the Euclidean centered-logit MSE. U and w are estimated once from the first
update's teacher logits (no extra teacher pass).
"""
import numpy as np
import torch

from experiments.true_target import native
from experiments.true_target.aux_temperature import AuxTemperatureDistillationLoss
from experiments.true_target.logit_distillation import soft_cross_entropy
from experiments.true_target.spec import FROZEN


def whitening(teacher_logits, rank, alpha):
    """Host float64: eigenbasis U (V, rank) and weights (w (rank,), w_perp) from logits (N, V)."""
    z = np.asarray(teacher_logits, dtype=np.float64)
    z = z - z.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(z.T @ z / len(z))
    values, vectors = values[::-1], vectors[:, ::-1]
    kept = values[:rank]
    w = kept ** -alpha
    w = w * kept.sum() / (w * kept).sum()
    w_perp = float(np.exp(np.log(w).mean()))
    info = {"whiten_gap": float(values[rank - 1] / max(values[rank], 1e-300)),
            "whiten_top8_share": float(kept[:8].sum() / values.sum()), "alpha": alpha}
    return vectors[:, :rank].copy(), w, w_perp, info


class WhitenedMseAuxLoss(AuxTemperatureDistillationLoss):
    def __init__(self, updates, lambda0, alpha, rank=511, hold=0.5, end=0.8):
        super().__init__(updates, lambda0, 2.0, hold, end)
        self.alpha, self.rank = alpha, rank
        self.basis = None

    def weighted_mse(self, student_logits, teacher_logits):
        delta = student_logits.float() - teacher_logits.detach().float()
        delta = delta - delta.mean(dim=-1, keepdim=True)
        a = delta @ self.basis
        inside = (self.w_minus_perp * a.square()).sum(dim=-1)
        return (0.5 * (self.w_perp * delta.square().sum(dim=-1) + inside) / delta.shape[-1]).mean()

    def __call__(self, student, input_ids):
        if self.teacher is None:
            self.teacher = native.load_decoder(FROZEN, device=input_ids.device)
        self.teacher.eval()
        prefixes = input_ids[:, :-1]
        with torch.no_grad():
            teacher_logits, cache = self.teacher(prefixes)
            del cache
        if self.basis is None:
            flat = teacher_logits.detach().float().reshape(-1, teacher_logits.shape[-1]).cpu().numpy()
            basis, w, w_perp, info = whitening(flat, self.rank, self.alpha)
            print("whitened mse aux:", info, flush=True)
            self.basis = torch.as_tensor(basis, dtype=torch.float32).to(input_ids.device)
            self.w_minus_perp = torch.as_tensor(w - w_perp, dtype=torch.float32).to(input_ids.device)
            self.w_perp = w_perp
        logits = student.model(input_ids=prefixes, use_cache=False).logits
        loss = soft_cross_entropy(logits, teacher_logits)
        lam = self.weight(self.calls)
        if lam > 0:
            loss = loss + lam * self.weighted_mse(logits, teacher_logits)
        self.calls += 1
        self.positions += prefixes.numel()
        return loss
