"""Samples-only distillation: train on teacher-sampled rows with their sampled next tokens as
hard labels; no teacher logits, weights or forward passes.

loss = NLL(q_S, y) + lambda(t) * aux, lambda = LAMBDA0 for the first HOLD of the updates, then
linearly to 0 at END (the golden recipe's schedule); the final objective is plain NLL, whose
expectation over the sampled labels is KL(p_T || q_S) + H(p_T).

The auxiliary is a preconditioned copy of the NLL's own logit gradient g = q - e_y: it adds
lambda * P g to the gradient with respect to the logits (a surrogate with a detached
coefficient; its value is not added to the loss). E[g] = q - p_T, so every P keeps the
minimizer (q = p_T) and changes only the conditioning:
  - GAMMA (tail reweighting): g_j <- (q_j - [y = j]) / max(q_j, FLOOR)^GAMMA, recentered.
    E[g_j] ~ q_j^(1-GAMMA) (z_S - z_T)_j near the optimum: GAMMA = 1 is the logit-space natural
    gradient (the Euclidean centered-logit MSE's direction), 0 is the NLL.
  - DAMP: w_k ~ (lambda_k + lambda_DAMP)^-ALPHA, a damped whitening that equalizes only the
    directions above the damping eigenvalue (bounded noise amplification).
  - ALPHA (self-whitening): P = U diag(w) U^T + w_perp (I - U U^T), with U the top-RANK
    eigenvectors of the student's own centered-logit second moment (A S A^T, A the vocabulary-
    centered head, S the final hidden states' second moment on the current batch), refreshed
    every REFRESH updates; w_k = lambda_k^-ALPHA normalized so sum w_k lambda_k = sum lambda_k,
    w_perp their geometric mean (whiten_plain.py's weights, with the student in place of the
    teacher).
"""
import numpy as np
import torch
from torch.nn import functional as F

import accelerator


def self_whitening(head, second_moment, rank, alpha, floor, damp=None):
    """Host float64: U (V, rank), w (rank,), w_perp from the head (V, d) and S (d, d).
    damp: index k of the eigenvalue tau = lambda_k added before weighting
    (w ~ (lambda + tau)^-alpha: only directions above tau are equalized)."""
    head = np.asarray(head, dtype=np.float64)
    head = head - head.mean(axis=0, keepdims=True)
    s_values, s_vectors = np.linalg.eigh(np.asarray(second_moment, dtype=np.float64))
    root = (s_vectors * np.sqrt(np.clip(s_values, 0, None))) @ s_vectors.T
    u, singular, _ = np.linalg.svd(head @ root, full_matrices=False)
    values = singular ** 2
    kept = np.maximum(values[:rank], floor * values[0])
    w = (kept + (values[damp] if damp is not None else 0.0)) ** -alpha
    w = w * kept.sum() / (w * kept).sum()
    w_perp = float(np.exp(np.log(w).mean()))
    info = {"top8_share": float(values[:8].sum() / values.sum()), "lambda_0": float(values[0]),
            "lambda_last": float(values[rank - 1]), "w_max_over_w_min": float(w.max() / w.min())}
    return u[:, :rank].copy(), w, w_perp, info


class SampleNllLoss:
    def __init__(self, updates, lambda0=0.0, alpha=None, gamma=0.0, hold=0.5, end=0.8,
                 rank=511, refresh=100, floor=1e-5, q_floor=1e-4, damp=None):
        self.updates, self.lambda0, self.alpha, self.gamma = updates, lambda0, alpha, gamma
        self.hold, self.end, self.rank, self.refresh = hold, end, rank, refresh
        self.floor, self.q_floor, self.damp = floor, q_floor, damp
        self.calls = 0
        self.positions = 0
        self.basis = None
        self.info = {}

    def weight(self, step):
        fraction = step / max(1, self.updates)
        if fraction <= self.hold:
            return self.lambda0
        if fraction >= self.end:
            return 0.0
        return self.lambda0 * (self.end - fraction) / (self.end - self.hold)

    def __call__(self, student, input_ids):
        prefixes, labels = input_ids[:, :-1], input_ids[:, 1:]
        lam = self.weight(self.calls)
        model = student.model
        hidden = model.model(input_ids=prefixes, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden).float()
        vocab = logits.shape[-1]
        flat = logits.reshape(-1, vocab)
        loss = F.cross_entropy(flat, labels.reshape(-1))
        if lam > 0:
            # Float32 statistics (the step runs under bf16 autocast; numpy has no bf16).
            with torch.no_grad(), torch.autocast(accelerator.device_type(), enabled=False):
                if self.alpha is not None and (self.basis is None or self.calls % self.refresh == 0):
                    h = hidden.detach().float().reshape(-1, hidden.shape[-1])
                    moment = (h.T @ h / h.shape[0]).cpu().numpy()
                    head = model.lm_head.weight.detach().float().cpu().numpy()
                    basis, w, w_perp, info = self_whitening(head, moment, self.rank, self.alpha, self.floor, self.damp)
                    if self.basis is None or self.calls % (10 * self.refresh) == 0:
                        print(f"self-whitening at update {self.calls}: {info}", flush=True)
                    self.info = info
                    device = logits.device
                    self.basis = torch.as_tensor(basis, dtype=torch.float32).to(device)
                    self.w_minus_perp = torch.as_tensor(w - w_perp, dtype=torch.float32).to(device)
                    self.w_perp = w_perp
                q = F.softmax(flat.detach(), dim=-1)
                g = q - F.one_hot(labels.reshape(-1), vocab).float()
                if self.gamma:
                    g = g / q.clamp_min(self.q_floor) ** self.gamma
                    g = g - g.mean(dim=-1, keepdim=True)
                if self.alpha is not None:
                    g = self.w_perp * g + ((g @ self.basis) * self.w_minus_perp) @ self.basis.T
            surrogate = (flat * g).sum() / flat.shape[0]
            loss = loss + lam * (surrogate - surrogate.detach())
        self.calls += 1
        self.positions += prefixes.numel()
        return loss
