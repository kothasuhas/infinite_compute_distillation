"""N3 / R2 (research_plan v12.12): a co-trained discriminator as the samples-estimable whitened-MSE target.

Student loss per call: plain next-token NLL on the row's own label (an unconditional T=1 teacher sample) plus an
annealed whitened-MSE auxiliary toward z_S + r(x), i.e. with the error z_S - z_T estimated by -r(x):
    loss = NLL + lam(t) * <g, z_S> / positions,  g = whiten(center(-r)) / V   (r detached)
with the student's own whitening metric (alpha, rank 511, refreshed every `refresh` calls from the batch) and the
whitened-MSE schedule of c-wide4 (lambda0 until `hold`, linearly to 0 at `end`).

The discriminator D: a full copy of the student's decoder, built from the student's weights at the first call,
with a fresh zero-initialized head r(x) in R^V. It trains continuously (its own Adam, one step per call) by NCE:
positive = the row's label, negatives = M tokens drawn from the current student's q at the same prefix (detached);
the optimum is r = log(p / (M q)) + const, so center(r) estimates center(z_T - z_S). D is not reset to the
student's weights during training: a reset would discard D's learned log-ratio features every k updates and
restart its head from a stale fit, while continuous training lets D track the moving student (its negatives
always come from the current q), so it is the stabler choice.

No teacher probabilities in training. Diagnostics only (logged, never used): every `diag_every` calls, on a fixed
held-out batch, the per-position cosine of center(r) with center(log p - log q) from the teacher's logits."""
import numpy as np
import torch
from torch.nn import functional as F

import accelerator


def self_whitening(head, second_moment, rank, alpha, floor):
    """As ratio_whiten.self_whitening (58469c3)."""
    head = np.asarray(head, dtype=np.float64)
    head = head - head.mean(axis=0, keepdims=True)
    s_values, s_vectors = np.linalg.eigh(np.asarray(second_moment, dtype=np.float64))
    root = (s_vectors * np.sqrt(np.clip(s_values, 0, None))) @ s_vectors.T
    u, singular, _ = np.linalg.svd(head @ root, full_matrices=False)
    values = singular ** 2
    kept = np.maximum(values[:rank], floor * values[0])
    w = kept ** -alpha
    w = w * kept.sum() / (w * kept).sum()
    w_perp = float(np.exp(np.log(w).mean()))
    return u[:, :rank].copy(), w, w_perp


class DiscCotrainLoss:
    def __init__(self, updates, lambda0=4.0, alpha=1.0, hold=0.5, end=0.8, negatives=32, d_lr=1e-4, head_lr=3e-4,
                 rank=511, refresh=100, floor=1e-5, micro=1, diag_rows=256, diag_every=200, diag_ids=None):
        self.updates, self.lambda0, self.alpha, self.hold, self.end = updates, lambda0, alpha, hold, end
        self.negatives, self.d_lr, self.head_lr = negatives, d_lr, head_lr
        self.rank, self.refresh, self.floor, self.micro = rank, refresh, floor, micro
        self.diag_every, self.diag_ids = diag_every, diag_ids
        self.disc = self.head = self.opt = self.teacher = None
        self.basis = None
        self.calls = 0
        self.positions = 0
        self.teacher_positions = 0

    def weight(self, update):
        fraction = update / max(1, self.updates)
        if fraction < self.hold:
            return self.lambda0
        if fraction >= self.end:
            return 0.0
        return self.lambda0 * (self.end - fraction) / (self.end - self.hold)

    def _build(self, student):
        model = student.model
        # a fresh decoder of the student's class and config (not a deepcopy: the student's forward may be a
        # compiled wrapper), loaded with the student's weights at this call
        self.disc = type(model.model)(model.config).to(model.lm_head.weight.device)
        self.disc.load_state_dict(model.model.state_dict())
        self.disc.train()
        d, vocab = model.lm_head.weight.shape[1], model.lm_head.weight.shape[0]
        self.head = torch.nn.Linear(d, vocab).to(model.lm_head.weight.device)
        torch.nn.init.zeros_(self.head.weight); torch.nn.init.zeros_(self.head.bias)
        for p in self.disc.parameters():
            p.requires_grad_(True)
        self.opt = torch.optim.Adam([{"params": list(self.disc.parameters()), "lr": self.d_lr},
                                     {"params": list(self.head.parameters()), "lr": self.head_lr}])

    def r_of(self, prefixes):
        h = self.disc(input_ids=prefixes, use_cache=False).last_hidden_state
        return self.head(h.float()).reshape(-1, self.head.out_features)

    def _draw(self, log_q):
        draws = []
        for _ in range(max(1, self.negatives // 8)):  # Gumbel-max in chunks of 8 draws
            g = -torch.log(-torch.log(torch.rand(log_q.shape[0], 8, log_q.shape[1], device=log_q.device).clamp(1e-20, 1.0)))
            draws.append((log_q[:, None, :] + g).argmax(-1))
        return torch.cat(draws, 1)[:, :self.negatives]

    def _whiten_basis(self, model, logits):
        with torch.no_grad(), torch.autocast(accelerator.device_type(), enabled=False):
            head = model.lm_head.weight.detach().float()
            pinv_t = torch.as_tensor(np.linalg.pinv(head.cpu().double().numpy()).T, dtype=torch.float32, device=logits.device)
            h = logits.detach().float().reshape(-1, logits.shape[-1]) @ pinv_t
            moment = (h.T @ h / h.shape[0]).cpu().numpy()
        basis, w, w_perp = self_whitening(head.cpu().numpy(), moment, self.rank, self.alpha, self.floor)
        self.basis = torch.as_tensor(basis, dtype=torch.float32, device=logits.device)
        self.w_minus = torch.as_tensor(w - w_perp, dtype=torch.float32, device=logits.device)
        self.w_perp = w_perp

    def whiten(self, x):
        return self.w_perp * x + ((x @ self.basis) * self.w_minus) @ self.basis.T

    def _diagnose(self, model):
        """Per-position cosine of center(r) with center(log p - log q) on the held-out rows (teacher logits only here)."""
        from experiments.true_target import native
        from experiments.true_target.spec import FROZEN

        if self.teacher is None:
            self.teacher = native.load_decoder(FROZEN, device=self.diag_ids.device)
            self.teacher.eval()
        with torch.no_grad(), torch.autocast(accelerator.device_type(), enabled=False):
            prefixes = self.diag_ids[:, :-1]
            zt, cache = self.teacher(prefixes)
            del cache
            zs = model.lm_head(model.model(input_ids=prefixes, use_cache=False).last_hidden_state).float()
            r = self.r_of(prefixes)
            vocab = r.shape[-1]
            true = F.log_softmax(zt.float().reshape(-1, vocab), -1) - F.log_softmax(zs.reshape(-1, vocab), -1)
            cen = lambda x: x - x.mean(-1, keepdim=True)
            cos = F.cosine_similarity(cen(r), cen(true), dim=-1).mean()
            bias_cos = F.cosine_similarity(cen(self.head.bias.float())[None].expand_as(r), cen(true), dim=-1).mean()
        return float(cos), float(bias_cos)

    def __call__(self, student, input_ids):
        model = student.model
        if self.disc is None:
            self._build(student)
        prefixes, labels = input_ids[:, :-1], input_ids[:, 1:]
        update = self.calls // self.micro
        lam = self.weight(update)
        hidden = model.model(input_ids=prefixes, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden).float()
        vocab = logits.shape[-1]
        flat = logits.reshape(-1, vocab)
        y = labels.reshape(-1)
        loss = F.cross_entropy(flat, y)
        # the discriminator's NCE step (its own graph and optimizer)
        with torch.no_grad():
            neg = self._draw(F.log_softmax(flat.detach(), -1))
        r = self.r_of(prefixes)
        d_loss = F.softplus(-r.gather(1, y[:, None])).mean() + F.softplus(r.gather(1, neg)).mean()
        self.opt.zero_grad()
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.disc.parameters()) + list(self.head.parameters()), 1.0)
        self.opt.step()
        # the student's auxiliary toward z_S + r
        if lam > 0:
            if self.basis is None or self.calls % self.refresh == 0:
                self._whiten_basis(model, logits)
            with torch.no_grad(), torch.autocast(accelerator.device_type(), enabled=False):
                d = -r.detach().float()
                d = d - d.mean(-1, keepdim=True)
                g = self.whiten(d) / vocab
            loss = loss + lam * (g * flat).sum() / flat.shape[0]
        if self.diag_ids is not None and self.calls % self.diag_every == 0:
            cos, bias_cos = self._diagnose(model)
            print(f"disc update {update}: d_loss {float(d_loss):.4f} lam {lam:.3f} per-position cos(r, log p/q) "
                  f"{cos:+.4f} (bias only {bias_cos:+.4f})", flush=True)
            try:
                import wandb

                if wandb.run is not None:
                    wandb.run.log({"disc/d_loss": float(d_loss), "disc/per_position_cos": cos,
                                   "disc/bias_only_cos": bias_cos, "disc/lambda": lam, "disc/update": update})
            except Exception as exc:  # diagnostics never stop training
                print("disc diagnostic log failed:", repr(exc)[:200], flush=True)
        self.calls += 1
        self.positions += prefixes.numel()
        return loss
