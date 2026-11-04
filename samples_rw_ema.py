"""B3 (research_plan.md v13): samples only, no coupling. NLL plus the unbiased one-sample ratio-whitening auxiliary,
d = center(1 - e_y / q_y), whitened by the student's own metric, averaged in parameter space over a window of k updates
(aux_ema.py). No per-sample clip: 1 / q_y keeps its heavy tail, so the estimate stays unbiased.

The update's gradient is g_NLL + lam s EMA(g_aux), lam on the schedule (lambda0, off before `start`, hold, anneal to 0 at
`end`), s = min(1, |g_NLL| / |lam EMA|) over all parameters (clip_to_nll). Two backward passes per loss call. micro calls make
one update: the auxiliary gradient is accumulated over them and enters the EMA once per update. Every `log_every` updates the log
prints max(1 / q_y), the gradient norms and s, so a window dominated by single events shows up."""
import numpy as np
import torch
from torch.nn import functional as F

import accelerator
from aux_ema import AuxEma, global_norm
from experiments.true_target import native
from experiments.true_target.logit_distillation import soft_cross_entropy
from experiments.true_target.spec import FROZEN
from samples_only import self_whitening


class SamplesRwEmaLoss:
    def __init__(self, updates, micro=1, k=1000, lambda0=0.5, alpha=0.5, start=0.1, hold=0.5, end=0.8, rank=511,
                 refresh=100, floor=1e-5, log_every=200, aux_only=None, mix=None, gamma=None, clusters=None, fixed_gain=False):
        self.updates, self.micro, self.lambda0, self.alpha = updates, micro, lambda0, alpha
        self.start, self.hold, self.end, self.rank, self.refresh, self.floor = start, hold, end, rank, refresh, floor
        self.log_every = log_every
        self.ema = AuxEma(k)
        self.aux_only = aux_only  # v14.3: name substrings, the auxiliary reaches only these parameters
        # M: the main term is exact KL and the auxiliary's target (1 - mix) exact RW (clip 100) + mix one-sample RW
        self.mix = mix
        # v15 forms: gamma: f_j = q_j^(1-g) - e_y q_y^-g; clusters: d_j = 1 - 1{C_j = C_y} / q(C_y), K-means of the head rows, refreshed every 1,000 updates
        self.gamma, self.clusters, self.cluster_of = gamma, clusters, None
        # fixed_gain: s = min(1, median |g_NLL| / (lam median |g_aux|)) over the last 200 updates, one weight for every batch, instead of the per-batch norm cap
        self.fixed_gain, self.norm_history = fixed_gain, ([], [])
        self.teacher = None
        self.accumulated = None
        self.basis = None
        self.diagnostics = {}
        self.calls = 0  # updates (the harness restores this on resume)
        self.micro_index = 0
        self.positions = 0
        self.teacher_positions = 0

    def _clusters(self, model, device):
        head = model.lm_head.weight.detach().float().cpu().numpy()
        head = head - head.mean(0, keepdims=True)
        x = head / (np.linalg.norm(head, axis=1, keepdims=True) + 1e-9)
        rng = np.random.default_rng(self.calls)
        centers = x[rng.choice(len(x), self.clusters, replace=False)]
        for _ in range(10):
            label = (x @ centers.T).argmax(1)
            for i in np.unique(label):
                c = x[label == i].mean(0)
                centers[i] = c / (np.linalg.norm(c) + 1e-9)
        self.cluster_of = torch.as_tensor((x @ centers.T).argmax(1), dtype=torch.long, device=device)

    def weight(self, update):
        fraction = update / max(1, self.updates)
        if fraction < self.start or fraction >= self.end:
            return 0.0
        if fraction <= self.hold:
            return self.lambda0
        return self.lambda0 * (self.end - fraction) / (self.end - self.hold)

    def _whitening(self, model, hidden, device):
        with torch.no_grad(), torch.autocast(accelerator.device_type(), enabled=False):
            h = hidden.detach().float().reshape(-1, hidden.shape[-1])
            moment = (h.T @ h / h.shape[0]).cpu().numpy()
            head = model.lm_head.weight.detach().float().cpu().numpy()
        basis, w, w_perp, _ = self_whitening(head, moment, self.rank, self.alpha, self.floor)
        self.basis = torch.as_tensor(basis, dtype=torch.float32).to(device)
        self.w_minus_perp = torch.as_tensor(w - w_perp, dtype=torch.float32).to(device)
        self.w_perp = w_perp

    def __call__(self, student, input_ids):
        if self.micro_index > 0:
            accelerator.sync()  # one XLA graph per micro-batch: traced micro-batches otherwise pile up on one chip
        prefixes, labels = input_ids[:, :-1], input_ids[:, 1:]
        update = self.calls
        lam = self.weight(update)
        model = student.model
        hidden = model.model(input_ids=prefixes, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden).float()
        vocab = logits.shape[-1]
        flat = logits.reshape(-1, vocab)
        if self.mix is None:
            loss = F.cross_entropy(flat, labels.reshape(-1))
        else:
            if self.teacher is None:
                self.teacher = native.load_decoder(FROZEN, device=input_ids.device)
                self.teacher.eval()
            with torch.no_grad():
                teacher_logits, cache = self.teacher(prefixes)
                del cache
            loss = soft_cross_entropy(logits, teacher_logits)
        if lam > 0:
            if self.basis is None or (update % self.refresh == 0 and self.micro_index == 0):
                self._whitening(model, hidden, flat.device)
            with torch.no_grad(), torch.autocast(accelerator.device_type(), enabled=False):
                y = labels.reshape(-1)
                inv = (-F.log_softmax(flat.detach(), dim=-1)).clamp(max=80.0).exp()
                g = 1.0 - F.one_hot(y, vocab).float() * inv
                if self.gamma is not None:
                    log_q = -inv.clamp_min(1e-30).log()
                    g = ((1.0 - self.gamma) * log_q).exp() - F.one_hot(y, vocab).float() * (-self.gamma * log_q).clamp(max=80.0).exp()
                if self.clusters:
                    if self.cluster_of is None or (update % 1000 == 0 and self.micro_index == 0):
                        self._clusters(model, flat.device)
                    q = F.softmax(flat.detach(), dim=-1)
                    mass = torch.zeros(q.shape[0], self.clusters, device=q.device).scatter_add_(1, self.cluster_of[None].expand(q.shape[0], vocab), q).clamp_min(1e-30)
                    y_c = self.cluster_of[y][:, None]
                    g = 1.0 - (self.cluster_of[None] == y_c).float() / mass.gather(1, y_c)
                if self.mix is not None:
                    log_ratio = F.log_softmax(teacher_logits.detach().float().reshape(-1, vocab), -1) + (inv.clamp_min(1e-30)).log()
                    g = (1.0 - self.mix) * (1.0 - log_ratio.clamp(max=float(np.log(100.0))).exp()) + self.mix * g
                g = g - g.mean(dim=-1, keepdim=True)
                g = self.w_perp * g + ((g @ self.basis) * self.w_minus_perp) @ self.basis.T
                g = g / vocab
            named = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
            params = [p for _, p in named]
            scoped = [i for i, (n, _) in enumerate(named) if self.aux_only is None or any(key in n for key in self.aux_only)]
            self.ema.names = [named[i][0] for i in scoped]
            surrogate = (flat * g).sum() / flat.shape[0]
            g_aux = torch.autograd.grad(surrogate, [params[i] for i in scoped], retain_graph=True, allow_unused=True)
            g_nll = torch.autograd.grad(loss, params, allow_unused=True)
            g_aux = [torch.zeros_like(params[i]) if a is None else a for i, a in zip(scoped, g_aux)]
            g_nll = [torch.zeros_like(p) if a is None else a for p, a in zip(params, g_nll)]
            with torch.no_grad():
                self.accumulated = g_aux if self.accumulated is None else [a + b for a, b in zip(self.accumulated, g_aux)]
                if self.micro_index == self.micro - 1:
                    self.ema.update(list(zip([params[i] for i in scoped], [a / self.micro for a in self.accumulated])))
                    self.accumulated = None
            if self.ema.t > 0:
                with torch.no_grad():
                    averaged = self.ema.averaged()
                    nll_norm, avg_norm = global_norm([g_nll[i] for i in scoped]), global_norm(averaged)
                    if self.fixed_gain:
                        self.norm_history[0].append(float(nll_norm)); self.norm_history[1].append(float(avg_norm))
                        del self.norm_history[0][:-200], self.norm_history[1][:-200]
                        s = torch.as_tensor(min(1.0, float(np.median(self.norm_history[0])) / max(lam * float(np.median(self.norm_history[1])), 1e-30)), device=flat.device)
                    else:
                        s = torch.clamp(nll_norm / (lam * avg_norm).clamp_min(1e-30), max=1.0)
                    total = list(g_nll)
                    for i, a in zip(scoped, averaged):
                        total[i] = total[i] + lam * s * a
                if update % self.log_every == 0 or (update + 1) % 512 == 0 or (update + 2) % 512 == 0:
                    self.diagnostics = {"lam": lam, "s": float(s), "g_nll_norm": float(nll_norm)}
                if update % self.log_every == 0 and self.micro_index == 0:
                    print(f"aux ema at update {update} (t {self.ema.t}): max 1/q_y {float(inv.gather(-1, y[:, None]).max()):.3e} "
                          f"|g_nll| {float(nll_norm):.3e} |g_aux now| {float(global_norm(g_aux)):.3e} |ema| {float(avg_norm):.3e} "
                          f"lam {lam:.3f} s {float(s):.3f}", flush=True)
            else:
                total = g_nll
            with torch.autocast(accelerator.device_type(), enabled=False):
                linear = sum((t.detach().float() * p.float()).sum() for t, p in zip(total, params))
            loss = loss.detach() + linear - linear.detach()
        self.micro_index += 1
        if self.micro_index == self.micro:
            self.micro_index = 0
            self.calls += 1
        self.positions += prefixes.numel()
        return loss
