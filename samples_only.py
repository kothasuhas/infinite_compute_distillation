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


class MultiLabelRows:
    """Rows of the training split with K extra sampled next tokens per position appended:
    input_ids (rows, 16 + 15 K); SampleNllLoss splits them off."""

    def __init__(self, rows, labels):
        self.rows, self.labels = rows, labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        ids = np.asarray(self.rows[idx]["input_ids"])
        extra = self.labels[idx]
        return {"input_ids": np.concatenate([ids, extra.reshape(extra.shape[0], -1)], axis=1)
                if ids.ndim == 2 else np.concatenate([ids, extra.reshape(-1)])}


def draw_labels(rows, k, seed, batch=4096):
    """The sampler's step at every visited prefix, drawn K times: for each row and position,
    K independent next tokens from p_T(. | prefix) (inverse CDF on the FP32 cumulative
    distribution, BF16 forward, FP32 softmax: each token's draw probability is exact to ~6e-8
    absolute, so tail tokens are drawn at their rate; the 48-bit Gumbel of the sampler costs
    two 24-bit integers per token and draw, ~30x slower here). One teacher forward per row, before training
    (a data-collection step: the same forward the sampler ran to draw the row's own next
    token). Returns uint16 (rows, 15, K)."""
    from experiments.true_target import native
    from experiments.true_target.spec import FROZEN

    device = accelerator.device()
    teacher = native.load_decoder(FROZEN, device=device)
    teacher.eval()
    accelerator.manual_seed(seed)
    out = np.empty((len(rows), rows[0:1]["input_ids"].shape[1] - 1, k), dtype=np.uint16)
    with torch.inference_mode():
        for begin in range(0, len(rows), batch):
            ids = torch.as_tensor(np.asarray(rows[begin:begin + batch]["input_ids"]), dtype=torch.long)
            n = ids.shape[0]
            if n < batch:  # one compiled shape
                ids = torch.cat([ids, ids[:1].expand(batch - n, -1)])
            with accelerator.autocast_bf16():
                logits, _ = teacher(ids[:, :-1].to(device))
            cdf = torch.softmax(logits.float(), dim=-1).cumsum(-1)
            uniform = torch.rand(cdf.shape[:-1] + (k,), device=device) * cdf[..., -1:]
            draws = torch.stack([(cdf < uniform[..., j:j + 1]).sum(-1) for j in range(k)], -1)
            draws = draws.clamp(max=cdf.shape[-1] - 1).to(torch.int32)
            accelerator.sync()
            out[begin:begin + n] = draws[:n].cpu().numpy().astype(np.uint16)
            if begin % (256 * batch) == 0:
                print(f"multi-label sampling: {begin + n}/{len(rows)} rows", flush=True)
    del teacher
    return out


class SampleNllLoss:
    """basis: "self" (the student's centered-logit second moment, refreshed every REFRESH
    updates, or computed once at FREEZE x updates and kept) or "teacher" (diagnostic: the
    teacher's whitening from its logits on the first batch, as whiten_plain.py; one teacher
    forward). The auxiliary is off before FREEZE. scale multiplies the auxiliary's logit
    gradient (1 / V matches whiten_plain's mse_w for gamma = 1: E[c(1 - e_y / q_y)] ~ z_S - z_T).
    target "teacher" (diagnostic upper bound): the auxiliary is whiten_plain's exact
    whitened centered-logit MSE against the teacher's logits, on top of the hard-label NLL;
    "teacher_kl" (diagnostic): the whitened exact KL gradient W (q - p_T), the noiseless version
    of the only bounded samples-only estimator W (q - e_y)."""

    def __init__(self, updates, lambda0=0.0, alpha=None, gamma=0.0, hold=0.5, end=0.8,
                 rank=511, refresh=100, floor=1e-5, q_floor=1e-4, damp=None, basis="self",
                 freeze=None, scale=1.0, target="samples", wiener=None, gate="mean", coupled=None,
                 clip=None, micro=1):
        self.updates, self.lambda0, self.alpha, self.gamma = updates, lambda0, alpha, gamma
        self.hold, self.end, self.rank, self.refresh = hold, end, rank, refresh
        self.floor, self.q_floor, self.damp = floor, q_floor, damp
        self.basis_source, self.freeze, self.scale, self.target = basis, freeze, scale, target
        self.wiener, self.gate_kind = wiener, gate
        # coupled: None = train on the stored rows; "control" = rows generated online from BOS
        # (teacher forward charged), plain NLL; "adaptive" = the same rows plus the coupled-Gumbel
        # control variate: the student draws ytilde = argmax(log q + G) with the sampler's own
        # Gumbel noise G, and the logit gradient is (q - e_y) - beta (q - e_ytilde), beta the
        # variance-optimal coefficient over the batch, clamped to [0, 1]. E[e_ytilde] = q, so the
        # gradient stays unbiased (up to the O(1/batch) dependence of beta on the batch).
        self.coupled = coupled
        # target "ratio" (ratio whitening, research_plan.md v11): the auxiliary is the whitened
        # gradient of d = center(1 - r), r the samples estimate of p / q: r_j = 1{y = j} / q_j (the
        # pooled distribution / q at pooled positions), minus beta (1{ytilde = j} / q_j - 1) with the
        # coupled draw (E = 0), each ratio clipped at `clip`. E[d] = center(1 - p / q), the first-order
        # whitened-MSE error. micro: loss calls per update (gradient accumulation); the schedule
        # counts updates.
        self.clip, self.micro = clip, micro
        self.cv_parts = None
        # "adaptive_pool2": also pools positions 0 and 1 (prefixes BOS and BOS x1) over every row
        # generated so far in this run (running next-token counts, the run's own data only): those
        # positions train on the pooled empirical distribution (Rao-Blackwell), the others on the
        # coupled control variate.
        self.pool0 = self.pool1 = None
        self.gate = None
        self.calls = 0
        self.positions = 0
        self.teacher_positions = 0
        self.teacher = None
        self.basis = None
        self.info = {}

    def weight(self, step):
        fraction = step / max(1, self.updates)
        if self.freeze is not None and fraction < self.freeze:
            return 0.0
        if fraction <= self.hold:
            return self.lambda0
        if fraction >= self.end:
            return 0.0
        return self.lambda0 * (self.end - fraction) / (self.end - self.hold)

    def teacher_logits(self, prefixes):
        from experiments.true_target import native
        from experiments.true_target.spec import FROZEN

        if self.teacher is None:
            self.teacher = native.load_decoder(FROZEN, device=prefixes.device)
            self.teacher.eval()
        with torch.no_grad():
            logits, cache = self.teacher(prefixes)
            del cache
        self.teacher_positions += prefixes.numel()
        return logits.detach().float()

    def set_basis(self, basis, w, w_perp, info, device):
        print(f"whitening basis ({self.basis_source}) at update {self.calls}: {info}", flush=True)
        self.info = info
        self.basis = torch.as_tensor(basis, dtype=torch.float32).to(device)
        self.w_minus_perp = torch.as_tensor(w - w_perp, dtype=torch.float32).to(device)
        self.w_perp = w_perp

    def whiten(self, g):
        return self.w_perp * g + ((g @ self.basis) * self.w_minus_perp) @ self.basis.T

    def gated_whiten(self, g, h=None):
        """Wiener-gated whitening: direction k gets rho_k w_k, rho_k = M_k^2 / (M_k^2 + v_k / (2T)),
        M_k the EMA (window T = WIENER x updates) of the batch-mean projection of g on u_k and v_k
        the EMA of its within-batch variance / positions; the residual outside U is gated the
        same way as one block."""
        a = g @ self.basis
        residual = g - a @ self.basis.T
        n = g.shape[0]
        if self.gate_kind == "head":
            # Signal of direction k = the head's gradient along u_k, G_k = mean_i a_ik h_i
            # (context-dependent errors count; they cancel in the plain batch mean); noise =
            # its sampling variance mean_i a_ik^2 |h_i|^2 / n (an upper bound).
            hh = h.square().sum(1, keepdim=True)
            stats = (a.T @ h / n, (a.square() * hh).mean(0) / n,
                     residual.T @ h / n, (residual.square().sum(1, keepdim=True) * hh).mean() / n)
        else:
            stats = (a.mean(0), a.var(0, unbiased=False) / n,
                     residual.mean(0), (residual.var(0, unbiased=False) / n).sum())
        window = max(1.0, self.wiener * self.updates)
        if self.gate is None:
            self.gate = [x.clone() for x in stats]
        else:
            for ema, x in zip(self.gate, stats):
                ema.lerp_(x, 1.0 / window)
        mean, var, mean_perp, var_perp = self.gate
        signal = mean.square() if mean.ndim == 1 else mean.square().sum(1)
        rho = signal / (signal + var / (2 * window) + 1e-30)
        signal_perp = mean_perp.square().sum()
        rho_perp = signal_perp / (signal_perp + var_perp / (2 * window) + 1e-30)
        if self.calls % 500 == 0:
            print(f"wiener gate at update {self.calls}: mean rho {float(rho.mean()):.3f}, "
                  f"rho > 0.5 in {int((rho > 0.5).sum())} of {rho.numel()} directions, "
                  f"rho_perp {float(rho_perp):.3f}", flush=True)
        weight = rho * (self.w_minus_perp + self.w_perp)
        return (a * weight) @ self.basis.T + rho_perp * self.w_perp * residual

    @torch.no_grad()
    def generate(self, size, device):
        """Unconditional rows from BOS with the sampler's 48-bit Gumbel-max and KV cache; returns
        ids (size, 16) and the Gumbel noise G (size, 15, V) used at each position."""
        from experiments.true_target import native
        from experiments.true_target.sample_shards import gumbel
        from experiments.true_target.spec import BOS, FROZEN, PAYLOAD

        if self.teacher is None:
            self.teacher = native.load_decoder(FROZEN, device=device)
            self.teacher.eval()
        ids = torch.full((size, 1), BOS, device=device, dtype=torch.long)
        rows, noise, past = [ids], [], None
        for _ in range(PAYLOAD):
            with accelerator.autocast_bf16():
                logits, past = self.teacher(ids, past=past, last_only=True)
            log_p = torch.log_softmax(logits[:, -1].float(), dim=-1)
            g = gumbel(log_p.shape, device)
            ids = (log_p + g).argmax(-1, keepdim=True)
            rows.append(ids)
            noise.append(g)
            accelerator.sync()
        self.teacher_positions += size * PAYLOAD
        return torch.cat(rows, dim=1), torch.stack(noise, 1)

    def __call__(self, student, input_ids):
        extra = None
        if input_ids.shape[1] > 16:  # MultiLabelRows: K more sampled next tokens per position
            input_ids, extra = input_ids[:, :16], input_ids[:, 16:].reshape(input_ids.shape[0], 15, -1)
        noise = None
        if self.coupled is not None:
            input_ids, noise = self.generate(input_ids.shape[0], input_ids.device)
        prefixes, labels = input_ids[:, :-1], input_ids[:, 1:]
        lam = self.weight(self.calls // self.micro)
        model = student.model
        hidden = model.model(input_ids=prefixes, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden).float()
        vocab = logits.shape[-1]
        flat = logits.reshape(-1, vocab)
        if extra is None:
            loss = F.cross_entropy(flat, labels.reshape(-1))
            if self.coupled in ("adaptive", "adaptive_pool2"):
                with torch.no_grad(), torch.autocast(accelerator.device_type(), enabled=False):
                    log_q = F.log_softmax(flat.detach(), dim=-1)
                    q = log_q.exp()
                    y = labels.reshape(-1)
                    yt = (log_q + noise.reshape(-1, vocab)).argmax(-1)
                    qy, qt = q.gather(-1, y[:, None])[:, 0], q.gather(-1, yt[:, None])[:, 0]
                    qq = (q * q).sum(-1)
                    same = (y == yt).float()
                    # beta = Cov[e_y - q, e_yt - q] / E|e_yt - q|^2 over the positions of the batch
                    keep = torch.ones_like(same)
                    target = F.one_hot(y, vocab).float()
                    if self.coupled == "adaptive_pool2":
                        n = labels.shape[0]
                        if self.pool0 is None:
                            self.pool0 = torch.zeros(vocab, device=flat.device)
                            self.pool1 = torch.zeros(vocab, vocab, device=flat.device)
                        self.pool0 += F.one_hot(labels[:, 0], vocab).float().sum(0)
                        self.pool1.index_put_((labels[:, 0], labels[:, 1]), torch.ones(n, device=flat.device), accumulate=True)
                        t = target.reshape(n, -1, vocab)
                        t[:, 0] = (self.pool0 / self.pool0.sum())[None]
                        row1 = self.pool1[labels[:, 0]]
                        t[:, 1] = row1 / row1.sum(-1, keepdim=True)
                        target = t.reshape(-1, vocab)
                        keep = keep.reshape(n, -1)
                        keep[:, :2] = 0
                        keep = keep.reshape(-1)
                    # beta = Cov[e_y - q, e_yt - q] / E|e_yt - q|^2 over the batch's unpooled positions
                    beta = (((same - qy - qt + qq) * keep).sum() / ((1 - 2 * qt + qq) * keep).sum()).clamp(0.0, 1.0)
                    g = q - target - (beta * keep)[:, None] * (q - F.one_hot(yt, vocab).float())
                    self.cv_parts = (q, target, yt, beta * keep)
                surrogate = (flat * g).sum() / flat.shape[0]
                loss = loss.detach() + surrogate - surrogate.detach()
                if self.calls % 200 == 0:
                    print(f"coupled cv: update {self.calls} beta {float(beta):.3f} "
                          f"P(y != yt) {float(1 - same.mean()):.3f}", flush=True)
        else:  # cross-entropy to the empirical distribution of the K + 1 sampled tokens
            every = torch.cat([labels[..., None], extra], -1).reshape(flat.shape[0], -1)
            loss = -F.log_softmax(flat, dim=-1).gather(-1, every).mean()
        if lam > 0:
            # Float32 statistics (the step runs under bf16 autocast; numpy has no bf16).
            with torch.no_grad(), torch.autocast(accelerator.device_type(), enabled=False):
                teacher = None
                if self.target in ("teacher", "teacher_kl") or (self.basis_source == "teacher" and self.basis is None):
                    teacher = self.teacher_logits(prefixes).reshape(-1, vocab)
                if self.alpha is not None and self.basis_source == "teacher" and self.basis is None:
                    from whiten_plain import whitening

                    self.set_basis(*whitening(teacher.cpu().numpy(), self.rank, self.alpha), logits.device)
                elif self.alpha is not None and self.basis_source == "self" and (
                        self.basis is None or (self.freeze is None and self.calls % self.refresh == 0)):
                    h = hidden.detach().float().reshape(-1, hidden.shape[-1])
                    moment = (h.T @ h / h.shape[0]).cpu().numpy()
                    head = model.lm_head.weight.detach().float().cpu().numpy()
                    basis, w, w_perp, info = self_whitening(head, moment, self.rank, self.alpha, self.floor, self.damp)
                    if self.basis is None or self.calls % (10 * self.refresh) == 0:
                        self.set_basis(basis, w, w_perp, info, logits.device)
                    else:
                        self.basis = torch.as_tensor(basis, dtype=torch.float32).to(logits.device)
                        self.w_minus_perp = torch.as_tensor(w - w_perp, dtype=torch.float32).to(logits.device)
                        self.w_perp = w_perp
                if self.target == "teacher":
                    g = flat.detach() - teacher
                    g = g - g.mean(dim=-1, keepdim=True)
                elif self.target == "ratio":
                    q, target, yt, bk = self.cv_parts
                    inv = 1.0 / q.clamp_min(1e-30)
                    if self.clip is not None:
                        inv = inv.clamp(max=float(self.clip))
                    r = target * inv
                    if self.clip is not None:
                        r = r.clamp(max=float(self.clip))
                    r = r - bk[:, None] * (F.one_hot(yt, vocab).float() * inv - 1.0)
                    g = 1.0 - r
                    g = g - g.mean(dim=-1, keepdim=True)
                elif self.target == "teacher_kl":  # diagnostic: the KL gradient q - p_T, no label noise
                    g = F.softmax(flat.detach(), dim=-1) - F.softmax(teacher, dim=-1)
                else:
                    q = F.softmax(flat.detach(), dim=-1)
                    g = q - F.one_hot(labels.reshape(-1), vocab).float()
                    if self.gamma:
                        g = g / q.clamp_min(self.q_floor) ** self.gamma
                        g = g - g.mean(dim=-1, keepdim=True)
                if self.alpha is not None:
                    g = self.whiten(g) if self.wiener is None else self.gated_whiten(
                        g, hidden.detach().float().reshape(-1, hidden.shape[-1]))
                g = g * self.scale
            surrogate = (flat * g).sum() / flat.shape[0]
            loss = loss + lam * (surrogate - surrogate.detach())
        self.calls += 1
        self.positions += prefixes.numel()
        return loss
