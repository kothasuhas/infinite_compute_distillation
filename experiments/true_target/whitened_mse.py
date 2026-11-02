"""First-batch teacher-logit whitening and three AdamW distillation objectives."""
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.true_target import native
from experiments.true_target.spec import (
    BATCH, DATA, FROZEN, PAYLOAD, RESULTS, VOCAB, WHITENED_OBJECTIVES,
    digest, frozen_manifest, write_json,
)

RANK = VOCAB // 8 - 1
BASIS_DIR = RESULTS / 'whitened_mse_basis'


def center(z):
    return z - z.mean(dim=-1, keepdim=True)


def aux_weight(step, total_steps, lam0=4.0, hold=0.5, end=0.8):
    if not 0 <= step < total_steps or not 0 <= hold < end <= 1:
        raise ValueError('Invalid optimizer step or auxiliary schedule')
    fraction = step / total_steps
    if fraction <= hold:
        return lam0
    if fraction >= end:
        return 0.0
    return lam0 * (end - fraction) / (end - hold)


def kl(student_logits, teacher_logits):
    log_p = F.log_softmax(teacher_logits.detach().float(), dim=-1)
    log_q = F.log_softmax(student_logits.float(), dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()


class WhitenedMSE:
    def __init__(self, rank=RANK, alpha=1.0):
        self.rank, self.alpha = rank, alpha
        self.U = None

    @torch.no_grad()
    def fit(self, teacher_logits):
        return self.fit_batches([teacher_logits])

    @torch.no_grad()
    def fit_batches(self, batches):
        # Streaming four microbatches computes Z.T @ Z / N for the *whole*
        # effective first batch, without retaining its 2 GB FP64 logit matrix.
        covariance, count = None, 0
        for logits in batches:
            with torch.autocast(logits.device.type, enabled=False):
                z = center(logits.detach().double().reshape(-1, logits.shape[-1]))
                if covariance is None:
                    covariance = torch.zeros((z.shape[-1], z.shape[-1]),
                                             device=z.device, dtype=torch.float64)
                covariance.addmm_(z.T, z)
                count += len(z)
        if not count or not 0 < self.rank < covariance.shape[0]:
            raise ValueError('Invalid whitening rank or empty first batch')
        covariance /= count
        with torch.autocast(covariance.device.type, enabled=False):
            lam, vec = torch.linalg.eigh(covariance)
            lam, vec = lam.flip(0)[:self.rank], vec.flip(1)[:, :self.rank]
            if not torch.isfinite(lam).all() or not (lam > 0).all():
                raise ValueError('Selected teacher eigenvalues must be finite and positive')
            w = lam.pow(-self.alpha)
            w *= lam.sum() / (w * lam).sum()
            self.w_perp = torch.exp(torch.log(w).mean()).item()
            self.U = vec.float().contiguous()
            self.w = w.float()
            self.w_minus_perp = (w - self.w_perp).float()
            self.eigenvalues = lam.cpu()
            self.positions = count
        return self

    def to(self, device):
        for name in ('U', 'w', 'w_minus_perp'):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def __call__(self, student_logits, teacher_logits):
        if self.U is None or student_logits.shape != teacher_logits.shape:
            raise ValueError('Fit whitening before using aligned logits')
        with torch.autocast(student_logits.device.type, enabled=False):
            d = center(student_logits.float()) - center(teacher_logits.detach().float())
            a = d @ self.U
            total = d.square().sum(dim=-1)
            extra = (self.w_minus_perp * a.square()).sum(dim=-1)
            return (0.5 * (self.w_perp * total + extra) / d.shape[-1]).mean()

    def state_dict(self):
        return dict(U=self.U.cpu(), w=self.w.cpu(), w_minus_perp=self.w_minus_perp.cpu(),
                    w_perp=self.w_perp, eigenvalues=self.eigenvalues.cpu(), positions=self.positions,
                    rank=self.rank, alpha=self.alpha)

    @classmethod
    def from_state_dict(cls, state, device='cpu'):
        obj = cls(state['rank'], state['alpha'])
        for key, value in state.items():
            setattr(obj, key, value)
        return obj.to(device)


def provenance(objective):
    if objective not in WHITENED_OBJECTIVES:
        raise ValueError(objective)
    only_mse = objective == 'whitened_mse_only'
    return dict(name=objective, temperature=1.0, vocabulary=VOCAB, rank=RANK, alpha=1.0,
                kl_weight=0.0 if only_mse else 1.0,
                mse_schedule=('hold_50pct_linear_to_zero_80pct' if objective.endswith('scheduled')
                              else 'constant'),
                mse_multiplier=1.0 if only_mse else 4.0,
                fit_sequences=BATCH, fit_positions=BATCH * PAYLOAD,
                fit_data='first effective training batch; frozen across all LRs and horizons',
                covariance='FP64 centered-logit second moment; no across-position centering',
                projection='FP32 outside autocast', hard_label_weight=0.0,
                teacher_inference='native PyTorch, BF16 autocast, FP32 softmax',
                source_sha256=digest(Path(__file__)), native_sha256=digest(Path(native.__file__)))


def ensure_basis(teacher, device):
    """Share the identical first-batch fit across cells, guarded by data/teacher/code hashes."""
    from experiments.true_target.data import TokenRows
    rows = TokenRows(DATA / 'samples_train', BATCH)
    ids = torch.tensor(np.asarray(rows[:]['input_ids']).astype(np.int64))
    expected = dict(target_sha256=frozen_manifest()['sha256'],
                    training_sha256=rows.metadata['sha256'],
                    first_batch_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                    fit_sequences=BATCH, fit_positions=BATCH * PAYLOAD, rank=RANK, alpha=1.0,
                    source_sha256=digest(Path(__file__)), native_sha256=digest(Path(native.__file__)))
    BASIS_DIR.mkdir(parents=True, exist_ok=True)
    weights, metadata = BASIS_DIR / 'basis.pt', BASIS_DIR / 'basis.json'
    with (BASIS_DIR / 'fit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if weights.exists() and metadata.exists():
            info = json.loads(metadata.read_text())
            if info['provenance'] != expected or digest(weights) != info['sha256']:
                raise RuntimeError('Cached whitening basis differs from this teacher/data/implementation')
            aux = WhitenedMSE.from_state_dict(torch.load(weights, weights_only=True), device)
            return aux, info

        def logits():
            with torch.no_grad():
                for chunk in ids.split(1024):
                    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                        value, cache = teacher(chunk[:, :-1].to(device))
                    del cache
                    yield value

        aux = WhitenedMSE().fit_batches(logits())
        state = aux.state_dict()
        tmp = weights.with_suffix('.pt.tmp')
        torch.save(state, tmp)
        tmp.replace(weights)
        info = dict(provenance=expected, sha256=digest(weights),
                    max_eigenvalue=aux.eigenvalues.max().item(),
                    min_selected_eigenvalue=aux.eigenvalues.min().item(), w_perp=aux.w_perp,
                    weight_min=aux.w.min().item(), weight_max=aux.w.max().item())
        write_json(metadata, info)
        print('WHITENED_MSE_BASIS='+json.dumps(info), flush=True)
        return aux.to(device), info


class WhitenedDistillationLoss:
    def __init__(self, objective, teacher=None, aux=None):
        self.config = provenance(objective)
        self.teacher, self.aux = teacher, aux
        if teacher is not None:
            teacher.requires_grad_(False).eval()
        self.calls = self.positions = 0
        self.step = self.total_steps = None
        self.basis_info = None

    def set_progress(self, step, total_steps):
        # Called once per optimizer update, never once per microbatch.
        self.step, self.total_steps = step, total_steps
        self.multiplier = (aux_weight(step, total_steps) if self.config['mse_schedule'] != 'constant'
                           else self.config['mse_multiplier'])

    def __call__(self, student, input_ids):
        if self.step is None:
            raise RuntimeError('The trainer must set the zero-based optimizer step')
        if self.teacher is None:
            self.teacher = native.load_decoder(FROZEN, device=input_ids.device)
        if self.aux is None:
            self.aux, self.basis_info = ensure_basis(self.teacher, input_ids.device)
        self.teacher.eval()
        prefixes = input_ids[:, :-1]
        with torch.no_grad():
            teacher_logits, cache = self.teacher(prefixes)
            del cache
        student_logits = student.model(input_ids=prefixes, use_cache=False).logits
        with torch.autocast(input_ids.device.type, enabled=False):
            loss = (kl(student_logits, teacher_logits) if self.config['kl_weight']
                    else student_logits.new_zeros((), dtype=torch.float32))
            if self.multiplier:
                loss = loss + self.multiplier * self.aux(student_logits, teacher_logits)
        self.calls += 1
        self.positions += prefixes.numel()
        return loss

    def diagnostics(self):
        teacher = self.teacher
        return dict(teacher_forward_calls=self.calls, supervised_positions=self.positions,
                    teacher_frozen=teacher is not None and not teacher.training
                                   and all(not p.requires_grad and p.grad is None for p in teacher.parameters()),
                    last_optimizer_step=self.step, total_steps=self.total_steps,
                    last_mse_multiplier=getattr(self, 'multiplier', None),
                    whitening=self.basis_info)
