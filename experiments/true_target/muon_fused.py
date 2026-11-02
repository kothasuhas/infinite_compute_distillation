"""MuonH with the same arithmetic as muon_backend.MatrixOptimizer, batched by matrix shape.

The reference optimizer loops over every hidden matrix (56 in d8), each with five quintic
Newton-Schulz iterations and a hyperball renormalization: about 1,500 small operations that
PyTorch/XLA traces again at every update. The hidden matrices come in three shapes, so here
each shape's matrices are stacked once and updated with batched matmuls and norms (a few
dozen operations per shape). Per matrix the math is unchanged: momentum lerp, Nesterov-style
lerp, normalize by the Frobenius norm, five Newton-Schulz steps in BF16 on the wide
orientation, the max(1, rows/cols)^0.5 scale, and the hyperball step. The Adam groups
(embeddings, norms, the AdamH output head) keep the reference per-parameter loop.

Momentum buffers live stacked per shape; state_dict() exports them per parameter (the
reference layout), so checkpoints load into either optimizer.
"""

import torch

from experiments.true_target.muon_backend import MatrixOptimizer


def orthogonalize_batched(update, steps=5):
    """orthogonalize() on a stack (n, rows, cols) of same-shape matrices."""
    x = update.to(torch.bfloat16)
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2)
    x = x / (torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True) + 1e-7)
    for _ in range(steps):
        a = x @ x.transpose(1, 2)
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
    return x.transpose(1, 2) if transposed else x


def hyperball_batched_(params, stacked_params, update, learning_rate):
    """apply_hyperball_update_ for each 2-D matrix of the stack; writes the parameters."""
    p_norm = torch.linalg.vector_norm(stacked_params, dim=(1, 2), keepdim=True)
    u_norm = torch.linalg.vector_norm(update, dim=(1, 2), keepdim=True)
    candidate = stacked_params - learning_rate * update * p_norm / u_norm.clamp_min(1e-10)
    candidate_norm = torch.linalg.vector_norm(candidate, dim=(1, 2), keepdim=True).clamp_min(1e-10)
    new = candidate * (p_norm / candidate_norm)
    for p, value in zip(params, new.unbind(0)):
        p.copy_(value)


class FusedMatrixOptimizer(MatrixOptimizer):
    """MatrixOptimizer with its muon/muonh groups updated per shape in batches."""

    def __init__(self, groups, betas=(.9, .95), eps=1e-8):
        super().__init__(groups, betas=betas, eps=eps)
        self._momentum = {}  # (group index, shape) -> stacked momentum buffers

    def _shapes(self, group):
        by_shape = {}
        for p in group["params"]:
            if p.grad is not None:
                by_shape.setdefault(tuple(p.shape), []).append(p)
        return by_shape

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for index, group in enumerate(self.param_groups):
            if group["mode"] not in ("muon", "muonh"):
                continue
            for shape, params in self._shapes(group).items():
                key = (index, shape)
                grads = torch.stack([p.grad for p in params])
                if key not in self._momentum:
                    buffers = [self.state[p].get("momentum_buffer") for p in params]
                    self._momentum[key] = (torch.stack(buffers) if all(b is not None for b in buffers)
                                           else torch.zeros_like(grads))
                    for p in params:
                        self.state[p].pop("momentum_buffer", None)
                buf = self._momentum[key]
                buf.lerp_(grads, 1 - group["momentum"])
                u = orthogonalize_batched(grads.lerp(buf, group["momentum"])).to(grads.dtype)
                u = u * max(1, shape[0] / shape[1]) ** .5
                if group["mode"] == "muonh":
                    hyperball_batched_(params, torch.stack([p.detach() for p in params]), u, group["lr"])
                else:
                    for p, value in zip(params, u.unbind(0)):
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                        p.add_(value, alpha=-group["lr"])
        # The Adam groups: the reference per-parameter loop.
        others = self.param_groups
        self.param_groups = [g for g in others if g["mode"] not in ("muon", "muonh")]
        try:
            super().step()
        finally:
            self.param_groups = others
        return loss

    def state_dict(self):
        """The reference layout: one momentum buffer per matrix."""
        for (index, shape), stacked in self._momentum.items():
            params = [p for p in self.param_groups[index]["params"] if tuple(p.shape) == shape]
            for p, value in zip(params, stacked.unbind(0)):
                self.state[p]["momentum_buffer"] = value
        try:
            exported = super().state_dict()
            # The returned entries are the live per-parameter dicts: copy them before the
            # exported buffers are removed again below.
            exported["state"] = {k: dict(v) for k, v in exported["state"].items()}
            return exported
        finally:
            for (index, shape) in self._momentum:
                for p in self.param_groups[index]["params"]:
                    if tuple(p.shape) == shape:
                        self.state[p].pop("momentum_buffer", None)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._momentum = {}  # restacked from the loaded per-matrix buffers at the next step


def fused_factory(*args, **kwargs):
    """muon_backend.factory with the fused optimizer class (same groups and config)."""
    from experiments.true_target import muon_backend

    optimizer, config = muon_backend.factory(*args, **kwargs)
    fused = FusedMatrixOptimizer(optimizer.param_groups, betas=optimizer.defaults["betas"],
                                 eps=optimizer.defaults["eps"])
    config["implementation_variant"] = "fused_by_shape"
    return fused, config


def build_optimizer(model, optimizer_name, learning_rate, weight_decay, beta1, beta2,
                    masked_weight_decay=True, adamh_adam_lr=None, optimizer_epsilon=1e-8):
    """muonh.build_optimizer with the fused optimizer."""
    from experiments.true_target.assignment2_hyperball import ADAMH_DEFAULT_ADAM_LR_RATIO
    from experiments.true_target.muonh import provenance

    if optimizer_name != "muonh" or weight_decay != 0:
        raise ValueError("MuonH requires optimizer_name='muonh' and weight_decay=0")
    aux_lr = learning_rate * ADAMH_DEFAULT_ADAM_LR_RATIO if adamh_adam_lr is None else adamh_adam_lr
    optimizer, config = fused_factory(model, "muonh", learning_rate, 0., beta2, beta1=beta1,
                                      masked_weight_decay=masked_weight_decay, adamh_adam_lr=aux_lr,
                                      optimizer_epsilon=optimizer_epsilon)
    config.update(provenance())
    return optimizer, config
