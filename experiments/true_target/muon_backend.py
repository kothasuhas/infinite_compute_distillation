"""MuonH matrix routing and Newton-Schulz steps extracted without algorithm changes."""

import torch

from optimizers import apply_hyperball_update_, build_optimizer, is_norm_module

def orthogonalize(update, steps=5):
    """Quintic Newton–Schulz convention from KellerJordan/Muon (MIT)."""
    x = update.to(torch.bfloat16 if not update.is_cuda or torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
    return x.T if transposed else x

class MatrixOptimizer(torch.optim.Optimizer):
    def __init__(self, groups, betas=(.9, .95), eps=1e-8):
        super().__init__(groups, dict(betas=betas, eps=eps, momentum=.95))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g, state, mode = p.grad, self.state[p], group["mode"]
                if mode in ("muon", "muonh"):
                    if not state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.lerp_(g, 1 - group["momentum"])
                    u = orthogonalize(g.lerp(buf, group["momentum"])).to(p.dtype)
                    u = u * max(1, p.shape[0] / p.shape[1]) ** .5
                else:
                    if not state:
                        state.update(step=0, m=torch.zeros_like(p), v=torch.zeros_like(p))
                    state["step"] += 1
                    b1, b2 = group["betas"]
                    state["m"].lerp_(g, 1 - b1)
                    state["v"].lerp_(g.square(), 1 - b2)
                    u = (state["m"] / (1 - b1 ** state["step"])) / (
                        (state["v"] / (1 - b2 ** state["step"])).sqrt() + group["eps"])
                if mode in ("muonh", "adamh"):
                    apply_hyperball_update_(p, u, group["lr"])
                else:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(u, alpha=-group["lr"])
        return loss

def factory(model, optimizer_name, learning_rate, weight_decay, beta2, beta1=.9,
            masked_weight_decay=True, adamh_adam_lr=None, optimizer_epsilon=1e-8):
    if optimizer_name in ("adamw", "sam", "adamh"):
        return build_optimizer(model, "adamw" if optimizer_name == "sam" else optimizer_name,
                               learning_rate, weight_decay, beta2, beta1=beta1,
                               masked_weight_decay=masked_weight_decay,
                               adamh_adam_lr=adamh_adam_lr, optimizer_epsilon=optimizer_epsilon)
    if optimizer_name not in ("muon", "muonh"):
        raise ValueError(optimizer_name)
    groups, routing, seen = {}, {}, set()
    for name, module in model.named_modules():
        for local, p in module.named_parameters(recurse=False):
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            full = f"{name}.{local}"
            head = name.endswith("lm_head")
            matrix = isinstance(module, torch.nn.Linear) and local == "weight" and p.ndim == 2
            mode = ("adamh" if head else "muonh") if matrix and optimizer_name == "muonh" else (
                "muon" if matrix and not head else "adam")
            lr = learning_rate if mode != "adam" else adamh_adam_lr
            wd = weight_decay if optimizer_name == "muon" and not (
                isinstance(module, torch.nn.Embedding) or is_norm_module(module) or local.endswith("bias")) else 0.
            key = mode, lr, wd
            groups.setdefault(key, []).append(p)
            routing[full] = mode
    assert len(seen) == sum(1 for p in model.parameters() if p.requires_grad)
    assert "muon" in routing.values() or "muonh" in routing.values()
    opt = MatrixOptimizer([dict(params=ps, mode=m, lr=lr, weight_decay=wd)
                           for (m, lr, wd), ps in groups.items()], betas=(beta1, beta2), eps=optimizer_epsilon)
    return opt, dict(routing=routing, aux_lr=adamh_adam_lr, momentum=.95, ns_steps=5,
                     optimizer_weight_decay_effective=weight_decay if optimizer_name == "muon" else 0.)
