"""P1 Level 1 understanding switches (operator cells only; research_plan.md v9).

transplant: copy the teacher's decoder layers k..L-1, final norm and lm_head into the student,
optionally with relative Gaussian noise eps * ||W|| on each copied matrix; the layers below k keep
the student's own fresh init. freeze_from: stop gradients to decoder layers >= k, the final norm
and lm_head. Both act on a HF causal LM whose parameter names match the teacher's safetensors."""
import re

import torch

LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def layer_of(name):
    m = LAYER.search(name)
    return int(m.group(1)) if m else None


def hf_name(name):
    """A parameter name as the HF causal LM has it, also when read through the Distribution (model.model., model.lm_head.) or a compiled wrapper."""
    name = name.replace("_orig_mod.", "")
    return name.removeprefix("model.") if name.startswith(("model.model.", "model.lm_head.")) else name


def is_top(name, k):
    name = hf_name(name)
    i = layer_of(name)
    return (i is not None and i >= k) or name.startswith(("model.norm.", "lm_head."))


def transplant(model, teacher_state, k, eps=0.0, seed=0):
    """Returns the number of tensors copied."""
    generator = torch.Generator().manual_seed(1_000_003 + seed)
    copied = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not is_top(name, k):
                continue
            value = teacher_state[name].to(torch.float32)
            if eps > 0 and value.ndim == 2:
                noise = torch.randn(value.shape, generator=generator)
                value = value + eps * value.norm() * noise / noise.norm()
            if value.shape != param.shape:
                # wider student (WIDE): the teacher's units go into the first slots; extra MLP units keep
                # their fresh gate/up rows and get zero down_proj columns, so the copied layer computes
                # exactly the teacher's function
                if value.ndim != 2 or (value.shape[0] > param.shape[0]) or (value.shape[1] > param.shape[1]):
                    raise ValueError(f"{name}: teacher {tuple(value.shape)} does not fit {tuple(param.shape)}")
                if value.shape[1] < param.shape[1]:
                    padded = torch.zeros(param.shape, dtype=torch.float32)
                else:
                    padded = param.detach().float().cpu().clone()
                padded[: value.shape[0], : value.shape[1]] = value
                value = padded
            param.copy_(value.to(param.dtype).to(param.device))
            copied += 1
    return copied


def freeze_from(model, k):
    """Returns the number of tensors frozen."""
    frozen = 0
    for name, param in model.named_parameters():
        if is_top(name, k):
            param.requires_grad_(False)
            frozen += 1
    return frozen
