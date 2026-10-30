"""The one device a cell trains and evaluates on.

PJRT_DEVICE=TPU selects one TPU chip through PyTorch/XLA (the launcher makes exactly
one chip visible to each cell process); otherwise the first CUDA GPU. Code that runs
on the device asks this module for the device, its autocast type, and where a traced
XLA graph must be cut (sync); on CUDA sync does nothing.
"""

import os

import torch

XLA = os.environ.get("PJRT_DEVICE") == "TPU"

if XLA:
    import torch_xla
    import torch_xla.core.xla_model as xm

    # FP32 matrix products at full precision, as on the GPUs (TPU defaults to one BF16
    # pass); BF16 autocast regions are unaffected.
    if hasattr(torch_xla._XLAC, "_xla_set_mat_mul_precision"):
        torch_xla._XLAC._xla_set_mat_mul_precision("highest")
    elif hasattr(torch_xla._XLAC, "_xla_set_use_full_mat_mul_precision"):
        torch_xla._XLAC._xla_set_use_full_mat_mul_precision(use_full_mat_mul_precision=True)

    _sdpa = torch.nn.functional.scaled_dot_product_attention

    def _autocast_sdpa(query, key, value, attn_mask=None, *args, **kwargs):
        """Attention in the autocast dtype, as CUDA autocast runs it. XLA's autocast
        leaves attention to its inputs, which mix FP32 (normed, rotated) queries and
        keys with BF16 values."""
        if torch.is_autocast_enabled("xla"):
            dtype = torch.get_autocast_dtype("xla")
            query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
            if attn_mask is not None and attn_mask.is_floating_point():
                attn_mask = attn_mask.to(dtype)
        return _sdpa(query, key, value, attn_mask, *args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = _autocast_sdpa


def device():
    return torch_xla.device() if XLA else torch.device("cuda:0")


def device_type():
    return "xla" if XLA else "cuda"


def device_count():
    return 1 if XLA else torch.cuda.device_count()


def device_name():
    if XLA:
        try:
            import torch_xla.runtime as xr

            kind = xr.global_device_attributes()[0]["device_kind"]
        except Exception:
            kind = xm.xla_device_hw(device())
        return f"{kind} (one chip)"
    return torch.cuda.get_device_name()


def manual_seed(seed):
    """Seed the host and the device generator (XLA keeps its own)."""
    torch.manual_seed(seed)
    if XLA:
        xm.set_rng_state(seed)


def autocast_bf16():
    return torch.autocast(device_type(), dtype=torch.bfloat16)


def sync():
    """Run the traced graph and materialize every live tensor (XLA only)."""
    if XLA:
        xm.mark_step()
