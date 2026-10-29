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


def device():
    return torch_xla.device() if XLA else torch.device("cuda:0")


def device_type():
    return "xla" if XLA else "cuda"


def device_count():
    return 1 if XLA else torch.cuda.device_count()


def device_name():
    if XLA:
        return f"TPU {xm.xla_device_hw(device())} ({os.environ.get('TPU_ACCELERATOR_TYPE', '?')})"
    return torch.cuda.get_device_name()


def autocast_bf16():
    return torch.autocast(device_type(), dtype=torch.bfloat16)


def sync():
    """Run the traced graph and materialize every live tensor (XLA only)."""
    if XLA:
        xm.mark_step()
