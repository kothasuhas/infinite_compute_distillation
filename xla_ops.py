"""PyTorch/XLA settings and lowerings for training on TPU.

`aten::isneginf` has no XLA lowering in torch_xla 2.6. Causal SDPA's math path calls it
through `_safe_softmax` once per attention layer, so every forward copied the attention
scores to the host and back and cut the traced graph there (8 fallbacks per update for
d8). `a == -inf` is the same boolean for every dtype and stays in the graph.

Parameter aliasing (an executed graph donating its input buffers to the outputs of
in-place updates) is turned off: with one graph per update (train(loss_read_interval > 1)),
torch_xla 2.6 gave the Adam groups' first moments the values of parameters (m of the norm
weights read |ones(512)|^2 = 512 after the second update; the reference 0.035) and
training diverged for some seeds and recipes. It must be set before the first graph runs.
"""

import os

os.environ["XLA_ENABLE_PARAM_ALIASING"] = "0"

import accelerator  # noqa: E402

if accelerator.XLA:
    import torch

    _LIB = torch.library.Library("aten", "IMPL")
    _LIB.impl("isneginf", lambda a: a == float("-inf"), "XLA")
