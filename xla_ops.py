"""XLA lowerings for ATen ops that PyTorch/XLA otherwise runs on the host CPU.

`aten::isneginf` has no XLA lowering in torch_xla 2.6. Causal SDPA's math path calls it
through `_safe_softmax` once per attention layer, so every forward copied the attention
scores to the host and back and cut the traced graph there (8 fallbacks per update for
d8). `a == -inf` is the same boolean for every dtype and stays in the graph.
"""

import accelerator

if accelerator.XLA:
    import torch

    _LIB = torch.library.Library("aten", "IMPL")
    _LIB.impl("isneginf", lambda a: a == float("-inf"), "XLA")
