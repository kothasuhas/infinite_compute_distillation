"""Student attention with the scores, the softmax and their backward in float32.

modeling_llama.eager_attention_forward computes the scores in the autocast dtype (BF16) and
only the softmax in float32. With the student's forward compiled by TorchDynamo (openxla),
a B1 run diverged at update ~2850; this variant keeps the score path in float32 and the
value product in the autocast dtype. install() replaces the function modeling_llama's
attention modules call.
"""

import torch
from transformers.models.llama import modeling_llama

import accelerator


def fp32_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    keys = modeling_llama.repeat_kv(key, module.num_key_value_groups)
    values = modeling_llama.repeat_kv(value, module.num_key_value_groups)
    with torch.autocast(accelerator.device_type(), enabled=False):
        scores = torch.matmul(query.float(), keys.float().transpose(2, 3)) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask[:, :, :, : keys.shape[-2]].float()
        weights = torch.nn.functional.softmax(scores, dim=-1)
    output = torch.matmul(weights.to(values.dtype), values)
    return output.transpose(1, 2).contiguous(), weights


def install():
    modeling_llama.eager_attention_forward = fp32_attention
