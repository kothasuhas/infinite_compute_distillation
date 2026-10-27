import math
from copy import deepcopy
from pathlib import Path
from types import MethodType

from torch import nn
from torch.nn import functional as F
import torch
from safetensors.torch import load_file as load_safetensors_file
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.llama.modeling_llama import (
    ALL_ATTENTION_FUNCTIONS,
    LlamaAttention,
    apply_rotary_pos_emb,
    eager_attention_forward,
    logger,
)

from configs import all_configs
from loss_utils import sequence_log_probs_from_logits
from utils import seed_everything


VALID_PRECISIONS = {"fp32", "bf16", "mp"}
VALID_INIT_STYLES = {"hf", "std", "grug"}
DEFAULT_QK_NORM_EPS = 1e-5


def model_dtype_for_precision(precision):
    if precision not in VALID_PRECISIONS:
        raise ValueError(
            f"Invalid precision={precision!r}. Expected one of {sorted(VALID_PRECISIONS)}."
        )
    if precision == "bf16":
        return torch.bfloat16
    return torch.float32


def validate_init_style(init_style):
    if init_style not in VALID_INIT_STYLES:
        raise ValueError(
            f"Invalid init_style={init_style!r}. Expected one of {sorted(VALID_INIT_STYLES)}."
        )


def _truncated_normal_(tensor, scale):
    nn.init.trunc_normal_(tensor, mean=0.0, std=scale, a=-3.0 * scale, b=3.0 * scale)


def apply_std_style_initialization(model):
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()

    skipped_modules = set()
    if input_embeddings is not None:
        skipped_modules.add(id(input_embeddings))
    if output_embeddings is not None:
        skipped_modules.add(id(output_embeddings))

    with torch.no_grad():
        for module in model.modules():
            if id(module) in skipped_modules:
                continue
            if isinstance(module, nn.Linear):
                fan_in = module.weight.shape[1]
                _truncated_normal_(module.weight, 1.0 / math.sqrt(fan_in))
                if module.bias is not None:
                    module.bias.zero_()
            elif "RMSNorm" in module.__class__.__name__ or "RmsNorm" in module.__class__.__name__:
                if hasattr(module, "weight") and module.weight is not None:
                    module.weight.fill_(1.0)
                if hasattr(module, "bias") and module.bias is not None:
                    module.bias.zero_()

        if isinstance(input_embeddings, nn.Embedding):
            hidden_size = input_embeddings.weight.shape[1]
            base = torch.empty_like(input_embeddings.weight, dtype=torch.float32)
            _truncated_normal_(base, 1.0)
            base = base.to(dtype=input_embeddings.weight.dtype)
            input_embeddings.weight.copy_(base / hidden_size)

            if (
                isinstance(output_embeddings, nn.Linear)
                and output_embeddings.weight.shape == input_embeddings.weight.shape
            ):
                output_embeddings.weight.copy_(base / math.sqrt(hidden_size))
                if output_embeddings.bias is not None:
                    output_embeddings.bias.zero_()


class QKNormRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=DEFAULT_QK_NORM_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def _llama_attention_forward_with_qk_norm(
    self,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    past_key_value=None,
    cache_position=None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    query_states = self.q_norm(query_states)
    key_states = self.k_norm(key_states)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(
            key_states,
            value_states,
            self.layer_idx,
            cache_kwargs,
        )

    attention_interface = eager_attention_forward
    if self.config._attn_implementation != "eager":
        if self.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
            logger.warning_once(
                "`torch.nn.functional.scaled_dot_product_attention` does not support "
                "`output_attentions=True`. Falling back to eager attention."
            )
        else:
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def enable_llama_qk_norm(model, eps=DEFAULT_QK_NORM_EPS):
    enabled_modules = 0
    for module in model.modules():
        if not isinstance(module, LlamaAttention):
            continue
        if not hasattr(module, "q_norm"):
            module.q_norm = QKNormRMSNorm(module.head_dim, eps=eps)
            module.k_norm = QKNormRMSNorm(module.head_dim, eps=eps)
        module.qk_norm = True
        module.qk_norm_eps = eps
        module.forward = MethodType(_llama_attention_forward_with_qk_norm, module)
        enabled_modules += 1

    if enabled_modules == 0:
        raise ValueError("qk_norm=True is only implemented for Llama attention modules.")

    model.config.qk_norm = True
    model.config.qk_norm_eps = eps
    return enabled_modules


def _load_local_hf_state_dict(model, model_path):
    model_path = Path(model_path)
    if (model_path / "model.safetensors.index.json").is_file() or (
        model_path / "pytorch_model.bin.index.json"
    ).is_file():
        from transformers.modeling_utils import load_sharded_checkpoint

        load_sharded_checkpoint(model, str(model_path), strict=True)
        return

    if (model_path / "model.safetensors").is_file():
        state_dict = load_safetensors_file(str(model_path / "model.safetensors"))
    elif (model_path / "pytorch_model.bin").is_file():
        state_dict = torch.load(model_path / "pytorch_model.bin", map_location="cpu")
    else:
        raise FileNotFoundError(f"No local Hugging Face weights found in {model_path}.")

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys or unexpected_keys:
        raise ValueError(
            "Could not load Hugging Face checkpoint exactly: "
            f"missing_keys={missing_keys}, unexpected_keys={unexpected_keys}"
        )


def qk_norm_config_values(model_name, fallback=False, fallback_eps=DEFAULT_QK_NORM_EPS):
    config = AutoConfig.from_pretrained(model_name)
    qk_norm = bool(getattr(config, "qk_norm", fallback))
    qk_norm_eps = float(getattr(config, "qk_norm_eps", fallback_eps))
    return qk_norm, qk_norm_eps


class QKNormRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=DEFAULT_QK_NORM_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def _llama_attention_forward_with_qk_norm(
    self,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    past_key_value=None,
    cache_position=None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    query_states = self.q_norm(query_states)
    key_states = self.k_norm(key_states)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(
            key_states,
            value_states,
            self.layer_idx,
            cache_kwargs,
        )

    attention_interface = eager_attention_forward
    if self.config._attn_implementation != "eager":
        if self.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
            logger.warning_once(
                "`torch.nn.functional.scaled_dot_product_attention` does not support "
                "`output_attentions=True`. Falling back to eager attention."
            )
        else:
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def enable_llama_qk_norm(model, eps=DEFAULT_QK_NORM_EPS):
    enabled_modules = 0
    for module in model.modules():
        if not isinstance(module, LlamaAttention):
            continue
        if not hasattr(module, "q_norm"):
            module.q_norm = QKNormRMSNorm(module.head_dim, eps=eps)
            module.k_norm = QKNormRMSNorm(module.head_dim, eps=eps)
        module.qk_norm = True
        module.qk_norm_eps = eps
        module.forward = MethodType(_llama_attention_forward_with_qk_norm, module)
        enabled_modules += 1

    if enabled_modules == 0:
        raise ValueError("qk_norm=True is only implemented for Llama attention modules.")

    model.config.qk_norm = True
    model.config.qk_norm_eps = eps
    return enabled_modules


def _load_local_hf_state_dict(model, model_path):
    model_path = Path(model_path)
    if (model_path / "model.safetensors.index.json").is_file() or (
        model_path / "pytorch_model.bin.index.json"
    ).is_file():
        from transformers.modeling_utils import load_sharded_checkpoint

        load_sharded_checkpoint(model, str(model_path), strict=True)
        return

    if (model_path / "model.safetensors").is_file():
        state_dict = load_safetensors_file(str(model_path / "model.safetensors"))
    elif (model_path / "pytorch_model.bin").is_file():
        state_dict = torch.load(model_path / "pytorch_model.bin", map_location="cpu")
    else:
        raise FileNotFoundError(f"No local Hugging Face weights found in {model_path}.")

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys or unexpected_keys:
        raise ValueError(
            "Could not load Hugging Face checkpoint exactly: "
            f"missing_keys={missing_keys}, unexpected_keys={unexpected_keys}"
        )


class Distribution(nn.Module):
    def __init__(self, valid_tokens=None):
        super().__init__()
        self.path = None
        self.valid_tokens = valid_tokens
        if valid_tokens is not None:
            assert set(valid_tokens) == set(range(len(valid_tokens)))

    def distribution_init(self, precision="mp", init_style="std"):
        raise NotImplementedError

    def _subsample_logits(self, logits):
        if self.valid_tokens is not None and logits.shape[-1] != len(self.valid_tokens):
            logits = logits[:, :, self.valid_tokens]
        return logits

    def logits_fn(self, input_ids, use_cache=False):
        raise NotImplementedError

    def forward(self, input_ids):
        return self.log_prob_fn(input_ids)

    def _hf_init(
        self,
        model_name,
        device,
        seed=None,
        scalar_output=False,
        attn_dropout_prob=0.0,
        residual_dropout_prob=0.0,
        precision="mp",
        init_style="std",
        qk_norm=False,
        qk_norm_eps=DEFAULT_QK_NORM_EPS,
    ):
        validate_init_style(init_style)
        seed_everything(seed)
        dtype = model_dtype_for_precision(precision)

        if model_name in all_configs:
            config = deepcopy(all_configs[model_name])
            config.attention_dropout = attn_dropout_prob
            config.residual_dropout = residual_dropout_prob
            if scalar_output:
                config.tie_word_embeddings = False
            model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype)
            if qk_norm:
                enabled_modules = enable_llama_qk_norm(model, eps=qk_norm_eps)
                print(f"Enabled QK norm on {enabled_modules} Llama attention layers.")
            if scalar_output:
                model.lm_head = nn.Linear(model.lm_head.in_features, 1, bias=False).to(
                    dtype=dtype,
                )
            if init_style == "std":
                seed_everything(seed)
                apply_std_style_initialization(model)
            elif init_style == "grug":
                seed_everything(seed)
                apply_grug_style_initialization(model)
            model = model.to(device)
        else:
            if init_style != "hf":
                raise ValueError(
                    f"init_style={init_style!r} is only supported for local configs, got {model_name}."
                )
            config = AutoConfig.from_pretrained(model_name)
            effective_qk_norm = qk_norm or bool(getattr(config, "qk_norm", False))
            if effective_qk_norm:
                qk_norm_eps = float(getattr(config, "qk_norm_eps", qk_norm_eps))
                model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype)
                enabled_modules = enable_llama_qk_norm(model, eps=qk_norm_eps)
                print(f"Enabled QK norm on {enabled_modules} Llama attention layers.")
                _load_local_hf_state_dict(model, model_name)
                model = model.to(device)
            else:
                model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
            if scalar_output:
                loaded_weights = model.lm_head.weight.data.clone()
                replacement_head = nn.Linear(loaded_weights.shape[1], 1, bias=False).to(
                    device=device,
                    dtype=dtype,
                )
                replacement_head.weight.data = loaded_weights[:1, :].clone()
                model.lm_head = replacement_head

        model.eval()
        return model

    def __str__(self):
        return self.pretty_name

    def _get_next_token_inputs(self, input_ids, use_cache=False):
        if use_cache:
            return input_ids[:, -1:]
        return input_ids

    def next_token_fn(self, input_ids, sampling_temp=1.0, use_cache=False):
        next_token_inputs = self._get_next_token_inputs(input_ids, use_cache=use_cache)
        logits = self.logits_fn(next_token_inputs, use_cache=use_cache)
        logits_next = logits[:, -1, :] / sampling_temp
        probs_next = F.softmax(logits_next, dim=-1)
        return torch.multinomial(probs_next, num_samples=1)

    def log_prob_fn(self, input_ids):
        logits = self.logits_fn(input_ids)
        return sequence_log_probs_from_logits(logits, input_ids)

    def train(self, mode=True):
        raise NotImplementedError

    def eval(self):
        raise NotImplementedError

    def reset_cache(self):
        raise NotImplementedError


class LMDistribution(Distribution):
    def __init__(
        self,
        model_name,
        pretty_name=None,
        valid_tokens=None,
        scalar_output=False,
        attn_dropout_prob=0.0,
        residual_dropout_prob=0.0,
        qk_norm=False,
        qk_norm_eps=DEFAULT_QK_NORM_EPS,
    ):
        super().__init__(valid_tokens=valid_tokens)
        self.model_name = model_name
        self.pretty_name = pretty_name or model_name.split("/")[-1]
        self.past_key_values = None
        self.initialized = False
        self.scalar_output = scalar_output
        self.attn_dropout_prob = attn_dropout_prob
        self.residual_dropout_prob = residual_dropout_prob
        self.qk_norm = qk_norm
        self.qk_norm_eps = qk_norm_eps

    def distribution_init(self, device, seed=None, precision="mp", init_style="std"):
        if self.path is not None:
            print(f"Loading model from {self.path}")
            self.model = self._hf_init(
                self.path,
                device,
                scalar_output=self.scalar_output,
                attn_dropout_prob=self.attn_dropout_prob,
                residual_dropout_prob=self.residual_dropout_prob,
                precision=precision,
                init_style="hf",
                qk_norm=self.qk_norm,
                qk_norm_eps=self.qk_norm_eps,
            )
        else:
            effective_init_style = init_style if self.model_name in all_configs else "hf"
            qk_norm_message = f", qk_norm_eps={self.qk_norm_eps:g}" if self.qk_norm else ""
            print(
                f"Loading model with name {self.model_name} "
                f"using {effective_init_style} initialization"
                f"{' with qk_norm' if self.qk_norm else ''}{qk_norm_message}"
            )
            self.model = self._hf_init(
                self.model_name,
                device,
                seed,
                scalar_output=self.scalar_output,
                attn_dropout_prob=self.attn_dropout_prob,
                residual_dropout_prob=self.residual_dropout_prob,
                precision=precision,
                init_style=effective_init_style,
                qk_norm=self.qk_norm,
                qk_norm_eps=self.qk_norm_eps,
            )
        self.initialized = True
        self.device = device

    def set_qk_norm(self, qk_norm=False, qk_norm_eps=DEFAULT_QK_NORM_EPS):
        if self.initialized:
            raise ValueError("set_qk_norm must be called before distribution_init.")
        self.qk_norm = qk_norm
        self.qk_norm_eps = qk_norm_eps

    def train(self, mode=True):
        self.training = mode
        self.model.train(mode)
        return self

    def eval(self):
        self.training = False
        self.model.eval()
        return self

    def logits_fn(self, input_ids, use_cache=False, bidirectional=False):
        if not bidirectional:
            outputs = self.model(
                input_ids=input_ids,
                past_key_values=self.past_key_values if use_cache else None,
            )
        else:
            batch_size, seq_len = input_ids.shape
            attention_mask = torch.ones((batch_size, 1, seq_len, seq_len), device=input_ids.device)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=self.past_key_values if use_cache else None,
            )

        if use_cache:
            self.past_key_values = outputs.past_key_values
        return self._subsample_logits(outputs.logits)

    def save(self, path):
        self.path = path

        if self.scalar_output:
            assert self.model.lm_head.out_features == 1
            expanded_head = nn.Linear(self.model.lm_head.in_features, 128256, bias=False).to(
                device=self.device,
                dtype=self.model.lm_head.weight.dtype,
            )
            expanded_head.weight.data = self.model.lm_head.weight.data.repeat(128256, 1).clone()
            self.model.lm_head = expanded_head

        self.model.save_pretrained(path)

    def load(self, device, precision="mp"):
        if self.path is None:
            raise ValueError(f"LMDistribution {self} does not have a path")
        self.model = self._hf_init(
            self.path,
            device,
            precision=precision,
            init_style="hf",
            qk_norm=self.qk_norm,
            qk_norm_eps=self.qk_norm_eps,
        )

    def set_path(self, path):
        self.path = path

    def to(self, device):
        self.model = self.model.to(device)
        return self

    def reset_cache(self):
        self.past_key_values = None
