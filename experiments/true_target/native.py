"""Inference-only Llama d8 in plain PyTorch. No transformers or HF generation.

The state-dict names match the trainer so a strict load checks every weight.
Both full-prefix and incremental KV-cache forward passes are supported.
"""
import json
import math
from pathlib import Path

import torch
from torch import nn

import accelerator
from torch.nn import functional as F
from safetensors.torch import load_file


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * value.to(dtype)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.head_dim = config["head_dim"]
        bias = config.get("attention_bias", False)
        self.q_proj = nn.Linear(width, self.heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.heads * self.head_dim, width, bias=bias)
        self.qk_norm = config.get("qk_norm", False)
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, config.get("qk_norm_eps", 1e-5))
            self.k_norm = RMSNorm(self.head_dim, config.get("qk_norm_eps", 1e-5))

    def forward(self, x, cos, sin, past=None):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)

        def rotate(y):
            first, second = y.chunk(2, dim=-1)
            return y * cos + torch.cat((-second, first), -1) * sin

        q, k = rotate(q), rotate(k)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        cache = (k, v)
        if self.heads != self.kv_heads:
            groups = self.heads // self.kv_heads
            k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
        if past is not None and length != 1:
            raise ValueError("Cached decoding accepts one token per step")
        out = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        return self.o_proj(out.transpose(1, 2).contiguous().view(batch, length, -1)), cache


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, intermediate = config["hidden_size"], config["intermediate_size"]
        bias = config.get("mlp_bias", False)
        self.gate_proj = nn.Linear(width, intermediate, bias=bias)
        self.up_proj = nn.Linear(width, intermediate, bias=bias)
        self.down_proj = nn.Linear(intermediate, width, bias=bias)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.self_attn = Attention(config)
        self.mlp = MLP(config)

    def forward(self, x, cos, sin, past=None):
        a, cache = self.self_attn(self.input_layernorm(x), cos, sin, past)
        x = x + a
        return x + self.mlp(self.post_attention_layernorm(x)), cache


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        assert config["hidden_act"] == "silu"
        assert not config["tie_word_embeddings"]
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config["vocab_size"], config["hidden_size"])
        self.model.layers = nn.ModuleList([Block(config) for _ in range(config["num_hidden_layers"])])
        self.model.norm = RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.lm_head = nn.Linear(config["hidden_size"], config["vocab_size"], bias=False)
        dim = config["head_dim"]
        inv = 1.0 / (config["rope_theta"] ** (torch.arange(0, dim, 2).float() / dim))
        scaling = config.get("rope_scaling")
        if scaling:
            assert scaling["rope_type"] == "llama3"
            wave = 2 * math.pi / inv
            old = scaling["original_max_position_embeddings"]
            low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
            smooth = (old / wave - low) / (high - low)
            adjusted = torch.where(wave > old / low, inv / scaling["factor"], inv)
            middle = (wave >= old / high) & (wave <= old / low)
            inv = torch.where(middle, (1 - smooth) * adjusted / scaling["factor"] + smooth * adjusted, adjusted)
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, ids, past=None, last_only=False):
        offset = 0 if past is None else past[0][0].shape[2]
        x = self.model.embed_tokens(ids)
        positions = torch.arange(offset, offset + ids.shape[1], device=ids.device).float()
        phase = torch.outer(positions, self.inv_freq.float())
        phase = torch.cat((phase, phase), -1)
        cos, sin = phase.cos()[None, None].to(x.dtype), phase.sin()[None, None].to(x.dtype)
        caches = []
        for i, block in enumerate(self.model.layers):
            x, cache = block(x, cos, sin, None if past is None else past[i])
            caches.append(cache)
        x = self.model.norm(x)
        if last_only:
            x = x[:, -1:]
        return self.lm_head(x), caches


def load_decoder(path, device=None):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    decoder = Decoder(config)
    decoder.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    decoder.requires_grad_(False).eval().to(device or accelerator.device())
    return decoder
