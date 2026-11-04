"""is_top must find the final norm and lm_head however the model is wrapped: the optimizer factory gets the Distribution, whose names
start with model.model. and model.lm_head. Those two once stayed at 1x LR with no message. No training."""
import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import p1_init  # noqa: E402


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model


def test_is_top_same_through_the_distribution():
    config = LlamaConfig(vocab_size=8, hidden_size=8, intermediate_size=8, num_hidden_layers=3, num_attention_heads=2)
    hf = LlamaForCausalLM(config)
    direct = {id(p) for n, p in hf.named_parameters() if p1_init.is_top(n, 1)}
    wrapped = {id(p) for n, p in Wrapper(hf).named_parameters() if p1_init.is_top(n, 1)}
    assert direct == wrapped
    assert {id(hf.lm_head.weight), id(hf.model.norm.weight), id(hf.model.layers[1].mlp.up_proj.weight)} <= wrapped
    assert not {id(hf.model.layers[0].mlp.up_proj.weight), id(hf.model.embed_tokens.weight)} & wrapped


def test_hf_name():
    for name in ("model.model.norm.weight", "model.norm.weight", "_orig_mod.model.norm.weight"):
        assert p1_init.hf_name(name) == "model.norm.weight"
    for name in ("model.lm_head.weight", "lm_head.weight"):
        assert p1_init.hf_name(name) == "lm_head.weight"
    assert p1_init.layer_of(p1_init.hf_name("model.model.layers.3.mlp.up_proj.weight")) == 3
