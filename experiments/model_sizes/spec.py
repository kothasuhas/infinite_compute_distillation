"""The original hard_dl get_depth_config recipe, using the pinned teacher config.

For depth d: width=64*d, MLP=3.5*width, d attention/KV heads, head dimension 64.
All other choices, including token IDs and RoPE, come from the same frozen target.
"""
from copy import deepcopy
import json

from experiments.true_target.spec import MODEL_SIZE_STUDENTS, RESULTS, STUDENT_SEED

MODELS = MODEL_SIZE_STUDENTS
ALL_MODELS = ('d6', 'd7', 'd8', 'd9', 'd10', 'd11', 'd12')
OUTPUT = RESULTS / 'model_sizes_pipeline'


def architecture_for(teacher, model):
    if model not in ALL_MODELS:
        raise ValueError(f'Unsupported model size: {model}')
    config = deepcopy(teacher)
    if model == 'd8':
        return config
    depth = int(model[1:])
    config.update(hidden_size=64*depth, intermediate_size=224*depth,
                  num_hidden_layers=depth, head_dim=64,
                  num_attention_heads=depth, num_key_value_heads=depth)
    return config


def parameter_count(config):
    if (config.get('attention_bias', False) or config.get('mlp_bias', False)
            or config.get('tie_word_embeddings', False) or config.get('qk_norm', False)):
        raise ValueError('Parameter formula assumes the original untied, bias-free, no-QK-norm recipe')
    h, i, d, v = (config[k] for k in ('hidden_size', 'intermediate_size', 'num_hidden_layers', 'vocab_size'))
    assert config['num_attention_heads'] == config['num_key_value_heads'] == h // 64
    return 2*v*h + d*(4*h*h + 3*h*i + 2*h) + h


def method_for(model):
    return 'adamw_seed123' if model == 'd8' else f'adamw_{model}_seed{STUDENT_SEED}'


def result_path(model, tokens, lr):
    from experiments.true_target.spec import student_id
    folder = RESULTS if model == 'd8' else RESULTS / method_for(model)
    return folder / f'{student_id(tokens, lr, student_model=model)}.json'


def result_row(model, tokens, lr):
    path = result_path(model, tokens, lr)
    return json.loads(path.read_text()) if path.exists() else {}


def finished(row):
    return bool(row.get('complete') and ('test' in row or row.get('divergent')))
