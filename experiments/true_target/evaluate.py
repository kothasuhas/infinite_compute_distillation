"""Independent test NLL and low-variance conditional KL to the frozen target."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.true_target.data import TokenRows
from experiments.true_target.native import load_decoder
from experiments.true_target.spec import *


def summary(values):
    values = np.concatenate(values).astype(np.float64)
    return {"mean": float(values.mean()), "se": float(values.std(ddof=1) / math.sqrt(len(values))),
            "sequences": len(values)}


@torch.inference_mode()
def evaluate_student(result_path):
    result_path = Path(result_path)
    result = json.loads(result_path.read_text())
    manifest = frozen_manifest()
    assert result["target_sha256"] == manifest["sha256"]
    student = load_decoder(result["model_path"])
    teacher = load_decoder(FROZEN)
    expected = teacher.config
    if result.get('student_model', 'd8') != 'd8':
        from experiments.model_sizes.spec import architecture_for
        expected = architecture_for(manifest['architecture'], result['student_model'])
        assert result['student_architecture'] == expected, 'Student architecture provenance changed'
    # Compare all architectural choices, including RoPE and QK norm.
    keys = ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "head_dim", "vocab_size", "rope_theta", "rope_scaling",
            "rms_norm_eps", "hidden_act", "tie_word_embeddings"]
    for key in keys:
        assert student.config[key] == expected[key], key
    assert student.config.get("qk_norm", False) == teacher.config.get("qk_norm", False)
    test = TokenRows(DATA / "samples_test")
    assert test.metadata["target_sha256"] == manifest["sha256"]
    assert len(test) == TEST_ROWS
    nlls, target_nlls, kls, entropies, expected_losses = [], [], [], [], []
    for start in range(0, len(test), 256):
        ids = torch.as_tensor(test[start:start + 256]["input_ids"], dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw, _ = student(ids[:, :-1])
        log_q = F.log_softmax(raw.float(), -1)
        nll = -log_q.gather(-1, ids[:, 1:, None]).squeeze(-1).mean(-1)
        nlls.append(nll.cpu().numpy())
        if start < KL_ROWS:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw_p, _ = teacher(ids[:, :-1])
            log_p = F.log_softmax(raw_p.float(), -1)
            p = log_p.exp()
            entropy = -(p * log_p).sum(-1).mean(-1)
            kl = (p * (log_p - log_q)).sum(-1).mean(-1)
            target_nll = -log_p.gather(-1, ids[:, 1:, None]).squeeze(-1).mean(-1)
            kls.append(kl.cpu().numpy())
            entropies.append(entropy.cpu().numpy())
            expected_losses.append((entropy + kl).cpu().numpy())
            target_nlls.append(target_nll.cpu().numpy())
    result["test"] = {"distribution": "true_target_samples", "nll": summary(nlls),
                      "target_nll_on_kl_prefixes": summary(target_nlls),
                      "conditional_kl": summary(kls), "target_conditional_entropy": summary(entropies),
                      "expected_cross_entropy": summary(expected_losses),
                      "note": "SE clusters by sequence; KL integrates vocabulary exactly on independent target prefixes"}
    write_json(result_path, result)
    print(f"FINAL_TEST={json.dumps(result['test'])}", flush=True)
    return result
