"""Adapter for the unmodified, pinned Assignment 2 Hyperball implementation."""
from pathlib import Path

from experiments.true_target.assignment2_hyperball import AdamH, build_adamh_parameter_groups
from experiments.true_target.spec import digest

SOURCE_COMMIT = "069e18c52c93a0c6626b00f1c79de070ba30275f"
SOURCE_URL = f"https://github.com/deep-learning-alchemy/assignments/blob/{SOURCE_COMMIT}/experiments/a2/hyperball.py"
SOURCE_SHA256 = "3e959f40e30de794ef2352a955cf1bf9b5c8361bb88d9839591fdd821239e35d"


def provenance():
    path = Path(__file__).with_name("assignment2_hyperball.py")
    if digest(path) != SOURCE_SHA256:
        raise RuntimeError("The copied Assignment 2 Hyperball implementation changed")
    return dict(source_url=SOURCE_URL, source_commit=SOURCE_COMMIT, source_sha256=SOURCE_SHA256)


def build_optimizer(model, optimizer_name, learning_rate, weight_decay, beta1, beta2,
                    masked_weight_decay=True, adamh_adam_lr=None, optimizer_epsilon=1e-8):
    if optimizer_name != "adamh" or weight_decay != 0:
        raise ValueError("Assignment 2 AdamH requires optimizer_name='adamh' and weight_decay=0")
    source = provenance()
    groups, config = build_adamh_parameter_groups(model, learning_rate, adamh_adam_lr)
    config.update(source)
    return AdamH(groups, betas=(beta1, beta2), eps=optimizer_epsilon), config
