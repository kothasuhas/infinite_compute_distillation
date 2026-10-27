"""Pinned adapter for the repository's existing PyTorch MuonH implementation."""
import hashlib
import json

from experiments.true_target.muon_backend import factory
from experiments.true_target.assignment2_hyperball import ADAMH_DEFAULT_ADAM_LR_RATIO
from experiments.true_target.spec import ROOT, digest

COMPONENT_SHA256 = {'experiments/true_target/muon_backend.py': 'ebb665f2e266e0c0b90911e6546ba0cc6c3d73904b479d710f4cd049afd3ea52', 'optimizers.py': '52500372b248fa36e49b967cebb8f2df11c95eb5ff6e1245e651a5878ad8365f'}
UPSTREAM_URL = "https://github.com/marin-community/levanter/blob/main/src/levanter/optim/muonh.py"


def provenance():
    for path, expected in COMPONENT_SHA256.items():
        if digest(ROOT / path) != expected:
            raise RuntimeError(f"Pinned MuonH component changed: {path}")
    return dict(implementation="existing_repo_pytorch_muonh",
                source_sha256=hashlib.sha256(json.dumps(COMPONENT_SHA256, sort_keys=True).encode()).hexdigest(),
                component_sha256=COMPONENT_SHA256, upstream_url=UPSTREAM_URL,
                momentum=.95, nesterov=True, ns_steps=5,
                routing_convention="MuonH hidden Linear weights; AdamH lm_head; Adam embeddings, norms and biases")


def build_optimizer(model, optimizer_name, learning_rate, weight_decay, beta1, beta2,
                    masked_weight_decay=True, adamh_adam_lr=None, optimizer_epsilon=1e-8):
    if optimizer_name != "muonh" or weight_decay != 0:
        raise ValueError("MuonH requires optimizer_name='muonh' and weight_decay=0")
    aux_lr = learning_rate * ADAMH_DEFAULT_ADAM_LR_RATIO if adamh_adam_lr is None else adamh_adam_lr
    optimizer, config = factory(model, "muonh", learning_rate, 0., beta2, beta1=beta1,
                                masked_weight_decay=masked_weight_decay, adamh_adam_lr=aux_lr,
                                optimizer_epsilon=optimizer_epsilon)
    config.update(provenance())
    return optimizer, config
