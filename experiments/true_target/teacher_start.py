"""Start students at the trained frozen teacher, with an independent fresh optimizer."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from experiments.true_target.initialization import state_digest
from experiments.true_target.spec import FROZEN, DATA, TARGET_SEED, frozen_manifest, write_json


def copy_exact_state(student, reference):
    student.model.load_state_dict(reference, strict=True)
    actual = student.model.state_dict()
    assert actual.keys() == reference.keys()
    for name, expected in reference.items():
        value = actual[name].detach().cpu()
        if value.dtype != expected.dtype or not torch.equal(value, expected.cpu()):
            raise RuntimeError(f"Student is not an exact teacher copy: {name}")
    return len(actual)


def initialize_from_teacher(student):
    manifest = frozen_manifest()
    reference = load_file(str(FROZEN / "model.safetensors"), device="cpu")
    tensors = copy_exact_state(student, reference)
    print(f"STUDENT_INIT_FROM_TRAINED_TEACHER: {tensors} exact tensors; "
          f"weights_sha256={manifest['sha256']['model.safetensors']}", flush=True)
    return dict(mode="teacher_checkpoint", exact=True, source=str(FROZEN),
                source_sha256=manifest["sha256"], tensors_compared=tensors,
                state_sha256=state_digest(student), optimizer_state_loaded=False)


def validate_teacher_start(record, manifest=None):
    manifest = manifest or frozen_manifest()
    assert record["mode"] == "teacher_checkpoint" and record["exact"]
    assert record["source_sha256"] == manifest["sha256"]
    assert record["tensors_compared"] == 75 and not record["optimizer_state_loaded"]


@torch.no_grad()
def heldout_teacher_metrics(student, rows, teacher):
    ids = torch.as_tensor(rows[:512]["input_ids"], dtype=torch.long, device=student.device)
    prefixes = ids[:, :-1]
    was_training = student.model.training
    student.eval()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = student.model(input_ids=prefixes, use_cache=False).logits
            reference, _ = teacher(prefixes)
        log_q = F.log_softmax(logits.float(), -1)
        log_p = F.log_softmax(reference.float(), -1)
        p = log_p.exp()
        return dict(target_conditional_kl=float((p * (log_p - log_q)).sum(-1).mean()),
                    target_expected_cross_entropy=float(-(p * log_q).sum(-1).mean()),
                    kl_validation_sequences=len(ids))
    finally:
        student.train(was_training)


def ensure_baseline(output):
    """Evaluate unchanged trained-teacher weights once, before any ablation updates."""
    from configs import all_configs
    from distribution import LMDistribution
    from experiments.true_target.data import TokenRows
    from experiments.true_target.evaluate import evaluate_student
    from experiments.true_target.train import nll
    output = Path(output)
    path = output / "teacher_checkpoint_baseline.json"
    manifest = frozen_manifest()
    if path.exists():
        baseline = json.loads(path.read_text())
        validate_teacher_start(baseline["initialization"], manifest)
        if "test" in baseline:
            assert abs(baseline["test"]["conditional_kl"]["mean"]) < 1e-7
            return baseline
        return evaluate_student(path)
    config = all_configs["d8"]
    try:
        all_configs["d8"] = type(config).from_dict(manifest["architecture"])
        student = LMDistribution("d8")
        student.distribution_init(device="cuda:0", seed=TARGET_SEED, precision="mp")
        initial = initialize_from_teacher(student)
        loss = nll(student, TokenRows(DATA / "samples_tune"))
        baseline = dict(name="unchanged-trained-teacher", model_path=str(FROZEN),
                        complete=True, input_tokens=0, predicted_tokens=0,
                        final_validation_nll=loss, initialization=initial,
                        target_sha256=manifest["sha256"])
        write_json(path, baseline)
        del student
        result = evaluate_student(path)
        assert abs(result["test"]["conditional_kl"]["mean"]) < 1e-7
        return result
    finally:
        all_configs["d8"] = config
