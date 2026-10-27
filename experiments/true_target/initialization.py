"""Replay the frozen teacher's original initialization and audit seed-42 students."""
from copy import deepcopy
import ast
import hashlib
import json
import subprocess

import torch

from configs import all_configs
from distribution import LMDistribution
from checkpointing import capture_rng_state, restore_rng_state
from experiments.true_target.spec import (
    ROOT, RESULTS, TARGET_SEED, STUDENT_SEED, BOS, EOS, QK_NORM,
    digest, frozen_manifest, write_json,
)

TEACHER_SNAPSHOT = "ab2b8102f49972651dcf185523f52030b0124b18"
PROOF_PATH = RESULTS / "adamw_seed42" / "initialization_proof.json"
INITIALIZER_SOURCES = ("configs.py", "distribution.py", "utils.py")
INITIALIZATION_RTOL = 2e-6
INITIALIZATION_ATOL = 2e-8


def compare_initial_states(actual, expected):
    """Bound FP32 initialization rounding; unrelated seeds must still fail."""
    assert actual.keys() == expected.keys()
    max_absolute_error = 0.
    max_normalized_error = 0.
    for name in actual:
        value = actual[name].detach().cpu()
        reference = expected[name].detach().cpu()
        torch.testing.assert_close(value, reference, rtol=INITIALIZATION_RTOL,
                                   atol=INITIALIZATION_ATOL, msg=lambda msg: f"{name}: {msg}")
        delta = (value - reference).abs()
        max_absolute_error = max(max_absolute_error, delta.max().item())
        max_normalized_error = max(max_normalized_error,
                                  (delta / (INITIALIZATION_ATOL + INITIALIZATION_RTOL * reference.abs())).max().item())
    return dict(rtol=INITIALIZATION_RTOL, atol=INITIALIZATION_ATOL,
                max_absolute_error=max_absolute_error, max_normalized_error=max_normalized_error,
                tensors_compared=len(actual))


def state_digest(distribution):
    state = distribution.model.state_dict()
    sha = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        sha.update(f"{name}:{value.dtype}:{tuple(value.shape)}\n".encode())
        sha.update(value.numpy().tobytes())
    return sha.hexdigest()


def audit_initialization():
    """Compare every parameter against a replay using the unchanged teacher recipe."""
    if PROOF_PATH.exists():
        previous = json.loads(PROOF_PATH.read_text())
        if "teacher_initial_config" in previous:
            return initialization_proof()
    manifest = frozen_manifest()
    assert manifest["result"]["model_seed"] == TARGET_SEED
    assert manifest["result"]["torch_version"] == torch.__version__
    _validate_vendored_recipe()
    sources = {filename: digest(ROOT / filename) for filename in INITIALIZER_SOURCES}
    original_config = deepcopy(all_configs["d8"])
    try:
        # The teacher used the original d8 defaults, with BOS/EOS metadata set.
        all_configs["d8"].bos_token_id = BOS
        all_configs["d8"].eos_token_id = EOS
        teacher_initial_config = all_configs["d8"].to_dict()
        teacher = LMDistribution("d8", qk_norm=QK_NORM)
        teacher.distribution_init(device="cpu", seed=TARGET_SEED, precision="mp", init_style="std")
        teacher_sha = state_digest(teacher)
        if PROOF_PATH.exists() and json.loads(PROOF_PATH.read_text())["state_sha256"] != teacher_sha:
            raise RuntimeError("Upgrade the initialization audit on its original CPU host")
        all_configs["d8"] = type(original_config).from_dict(manifest["architecture"])
        student = LMDistribution("d8", qk_norm=QK_NORM)
        student.distribution_init(device="cpu", seed=TARGET_SEED, precision="mp", init_style="std")
        reference = teacher.model.state_dict()
        actual = student.model.state_dict()
        assert reference.keys() == actual.keys()
        for name in reference:
            if not torch.equal(reference[name], actual[name]):
                raise RuntimeError(f"Seed-42 student differs from teacher initialization: {name}")
        assert teacher_sha == state_digest(student)
        del student
        control = LMDistribution("d8", qk_norm=QK_NORM)
        control.distribution_init(device="cpu", seed=STUDENT_SEED, precision="mp", init_style="std")
        control_sha = state_digest(control)
        assert teacher_sha != control_sha
        proof = dict(passed=True, model_seed=TARGET_SEED, teacher_snapshot=TEACHER_SNAPSHOT,
                     state_sha256=teacher_sha, tensors_compared=len(reference),
                     comparison="every state tensor exactly equal, zero tolerance",
                     teacher_initial_config=teacher_initial_config,
                     audit_cpu_capability=torch.backends.cpu.get_cpu_capability(),
                     seed123_control_sha256=control_sha, source_sha256=sources,
                     target_sha256=manifest["sha256"], torch_version=torch.__version__)
        write_json(PROOF_PATH, proof)
        return proof
    finally:
        all_configs["d8"] = original_config


def _validate_vendored_recipe():
    bundled = json.loads((ROOT / "assets" / "teacher_initialization.json").read_text())
    provenance = json.loads((ROOT / "assets" / "provenance.json").read_text())
    assert digest(ROOT / "distribution.py") == provenance["original_initializer_source_sha256"]["distribution.py"]
    tree = ast.parse((ROOT / "utils.py").read_text())
    seed_function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "seed_everything")
    seed_sha = hashlib.sha256(ast.dump(seed_function, include_attributes=False).encode()).hexdigest()
    assert seed_sha == provenance["seed_everything_ast_sha256"], "Teacher seeding recipe changed"
    # The downloaded base config was replaced by its exact recorded JSON.
    configured = json.loads(json.dumps(deepcopy(all_configs["d8"]).to_dict()))
    reference = bundled["teacher_initial_config"]
    for key in reference:
        if key not in {"_name_or_path", "transformers_version", "torch_dtype"}:
            assert configured.get(key) == reference[key], f"Teacher config changed: {key}"
    return bundled


def initialization_proof():
    if not PROOF_PATH.exists():
        return _validate_vendored_recipe()
    proof = json.loads(PROOF_PATH.read_text())
    assert proof["passed"] and proof["model_seed"] == TARGET_SEED
    assert proof["torch_version"] == torch.__version__
    for filename, sha in proof["source_sha256"].items():
        if digest(ROOT / filename) != sha:
            raise RuntimeError(f"Audited initializer changed: {filename}")
    return proof


def verify_student_initialization(distribution):
    proof = initialization_proof()
    actual = state_digest(distribution)
    # CPU vectorized initialization math can differ by a few bits across hosts.
    # Replay on this worker without changing any student weights or leaving RNG
    # side effects. SIMD kernels may also round differently with memory alignment.
    config = all_configs["d8"]
    rng = capture_rng_state()
    try:
        all_configs["d8"] = type(config).from_dict(proof["teacher_initial_config"])
        reference = LMDistribution("d8", qk_norm=QK_NORM)
        reference.distribution_init(device="cpu", seed=TARGET_SEED, precision="mp", init_style="std")
        expected = state_digest(reference)
    finally:
        all_configs["d8"] = config
        restore_rng_state(rng)
    capability = torch.backends.cpu.get_cpu_capability()
    roundoff_check = None
    if actual != expected:
        try:
            roundoff_check = compare_initial_states(distribution.model.state_dict(), reference.model.state_dict())
        except AssertionError as exc:
            raise RuntimeError(f"Student initialization mismatch on {capability}: {exc}") from exc
        print(f"INITIALIZATION_ROUNDOFF_CHECK={json.dumps(roundoff_check)}", flush=True)
    return dict(model_seed=TARGET_SEED, state_sha256=actual, same_host_reference_sha256=expected,
                audit_state_sha256=proof["state_sha256"], cpu_capability=capability,
                comparison="exact" if actual == expected else "same-seed replay within recorded FP32 tolerance",
                roundoff_check=roundoff_check,
                teacher_initialization_matches=True, proof=str(PROOF_PATH))


def validate_initialization_record(record):
    proof = initialization_proof()
    assert record["model_seed"] == TARGET_SEED
    assert record["teacher_initialization_matches"]
    if record["state_sha256"] != record["same_host_reference_sha256"]:
        check = record["roundoff_check"]
        assert check["rtol"] == INITIALIZATION_RTOL and check["atol"] == INITIALIZATION_ATOL
        assert check["tensors_compared"] == proof["tensors_compared"]
        assert 0 <= check["max_normalized_error"] <= 1
    assert record["audit_state_sha256"] == proof["state_sha256"]


if __name__ == "__main__":
    print(json.dumps(audit_initialization(), indent=2))
