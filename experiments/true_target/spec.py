"""Fixed scientific choices for the first personal true-target experiment."""
from pathlib import Path
import hashlib
import json
import os

TOPIC = "true_target"
ROOT = Path(__file__).resolve().parents[2]
from settings import WORKDIR as SCRATCH
DATA = SCRATCH / "data" / TOPIC
RESULTS = SCRATCH / "cache" / TOPIC
FROZEN = SCRATCH / "ckpts" / "true_target_ctx16_v1"
PLOTS = ROOT / "plots"
CONTEXT = 16
PAYLOAD = CONTEXT - 1
BOS = 1
EOS = 2
VOCAB = 4096
BATCH = 64 * 1024 // CONTEXT
TARGET_STEPS = 10_000
TARGET_ROWS = TARGET_STEPS * BATCH
TARGET_LR = 0.003
LEARNING_RATES = [0.0003, 0.001, 0.003, 0.006, 0.01]
QUARTER_BATCH = BATCH // 4
QUARTER_BATCH_LEARNING_RATES = [0.0001] + LEARNING_RATES[:-1]
MUONH_LEARNING_RATES = [0.001, 0.003, 0.01, 0.03, 0.1]
HORIZON_STEPS = [1024, 2048, 4096, 8192, 16384]
HORIZONS = [steps * BATCH * PAYLOAD for steps in HORIZON_STEPS]
TUNE_ROWS = 65_536
TEST_ROWS = 262_144
KL_ROWS = 65_536
SAMPLE_SEEDS = {"train": 202610220, "tune": 202610221, "test": 202610222}
TARGET_SEED = 42
STUDENT_SEED = 123
MODEL_SIZE_STUDENTS = ('d6', 'd7', 'd9', 'd10', 'd11', 'd12')
QK_NORM = False  # Actual LMDistribution/train default and original d8 AdamW recipe.
WHITENED_OBJECTIVES = {
    'kl_whitened_mse_scheduled': 'adamw_wmse_scheduled_seed42',
    'whitened_mse_only': 'adamw_wmse_only_seed42',
    'kl_whitened_mse_fixed': 'adamw_wmse_fixed_seed42',
}
WHITENED_CE_OBJECTIVE = 'whitened_teacher_cross_entropy'


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_manifest():
    manifest = json.loads((FROZEN / "manifest.json").read_text())
    for name, sha in manifest["sha256"].items():
        if digest(FROZEN / name) != sha:
            raise RuntimeError(f"Frozen true target changed: {name}")
    return manifest


def student_id(tokens, lr, student_seed=STUDENT_SEED, student_model='d8'):
    return f"{student_model}-t{tokens}-lr{lr:g}-seed{student_seed}"


def experiment_variant(optimizer_name="adamw", batch_size=BATCH, student_seed=STUDENT_SEED, objective="sample_nll",
                       initialization="random", training_source="teacher_samples", student_model='d8'):
    if student_model != 'd8':
        if student_model not in MODEL_SIZE_STUDENTS or (
                optimizer_name, batch_size, student_seed, objective, initialization, training_source) != (
                'adamw', BATCH, STUDENT_SEED, 'sample_nll', 'random', 'teacher_samples'):
            raise ValueError('Model-size comparisons require the default AdamW sample-training baseline')
        return f'adamw_{student_model}_seed{STUDENT_SEED}'
    if training_source == "dclm":
        if (optimizer_name, batch_size, student_seed, objective, initialization) != (
                "adamw", BATCH, TARGET_SEED, "teacher_cross_entropy", "random"):
            raise ValueError("DCLM-input distillation requires AdamW, batch 4096, seed 42, and random initialization")
        return "adamw_logits_dclm_seed42"
    if training_source != "teacher_samples":
        raise ValueError(f"Unsupported training input source: {training_source}")
    if initialization == "teacher_checkpoint":
        if (optimizer_name, batch_size, student_seed) != ("adamw", BATCH, TARGET_SEED):
            raise ValueError("Teacher-checkpoint ablation requires AdamW, batch 4096, RNG seed 42")
        if objective in {"sample_nll", "teacher_cross_entropy"}:
            return "adamw_logits_from_teacher" if objective == "teacher_cross_entropy" else "adamw_from_teacher"
        raise ValueError(objective)
    if initialization != "random":
        raise ValueError(f"Unsupported student initialization: {initialization}")
    if objective in WHITENED_OBJECTIVES or objective == WHITENED_CE_OBJECTIVE:
        if (optimizer_name, batch_size, student_seed) != ('adamw', BATCH, TARGET_SEED):
            raise ValueError('Whitened-logit comparisons require AdamW, batch 4096, seed 42')
        return 'adamw_wce_seed42' if objective == WHITENED_CE_OBJECTIVE else WHITENED_OBJECTIVES[objective]
    if objective == "teacher_cross_entropy":
        if (optimizer_name, batch_size, student_seed) == ("adamw", BATCH, TARGET_SEED):
            return "adamw_logits_seed42"
        raise ValueError("Logit distillation comparison requires AdamW, batch 4096, seed 42")
    if objective != "sample_nll":
        raise ValueError(f"Unsupported training objective: {objective}")
    if student_seed != STUDENT_SEED:
        if (optimizer_name, batch_size, student_seed) == ("adamw", BATCH, TARGET_SEED):
            return "adamw_seed42"
        raise ValueError(f"Unsupported optimizer/batch/seed comparison: {optimizer_name}, {batch_size}, {student_seed}")
    variants = {("adamw", BATCH): "", ("adamh", BATCH): "adamh", ("muonh", BATCH): "muonh",
                ("adamw", QUARTER_BATCH): "adamw_bs1024"}
    try:
        return variants[optimizer_name, batch_size]
    except KeyError:
        raise ValueError(f"Unsupported optimizer/batch comparison: {optimizer_name}, {batch_size}") from None


def experiment_learning_rates(optimizer_name="adamw", batch_size=BATCH, student_seed=STUDENT_SEED, objective="sample_nll",
                              initialization="random", training_source="teacher_samples", student_model='d8'):
    variant = experiment_variant(optimizer_name, batch_size, student_seed, objective, initialization, training_source, student_model)
    if variant == "muonh":
        return MUONH_LEARNING_RATES
    return QUARTER_BATCH_LEARNING_RATES if variant == "adamw_bs1024" else LEARNING_RATES
