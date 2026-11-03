"""Existing hard_dl recipe with target validation and immutable publication."""
import json
import math
from copy import deepcopy
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from settings import WANDB_ENABLED
from distribution import LMDistribution
from experiments.true_target.data import TokenRows
from experiments.true_target.spec import *
from loss_utils import evaluate_sequence_log_prob_fn
from train import train, autocast_context
from utils import create_batches


def nll(model, rows):
    with autocast_context("mp"):
        return evaluate_sequence_log_prob_fn(model, create_batches(rows, 512))


def train_model(kind, tokens=None, lr=TARGET_LR, debug=False, optimizer_name="adamw", batch_size=BATCH,
                student_seed=STUDENT_SEED, objective="sample_nll", initialization="random",
                training_source="teacher_samples", student_model='d8'):
    is_target = kind == "target"
    variant = experiment_variant(optimizer_name, batch_size, student_seed, objective, initialization, training_source, student_model)
    if is_target and variant:
        raise ValueError("The true target is fixed; optimizer variants apply only to students")
    output = RESULTS / variant if variant else RESULTS
    num_micro_batches = batch_size // 1024
    matched_initialization = (variant in {"adamw_seed42", "adamw_logits_seed42", "adamw_logits_dclm_seed42"}
                              or objective in WHITENED_OBJECTIVES or objective == WHITENED_CE_OBJECTIVE)
    teacher_start = initialization == "teacher_checkpoint"
    training_loss_fn = None
    objective_info = None
    if objective == "teacher_cross_entropy":
        from experiments.true_target.logit_distillation import LogitDistillationLoss, provenance
        training_loss_fn = LogitDistillationLoss()
        objective_info = provenance()
    elif objective in WHITENED_OBJECTIVES:
        from experiments.true_target.whitened_mse import WhitenedDistillationLoss, provenance
        training_loss_fn = WhitenedDistillationLoss(objective)
        objective_info = provenance(objective)
    elif objective == WHITENED_CE_OBJECTIVE:
        from experiments.true_target.whitened_ce import WhitenedCrossEntropyLoss, provenance
        training_loss_fn = WhitenedCrossEntropyLoss()
        objective_info = provenance()
    optimizer_factory = None
    optimizer_info = dict(name=optimizer_name, weight_decay=0.1, beta1=0.9, beta2=0.95,
                          epsilon=1e-8, grad_clip=1.0, warmup_fraction=0.01, schedule="cos")
    if optimizer_name == "adamh":
        from experiments.true_target.adamh import build_optimizer, provenance
        from experiments.true_target.assignment2_hyperball import ADAMH_DEFAULT_ADAM_LR_RATIO
        optimizer_factory = build_optimizer
        optimizer_info.update(weight_decay=0.0, adam_lr_ratio=ADAMH_DEFAULT_ADAM_LR_RATIO,
                              **provenance())
    elif optimizer_name == "muonh":
        from experiments.true_target.muonh import build_optimizer, provenance
        from experiments.true_target.assignment2_hyperball import ADAMH_DEFAULT_ADAM_LR_RATIO
        optimizer_factory = build_optimizer
        optimizer_info.update(weight_decay=0.0, adam_lr_ratio=ADAMH_DEFAULT_ADAM_LR_RATIO,
                              **provenance())
    if is_target and (FROZEN / "manifest.json").exists() and not debug:
        manifest = frozen_manifest()
        write_json(ROOT / "experiments" / TOPIC / "TARGET.json", manifest)
        return manifest
    target = None if is_target else frozen_manifest()
    architecture = None if is_target else target['architecture']
    if student_model != 'd8':
        from experiments.model_sizes.spec import architecture_for
        architecture = architecture_for(target['architecture'], student_model)
    target_kind = 'trained' if target is None else target.get('target_kind', 'trained')
    if not is_target:
        if tokens not in HORIZONS and not debug:
            raise ValueError(tokens)
    count = TARGET_ROWS if is_target else tokens // PAYLOAD
    if debug:
        count = batch_size * 8
    assert count % batch_size == 0
    input_provenance = None
    if is_target:
        dataset = TokenRows(DATA / "dclm_train", count)
    else:
        from experiments.true_target.training_data import student_training_data
        dataset, input_provenance = student_training_data(count, training_source, target)
    validation = TokenRows(DATA / ("dclm_validation" if is_target else "samples_tune"), 4096)
    name = (f"{'target' if is_target else 'student'}-debug" if debug
            else ("target-v1" if is_target else student_id(tokens, lr, student_seed, student_model)))
    log_path = output / f"{name}.history.jsonl"
    result_path = output / f"{name}.json"
    output.mkdir(parents=True, exist_ok=True)
    if result_path.exists() and not debug and not is_target:
        result = json.loads(result_path.read_text())
        if result.get("complete"):
            if result.get('student_model', 'd8') != student_model:
                raise RuntimeError('Student model size changed in cached result')
            if student_model != 'd8' and result.get('student_architecture') != architecture:
                raise RuntimeError('Student architecture changed in cached result')
            if result["model_seed"] != student_seed:
                raise RuntimeError("Student seed mismatch in cached result")
            if result.get('target_kind', 'trained') != target_kind:
                raise RuntimeError('Target kind mismatch in cached result')
            if result.get("training_objective", "sample_nll") != objective:
                raise RuntimeError("Training objective mismatch in cached result")
            if result.get("student_initialization", "random") != initialization:
                raise RuntimeError("Student initialization mismatch in cached result")
            if result.get("training_source", "teacher_samples") != training_source:
                raise RuntimeError("Training input distribution mismatch in cached result")
            if (training_source == "dclm" or student_model != 'd8') and result.get("training_data") != input_provenance:
                raise RuntimeError("Training data changed in cached result")
            if objective_info is not None and result.get("distillation") != objective_info:
                raise RuntimeError("Logit distillation implementation changed in cached result")
            if optimizer_name in {"adamh", "muonh"} and result.get("optimizer") != optimizer_info:
                raise RuntimeError("Optimizer implementation or configuration changed in cached student")
            if (variant == "adamw_bs1024" or matched_initialization or teacher_start or student_model != 'd8') and (result.get("batch_size") != batch_size
                                              or result.get("optimizer") != optimizer_info):
                raise RuntimeError("AdamW configuration changed in cached student")
            if matched_initialization:
                from experiments.true_target.initialization import validate_initialization_record
                validate_initialization_record(result["initialization"])
            if teacher_start:
                from experiments.true_target.teacher_start import validate_teacher_start
                validate_teacher_start(result["initialization"], target)
            if not is_target and result["target_sha256"] != target["sha256"]:
                raise RuntimeError("Target mismatch in cached student")
            if "test" not in result and not result.get("divergent"):
                from experiments.true_target.evaluate import evaluate_student
                return evaluate_student(result_path)
            return result
    history = []
    monitor_teacher = None
    initialization_path = output / f"{name}.initialization.json"

    def record(model, step, stats):
        nonlocal monitor_teacher
        if teacher_start:
            from experiments.true_target.native import load_decoder
            from experiments.true_target.teacher_start import heldout_teacher_metrics
            if monitor_teacher is None:
                monitor_teacher = load_decoder(FROZEN, device=model.device)
                if training_loss_fn is not None:
                    training_loss_fn.teacher = monitor_teacher
            stats.update(heldout_teacher_metrics(model, validation, monitor_teacher))
        if not is_target:
            stats["target_sample_val_loss"] = stats["val_loss"]
        if objective in WHITENED_OBJECTIVES:
            stats['mse_multiplier'] = training_loss_fn.multiplier
        record = dict(step=step, input_tokens=step * batch_size * CONTEXT,
                      predicted_tokens=step * batch_size * PAYLOAD,
                      training_objective=objective,
                      training_source="dclm" if is_target else training_source,
                      validation_distribution="dclm" if is_target else "true_target_samples",
                      validation_sequences=len(validation), **stats)
        history.append(record)
        with log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def initial(model):
        if matched_initialization:
            from experiments.true_target.initialization import verify_student_initialization
            write_json(initialization_path, verify_student_initialization(model))
        if teacher_start:
            from experiments.true_target.teacher_start import initialize_from_teacher
            write_json(initialization_path, initialize_from_teacher(model))
            record(model, 0, dict(val_loss=nll(model, validation)))
        if is_target:
            value = nll(model, validation)
            history.append(dict(step=0, val_loss=value))
            with log_path.open("a") as f:
                f.write(json.dumps(history[-1]) + "\n")

    start = time.time()
    from configs import all_configs
    if not is_target:
        # Construct students from the frozen target's config, so later changes
        # to the repository's d8 defaults cannot change this comparison.
        # HF config construction can normalize nested mappings in place. Keep
        # the recorded JSON architecture independent of that mutable object.
        all_configs[student_model] = type(all_configs["d8"]).from_dict(deepcopy(architecture))
        assert bool(target["architecture"].get("qk_norm", False)) == QK_NORM
    all_configs[student_model].bos_token_id = BOS
    all_configs[student_model].eos_token_id = EOS
    dist = train(LMDistribution(student_model), dataset, validation, learning_rate=lr,
                 num_epochs=1.0, batch_size=batch_size, num_micro_batches=num_micro_batches,
                 num_evals=30 if not debug else 2, weight_decay=optimizer_info["weight_decay"],
                 grad_norm=1.0, data_seed=TARGET_SEED if is_target else None,
                 model_seed=TARGET_SEED if is_target else student_seed,
                 dataset_name=f"ctx16-{variant + '-' if variant else ''}{name}",
                 optimizer_name=optimizer_name, optimizer_factory=optimizer_factory,
                 wandb_tags=["infinite_compute_distillation", TOPIC, kind, student_model, "ctx16", optimizer_name],
                 wandb_online=WANDB_ENABLED and not debug, save_model=True, force_run=debug,
                 qk_norm=QK_NORM, eval_batch_size=512, torch_compile=False,
                 async_checkpointing=not bool(variant),
                 checkpoint_interval_steps=1000, post_eval_callback=record,
                 post_init_callback=initial, training_loss_fn=training_loss_fn,
                 training_objective=objective)
    initial_record = {}
    if matched_initialization:
        from experiments.true_target.initialization import validate_initialization_record
        initial_record = json.loads(initialization_path.read_text())
        validate_initialization_record(initial_record)
    if teacher_start:
        from experiments.true_target.teacher_start import validate_teacher_start
        initial_record = json.loads(initialization_path.read_text())
        validate_teacher_start(initial_record, target)
    outcome = getattr(dist, "training_outcome", {})
    if not outcome and dist.path and (Path(dist.path) / "model.safetensors").exists():
        # The shared trainer exports HF-format weights only at the completed horizon.
        # A prior job can stop after export but before our metrics/freeze transaction.
        outcome = dict(completed_steps=count // batch_size, total_steps=count // batch_size,
                       resumed_from_completed_export=True)
        if log_path.exists():
            history = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    if not outcome.get("completed_steps") == count // batch_size:
        if not is_target and outcome.get("nonfinite"):
            result = dict(name=name, kind=kind, lr=lr, model_seed=student_seed,
                          optimizer=optimizer_info, training_objective=objective, student_initialization=initialization,
                          training_source=training_source, training_data=input_provenance,
                          batch_size=batch_size, num_micro_batches=num_micro_batches,
                          input_tokens=count * CONTEXT, predicted_tokens=count * PAYLOAD,
                          complete=True, divergent=True, final_validation_nll=None,
                          target_sha256=target["sha256"], outcome=outcome)
            result['target_kind'] = target_kind
            if student_model != 'd8':
                result.update(student_model=student_model, student_architecture=architecture)
            if initial_record:
                result["initialization"] = initial_record
            if objective_info is not None:
                result["distillation"] = objective_info
                result["distillation_training"] = training_loss_fn.diagnostics()
            write_json(result_path, result)
            return result
        raise RuntimeError(f"Incomplete training: {outcome}")
    if training_loss_fn is not None and training_loss_fn.calls:
        diagnostics = training_loss_fn.diagnostics()
        assert diagnostics["teacher_frozen"]
        assert diagnostics["supervised_positions"] == count * PAYLOAD
        assert diagnostics["teacher_forward_calls"] == (count // batch_size) * num_micro_batches
    full_validation = TokenRows(DATA / ("dclm_validation" if is_target else "samples_tune"))
    loss = nll(dist, full_validation)
    result = dict(name=name, kind=kind, lr=lr, model_seed=TARGET_SEED if is_target else student_seed,
                  optimizer=optimizer_info, training_objective=objective, student_initialization=initialization,
                  training_source="dclm" if is_target else training_source, training_data=input_provenance,
                  batch_size=batch_size, num_micro_batches=num_micro_batches,
                  input_tokens=count * CONTEXT, predicted_tokens=count * PAYLOAD,
                  final_validation_nll=loss, model_path=str(dist.path), complete=True,
                  validation_distribution="dclm" if is_target else "true_target_samples",
                  final_validation_sequences=len(full_validation),
                  outcome=outcome, elapsed_seconds=time.time() - start,
                  history=history, qk_norm=QK_NORM,
                  gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                  target_sha256=None if is_target else target["sha256"])
    result['target_kind'] = target_kind
    if student_model != 'd8':
        from experiments.model_sizes.spec import parameter_count
        actual_parameters = sum(p.numel() for p in dist.model.parameters())
        assert actual_parameters == parameter_count(architecture)
        result.update(student_model=student_model, student_architecture=architecture,
                      student_parameter_count=actual_parameters)
    if initial_record:
        result["initialization"] = initial_record
    if objective_info is not None:
        result["distillation"] = objective_info
        result["distillation_training"] = training_loss_fn.diagnostics()
    if not is_target:
        result["final_target_sample_validation_nll"] = loss
    write_json(result_path, result)
    if is_target and not debug:
        random_loss = next(x["val_loss"] for x in history if x["step"] == 0)
        if not (math.isfinite(loss) and loss < random_loss - 0.5 and loss < 6.5):
            raise RuntimeError(f"True target failed validation: random={random_loss}, trained={loss}")
        if FROZEN.exists():
            raise FileExistsError("Refusing to replace an existing frozen target")
        staging = FROZEN.with_name(FROZEN.name + ".staging")
        if staging.exists():
            for p in staging.iterdir():
                p.chmod(0o644)
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        for filename in ("config.json", "model.safetensors"):
            shutil.copy2(Path(dist.path) / filename, staging / filename)
        config_path = staging / "config.json"
        config = json.loads(config_path.read_text())
        config.update(bos_token_id=BOS, eos_token_id=EOS)
        write_json(config_path, config)
        manifest = dict(version="true_target_ctx16_v1", result=result,
                        architecture=config, context_length=CONTEXT,
                        dtype="fp32 weights; bf16 autocast matmuls", random_validation_nll=random_loss,
                        trained_validation_nll=loss,
                        dclm_train_sha256=dataset.metadata["sha256"],
                        dclm_validation_sha256=full_validation.metadata["sha256"],
                        optimizer=dict(name="adamw", lr=lr, weight_decay=0.1, beta1=0.9, beta2=0.95,
                                       grad_clip=1.0, warmup_fraction=0.01, schedule="cos", masked_weight_decay=True),
                        frozen_path=str(FROZEN),
                        sha256={f: digest(staging / f) for f in ("config.json", "model.safetensors")})
        write_json(staging / "manifest.json", manifest)
        for p in staging.iterdir():
            p.chmod(0o444)
        staging.rename(FROZEN)
        FROZEN.chmod(0o555)
        write_json(ROOT / "experiments" / TOPIC / "TARGET.json", manifest)
        print(f"FROZEN_TRUE_TARGET={FROZEN}\n{json.dumps(manifest, indent=2)}", flush=True)
    elif not is_target and not debug:
        from experiments.true_target.evaluate import evaluate_student
        evaluate_student(result_path)
    return result


def debug_target():
    from experiments.true_target.verify import verify_data, verify_native
    verify_data()
    parity = verify_native(device="cuda:0")
    result = train_model("target", debug=True)
    from experiments.true_target.native import load_decoder
    from experiments.true_target.sample import decode_batch
    model = load_decoder(result["model_path"])
    generator = torch.Generator(device="cuda").manual_seed(1776)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        rows = decode_batch(model, 128, generator)
        full, _ = model(rows)
        past, parts = None, []
        for pos in range(CONTEXT):
            logits, past = model(rows[:, pos:pos + 1], past=past)
            parts.append(logits)
        cached = torch.cat(parts, 1)
    p = torch.log_softmax(cached.float(), -1)
    q = torch.log_softmax(full.float(), -1)
    kl = (p.exp() * (p - q)).sum(-1).mean().item()
    assert kl < 1e-4, f"Excessive cached/full BF16 divergence: {kl}"
    assert rows.shape == (128, CONTEXT) and torch.all(rows[:, 0] == BOS)
    write_json(RESULTS / "verification.json", dict(native_fp32=parity, bf16_cached_full_kl=kl,
                                                  device=torch.cuda.get_device_name(), packing_passed=True))
    print(f"GPU_SMOKE_PASS=1 cached_full_kl={kl}", flush=True)
    return result
