import signal
import warnings
from contextlib import nullcontext
from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile

from settings import RUNTIME_DIR as _RUNTIME_ROOT
_RUNTIME_PATHS = {
    "TMPDIR": _RUNTIME_ROOT / "tmp",
    "TEMP": _RUNTIME_ROOT / "tmp",
    "TMP": _RUNTIME_ROOT / "tmp",
    "TORCHINDUCTOR_CACHE_DIR": _RUNTIME_ROOT / "torchinductor",
    "TRITON_CACHE_DIR": _RUNTIME_ROOT / "triton",
}
for _env_name, _path in _RUNTIME_PATHS.items():
    if not os.environ.get(_env_name) or os.environ[_env_name].startswith("/tmp"):
        _path.mkdir(parents=True, exist_ok=True)
        os.environ[_env_name] = str(_path)
tempfile.tempdir = os.environ["TMPDIR"]

os.environ.setdefault("WANDB__SERVICE_WAIT", str(300.0))
os.environ.setdefault("WANDB_SERVICE_WAIT", str(300.0))

import torch
import wandb

import accelerator
import xla_ops  # noqa: F401  (registers XLA lowerings for host-fallback ops)
from torch.nn import DataParallel
from tqdm import tqdm

from checkpointing import (
    CHECKPOINT_VERSION,
    AsyncCheckpointManager,
    capture_rng_state,
    restore_rng_state,
)
from distribution import DEFAULT_QK_NORM_EPS, validate_init_style
from lr_schedules import build_scheduler, set_scheduler_to_completed_steps
from loss_utils import (
    evaluate_sequence_log_prob_fn,
    next_token_loss_from_sequence_log_probs,
)
from optimizers import build_optimizer
from utils import (
    MODEL_DIR,
    WANDB_ENTITY,
    WANDB_PROJECT,
    create_batches,
    format_token_count,
    parameter_count,
)


DEFAULT_OPTIMIZER_NAME = "adamw"
DEFAULT_BETA1 = 0.9
DEFAULT_BETA2 = 0.95
DEFAULT_LR_SCHEDULE = "cos"
DEFAULT_PRECISION = "mp"
DEFAULT_INIT_STYLE = "std"
DEFAULT_MASKED_WEIGHT_DECAY = True
DEFAULT_QK_NORM = True
DEFAULT_WANDB_SERVICE_WAIT = 300.0
TORCH_COMPILE_MODE = "reduce-overhead"
VALID_PRECISIONS = {"fp32", "bf16", "mp"}


def validate_precision(precision):
    if precision not in VALID_PRECISIONS:
        raise ValueError(
            f"Invalid precision={precision!r}. Expected one of {sorted(VALID_PRECISIONS)}."
        )


def autocast_context(precision):
    if precision == "mp":
        return accelerator.autocast_bf16()
    return nullcontext()


def precision_config(precision):
    validate_precision(precision)
    if precision == "mp":
        return {
            "precision": precision,
            "param_precision": "fp32",
            "compute_precision": "bf16",
            "loss_precision": "fp32",
            "optimizer_state_precision": "fp32",
            "uses_autocast": True,
        }
    if precision == "bf16":
        return {
            "precision": precision,
            "param_precision": "bf16",
            "compute_precision": "bf16",
            "loss_precision": "fp32",
            "optimizer_state_precision": "optimizer_default",
            "uses_autocast": False,
        }
    return {
        "precision": precision,
        "param_precision": "fp32",
        "compute_precision": "fp32",
        "loss_precision": "fp32",
        "optimizer_state_precision": "fp32",
        "uses_autocast": False,
    }


def training_run_name(
    distribution_name,
    learning_rate,
    batch_size,
    num_epochs,
    weight_decay=0.0,
    grad_norm=None,
    beta1=DEFAULT_BETA1,
    beta2=DEFAULT_BETA2,
    dataset_name=None,
    optimizer_name=DEFAULT_OPTIMIZER_NAME,
    lr_schedule=DEFAULT_LR_SCHEDULE,
    precision=DEFAULT_PRECISION,
    init_style=DEFAULT_INIT_STYLE,
    masked_weight_decay=DEFAULT_MASKED_WEIGHT_DECAY,
    train_tokens=None,
    qk_norm=False,
):
    validate_precision(precision)
    validate_init_style(init_style)
    num_epochs = float(num_epochs)
    run_name = f"dist-{distribution_name}-lr{learning_rate}-bs{batch_size}-epochs{num_epochs}"
    if train_tokens is not None:
        run_name += f"-tok{format_token_count(train_tokens)}"
    if weight_decay > 0.0:
        run_name += f"-wd{weight_decay}"
    if masked_weight_decay != DEFAULT_MASKED_WEIGHT_DECAY:
        run_name += "-allwd"
    if grad_norm is not None:
        run_name += f"-gn{grad_norm}"
    if beta1 != DEFAULT_BETA1:
        run_name += f"-b1{beta1}"
    if beta2 != DEFAULT_BETA2:
        run_name += f"-b{beta2}"
    if dataset_name is not None:
        run_name += f"-{dataset_name}"
    if optimizer_name != DEFAULT_OPTIMIZER_NAME:
        run_name += f"-{optimizer_name}"
    if lr_schedule != DEFAULT_LR_SCHEDULE:
        run_name += f"-{lr_schedule}"
    if precision != DEFAULT_PRECISION:
        run_name += f"-{precision}"
    if init_style != DEFAULT_INIT_STYLE:
        run_name += f"-init{init_style}"
    if qk_norm:
        run_name += "-qknorm"
    return run_name


def evaluate(distribution, val_batches, precision=DEFAULT_PRECISION):
    distribution.module.eval()
    with autocast_context(precision):
        val_loss = evaluate_sequence_log_prob_fn(
            distribution, val_batches, device=accelerator.device()
        )
    distribution.module.train()
    return torch.tensor(val_loss)


def torch_compile_config(num_devices, num_micro_batches=1, torch_compile=True):
    if not torch_compile:
        return False, None
    if num_devices == 1 and num_micro_batches == 1:
        return True, TORCH_COMPILE_MODE
    return False, None


def training_forward(distribution, num_devices, num_micro_batches=1, torch_compile=True):
    torch_compile_enabled, torch_compile_mode = torch_compile_config(
        num_devices,
        num_micro_batches=num_micro_batches,
        torch_compile=torch_compile,
    )
    if torch_compile_enabled:
        print(f"Compiling single-GPU training forward with torch.compile(mode={torch_compile_mode!r})")
        return torch.compile(distribution.module, mode=torch_compile_mode)
    if num_devices == 1 and num_micro_batches > 1:
        warnings.warn(
            "torch.compile is disabled for gradient-accumulation runs because "
            "the reduce-overhead CUDA graph path can overwrite compiled forward "
            "outputs before backward.",
            RuntimeWarning,
            stacklevel=2,
        )
    if num_devices > 1:
        warnings.warn(
            "torch.compile is enabled automatically only for single-GPU training. "
            "This run is using torch.nn.DataParallel, so training will continue "
            "without torch.compile. To use torch.compile with multi-GPU training, "
            "switch the training backend to torch.nn.parallel.DistributedDataParallel.",
            RuntimeWarning,
            stacklevel=2,
        )
    return distribution


def resolve_qk_norm(distribution, qk_norm, qk_norm_eps):
    if qk_norm is not None:
        return bool(qk_norm), qk_norm_eps
    if bool(getattr(distribution, "qk_norm", False)):
        return True, getattr(distribution, "qk_norm_eps", qk_norm_eps)

    model_path = getattr(distribution, "path", None)
    if model_path is not None:
        return qk_norm_config_values(model_path, fallback=False, fallback_eps=qk_norm_eps)

    model_name = getattr(distribution, "model_name", None)
    if model_name in all_configs:
        return DEFAULT_QK_NORM, qk_norm_eps
    if model_name is not None:
        return qk_norm_config_values(model_name, fallback=False, fallback_eps=qk_norm_eps)
    return DEFAULT_QK_NORM, qk_norm_eps


def restore_training_checkpoint(distribution, optimizer, scheduler, checkpoint):
    version = checkpoint.get("version")
    if version != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported checkpoint version: {version}")
    distribution.module.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    completed_steps = int(checkpoint["completed_steps"])
    set_scheduler_to_completed_steps(scheduler, completed_steps)
    restore_rng_state(checkpoint.get("rng_state"))
    return completed_steps


def normalize_optimizer_betas(optimizer_betas, beta1, beta2):
    if optimizer_betas is None:
        return (beta1, beta2)
    if len(optimizer_betas) != 2:
        raise ValueError(
            f"optimizer_betas must contain beta1 and beta2, got {optimizer_betas!r}"
        )
    beta1, beta2_override = (float(optimizer_betas[0]), float(optimizer_betas[1]))
    for beta_name, beta_value in [("beta1", beta1), ("beta2", beta2_override)]:
        if beta_value < 0.0 or beta_value >= 1.0:
            raise ValueError(f"{beta_name} must be in [0, 1), got {beta_value}.")
    return (beta1, beta2_override)


def set_optimizer_betas(optimizer, optimizer_betas):
    updated = False
    for group in optimizer.param_groups:
        if "betas" in group:
            group["betas"] = optimizer_betas
            updated = True
        elif "momentum" in group:
            group["momentum"] = optimizer_betas[0]
            updated = True
    if not updated:
        raise ValueError(
            "optimizer_betas was provided, but the optimizer has no param groups "
            "with a 'betas' or 'momentum' field."
        )


_SPMD_MESH = None


def _spmd_shard(input_ids):
    """With XLA_USE_SPMD=1 (a cell given a whole TPU host), split the batch across the host's
    chips along its first dimension; XLA then runs data parallel and all-reduces gradients
    itself. Otherwise unchanged (one chip, or CUDA)."""
    global _SPMD_MESH
    if os.environ.get("XLA_USE_SPMD") != "1":
        return input_ids
    import numpy as np
    import torch_xla.distributed.spmd as xs
    import torch_xla.runtime as xr

    if _SPMD_MESH is None:
        count = xr.global_runtime_device_count()
        _SPMD_MESH = xs.Mesh(np.arange(count), (count, 1), ("data", "model"))
        print(f"SPMD: batch split over {count} chips", flush=True)
    xs.mark_sharding(input_ids, _SPMD_MESH, ("data", None))
    return input_ids


def train(
    distribution,
    train_dataset,
    val_dataset,
    learning_rate,
    num_epochs,
    batch_size,
    num_micro_batches=1,
    num_evals=100,
    warmup_percent=0.01,
    weight_decay=0.0,
    grad_norm=None,
    wandb_tags=None,
    wandb_online=True,
    force_run=False,
    data_seed=42,
    model_seed=42,
    dataset_name=None,
    optimizer_name=DEFAULT_OPTIMIZER_NAME,
    beta1=DEFAULT_BETA1,
    beta2=DEFAULT_BETA2,
    optimizer_betas=None,
    optimizer_learning_rate=None,
    save_model=True,
    lr_schedule=DEFAULT_LR_SCHEDULE,
    precision=DEFAULT_PRECISION,
    init_style=DEFAULT_INIT_STYLE,
    masked_weight_decay=DEFAULT_MASKED_WEIGHT_DECAY,
    num_train_sequences=None,
    adamh_adam_lr=None,
    optimizer_epsilon=1e-8,
    resume_from_checkpoint=True,
    async_checkpointing=True,
    checkpoint_interval_steps=1000,
    stop_at_step=None,
    qk_norm=False,
    qk_norm_eps=DEFAULT_QK_NORM_EPS,
    post_optimizer_step_callback=None,
    post_eval_callback=None,
    post_init_callback=None,
    post_backward_callback=None,
    torch_compile=True,
    stop_on_nonfinite_loss=True,
    optimizer_factory=None,
    eval_batch_size=None,
    lr_scheduler_factory=None,
    training_loss_fn=None,
    loss_read_interval=1,
    training_objective="sample_nll",
):
    validate_precision(precision)
    validate_init_style(init_style)
    if wandb_tags is None:
        wandb_tags = []
    num_epochs = float(num_epochs)
    if hasattr(distribution, "qk_norm"):
        qk_norm = bool(qk_norm or distribution.qk_norm)
        qk_norm_eps = getattr(distribution, "qk_norm_eps", qk_norm_eps)
    if hasattr(distribution, "set_qk_norm"):
        distribution.set_qk_norm(qk_norm=qk_norm, qk_norm_eps=qk_norm_eps)
    else:
        assert not qk_norm
    active_optimizer_betas = normalize_optimizer_betas(optimizer_betas, beta1, beta2)
    active_learning_rate = (
        float(learning_rate)
        if optimizer_learning_rate is None
        else float(optimizer_learning_rate)
    )
    if active_learning_rate <= 0.0:
        raise ValueError(
            f"optimizer_learning_rate must be positive, got {active_learning_rate}."
        )

    available_train_sequences = len(train_dataset)
    assert available_train_sequences > 0
    if num_train_sequences is not None:
        num_train_sequences = int(num_train_sequences)
        assert 0 < num_train_sequences <= available_train_sequences
        train_dataset = train_dataset.select(range(num_train_sequences))

    effective_train_sequences = len(train_dataset)
    seq_len = len(train_dataset[0]["input_ids"])
    train_tokens = effective_train_sequences * seq_len

    run_name = training_run_name(
        distribution,
        learning_rate,
        batch_size,
        num_epochs,
        weight_decay=weight_decay,
        grad_norm=grad_norm,
        beta1=active_optimizer_betas[0],
        beta2=beta2,
        dataset_name=dataset_name,
        optimizer_name=optimizer_name,
        lr_schedule=lr_schedule,
        precision=precision,
        init_style=init_style,
        masked_weight_decay=masked_weight_decay,
        train_tokens=train_tokens,
        qk_norm=qk_norm,
    )
    model_save_path = f"{MODEL_DIR}/{run_name}"
    checkpointing_enabled = (
        save_model
        and async_checkpointing
        and checkpoint_interval_steps is not None
        and checkpoint_interval_steps > 0
    )
    checkpoint_manager = AsyncCheckpointManager(
        model_save_path,
        enabled=checkpointing_enabled,
    )
    checkpoint_manager.cleanup_stale_temp_files()

    if not force_run:
        try:
            print(f"Trying to load model from {model_save_path}")
            copy_distribution = deepcopy(distribution)
            copy_distribution.set_path(model_save_path)
            copy_distribution.load(accelerator.device(), precision=precision)
            print(f"Model {distribution} already exists at {model_save_path}; returning checkpoint")
            checkpoint_manager.close()
            return copy_distribution
        except Exception as exc:
            print(f"Exception: {exc}")
            print(f"No model found at {model_save_path}; training from scratch")

    num_devices = accelerator.device_count()
    print(f"Found {num_devices} available devices")
    if training_loss_fn is not None and num_devices != 1:
        raise ValueError("Custom training losses currently require one GPU")
    device_ids = list(range(num_devices))

    distribution.distribution_init(
        device=accelerator.device(),
        seed=model_seed,
        precision=precision,
        init_style=init_style,
    )
    if post_init_callback is not None:
        post_init_callback(distribution)

    distribution.train()
    distribution = DataParallel(distribution, device_ids=device_ids)

    optimizer, optimizer_config = (optimizer_factory or build_optimizer)(
        distribution.module,
        optimizer_name=optimizer_name,
        learning_rate=active_learning_rate,
        weight_decay=weight_decay,
        beta1=active_optimizer_betas[0],
        beta2=active_optimizer_betas[1],
        masked_weight_decay=masked_weight_decay,
        adamh_adam_lr=adamh_adam_lr,
        optimizer_epsilon=optimizer_epsilon,
    )
    set_optimizer_betas(optimizer, active_optimizer_betas)

    if data_seed is not None:
        train_dataset = train_dataset.shuffle(seed=data_seed)

    assert batch_size % num_micro_batches == 0
    micro_batch_size = batch_size // num_micro_batches
    train_batches = create_batches(train_dataset, micro_batch_size)
    torch_compile_enabled, torch_compile_mode = torch_compile_config(
        num_devices,
        num_micro_batches=num_micro_batches,
        torch_compile=torch_compile,
    )

    if not isinstance(val_dataset, dict):
        val_dataset = {"val": val_dataset}
    val_batches = {
        split: create_batches(val_dataset[split], eval_batch_size or micro_batch_size)
        for split in val_dataset.keys()
    }
    steps_per_epoch = len(train_batches) // num_micro_batches
    total_steps = int(num_epochs * steps_per_epoch)
    if stop_at_step is None:
        loop_end_step = total_steps
    else:
        loop_end_step = int(stop_at_step)
        if loop_end_step <= 0 or loop_end_step > total_steps:
            raise ValueError(
                f"stop_at_step={stop_at_step} is outside valid range "
                f"[1, {total_steps}]."
            )
    warmup_steps = int(total_steps * warmup_percent)
    eval_steps = (total_steps // num_evals) + 1

    scheduler = (lr_scheduler_factory or build_scheduler)(
        optimizer,
        lr_schedule=lr_schedule,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
    )

    run_config = {
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "warmup_percent": warmup_percent,
        "optim_lr": learning_rate,
        "active_optim_lr": active_learning_rate,
        "weight_decay": weight_decay,
        **optimizer_config,
        "total_steps": total_steps,
        "num_micro_batches": num_micro_batches,
        "num_train_sequences": effective_train_sequences,
        "train_tokens": train_tokens,
        "parameter_count": parameter_count(distribution.module),
        "grad_norm": grad_norm,
        "data_seed": data_seed,
        "model_seed": model_seed,
        "lr_schedule": lr_schedule,
        "optimizer_name": optimizer_name,
        "optimizer_epsilon": optimizer_epsilon,
        "beta1": beta1,
        "beta2": beta2,
        "active_optimizer_beta1": active_optimizer_betas[0],
        "active_optimizer_beta2": active_optimizer_betas[1],
        "stop_at_step": stop_at_step,
        "dataset_name": dataset_name,
        "run_name": run_name,
        "init_style": init_style,
        "qk_norm": qk_norm,
        "qk_norm_eps": qk_norm_eps,
        "torch_compile": torch_compile_enabled,
        "torch_compile_requested": torch_compile,
        "torch_compile_mode": torch_compile_mode,
        "stop_on_nonfinite_loss": stop_on_nonfinite_loss,
        "training_objective": training_objective,
        **precision_config(precision),
    }

    latest_checkpoint = (
        checkpoint_manager.load_latest()
        if resume_from_checkpoint and checkpointing_enabled
        else None
    )
    start_step = 0
    if latest_checkpoint is not None:
        checkpoint_run_name = latest_checkpoint.get("metadata", {}).get("run_name")
        if checkpoint_run_name is not None and checkpoint_run_name != run_name:
            raise ValueError(
                f"Checkpoint run_name mismatch: {checkpoint_run_name} != {run_name}"
            )
        start_step = restore_training_checkpoint(
            distribution,
            optimizer,
            scheduler,
            latest_checkpoint,
        )
        set_optimizer_betas(optimizer, active_optimizer_betas)
        if start_step > total_steps:
            raise ValueError(
                f"Checkpoint completed_steps={start_step} exceeds submitted "
                f"total_steps={total_steps}"
            )
        print(f"Resuming training from completed step {start_step}/{total_steps}")
        # A loss with an update-indexed schedule counts its own calls (one per update in
        # the distillation recipes); a resumed process must continue that count, or the
        # schedule restarts (an annealed auxiliary term would come back at full weight).
        if training_loss_fn is not None and hasattr(training_loss_fn, "calls"):
            training_loss_fn.calls = start_step
            if hasattr(training_loss_fn, "positions"):
                training_loss_fn.positions = start_step * batch_size * (len(train_dataset[0]["input_ids"]) - 1)
            print(f"loss schedule resumed at update {start_step}")
    if start_step >= loop_end_step and start_step < total_steps:
        print(
            f"Checkpoint already reached requested stop_at_step={loop_end_step}; "
            f"leaving final training target at {total_steps}."
        )

    forward = training_forward(
        distribution,
        num_devices,
        num_micro_batches=num_micro_batches,
        torch_compile=torch_compile,
    )
    progress_bar = tqdm(total=total_steps, initial=start_step, desc="Training")

    run_state = checkpoint_manager.load_run_state() if checkpointing_enabled else {}
    checkpoint_wandb_run_id = None
    if latest_checkpoint is not None:
        checkpoint_wandb_run_id = latest_checkpoint.get("wandb_run_id")
    # A cell names its W&B run (WANDB_RUN_ID); a resumed process logs to its own run.
    wandb_run_id = (
        os.environ.get("WANDB_RUN_ID") or checkpoint_wandb_run_id or run_state.get("wandb_run_id")
    )

    if wandb_online:
        if checkpointing_enabled and wandb_run_id is None:
            wandb_run_id = wandb.util.generate_id()
            checkpoint_manager.write_run_state(
                {
                    "wandb_run_id": wandb_run_id,
                    "run_name": run_name,
                    "wandb_entity": WANDB_ENTITY,
                    "wandb_project": WANDB_PROJECT,
                    "config": run_config,
                }
            )
        wandb_kwargs = {
            "entity": WANDB_ENTITY,
            "project": WANDB_PROJECT,
            "name": run_name,
            "config": {
                **run_config,
                "async_checkpointing": async_checkpointing,
                "checkpoint_interval_steps": checkpoint_interval_steps,
                "resume_from_checkpoint": resume_from_checkpoint,
            },
            "tags": wandb_tags,
        }
        wandb_service_wait = float(
            os.environ.get(
                "WANDB_SERVICE_WAIT",
                os.environ.get("WANDB__SERVICE_WAIT", DEFAULT_WANDB_SERVICE_WAIT),
            )
        )
        if wandb_service_wait > 0.0:
            wandb_kwargs["settings"] = wandb.Settings(_service_wait=wandb_service_wait)
        if wandb_run_id is not None:
            wandb_kwargs["id"] = wandb_run_id
            wandb_kwargs["resume"] = "allow"
        wandb_run = wandb.init(**wandb_kwargs)
        wandb_run_id = wandb_run.id
        if checkpointing_enabled:
            checkpoint_manager.write_run_state(
                {
                    "wandb_run_id": wandb_run_id,
                    "run_name": run_name,
                    "wandb_entity": WANDB_ENTITY,
                    "wandb_project": WANDB_PROJECT,
                    "config": run_config,
                }
            )
        wandb.define_metric("optimizer_step")
        wandb.define_metric("*", step_metric="optimizer_step")
        if getattr(wandb_run, "dir", None):
            Path(wandb_run.dir).mkdir(parents=True, exist_ok=True)
        print(f"WANDB_RUN_URL={wandb_run.url}")

    wandb_logging_failed = False

    def safe_wandb_log(payload):
        nonlocal wandb_logging_failed
        if not wandb_online or wandb_logging_failed:
            return
        try:
            active_run_dir = getattr(wandb.run, "dir", None)
            if active_run_dir:
                Path(active_run_dir).mkdir(parents=True, exist_ok=True)
            wandb.log(payload)
        except Exception as exc:
            wandb_logging_failed = True
            warnings.warn(
                f"Disabling W&B logging after logging failure: {exc!r}",
                RuntimeWarning,
                stacklevel=2,
            )

    def loss_fn(step):
        current_loss = 0.0
        for micro_batch in range(num_micro_batches):
            batch_idx = (step * num_micro_batches + micro_batch) % len(train_batches)
            input_ids = _spmd_shard(train_batches[batch_idx].to(accelerator.device()))
            if torch_compile_enabled and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            with autocast_context(precision):
                if training_loss_fn is None:
                    sequence_log_probs = forward(input_ids)
                    loss = next_token_loss_from_sequence_log_probs(sequence_log_probs, seq_len)
                else:
                    loss = training_loss_fn(distribution.module, input_ids)
            loss = loss / num_micro_batches
            loss.backward()
            current_loss = current_loss + loss.detach()
        if loss_read_interval > 1:
            # The loss stays on the device: forward, backward and the optimizer step then form
            # one graph per update, and the host reads the loss every loss_read_interval updates
            # (on XLA, tracing the next update overlaps executing this one).
            return current_loss
        # Read the loss after backward: on XLA one graph then runs forward and backward
        # together (reading it before backward would trace the forward twice).
        accelerator.sync()
        return float(current_loss)

    def make_checkpoint_payload(completed_steps):
        return {
            "version": CHECKPOINT_VERSION,
            "completed_steps": completed_steps,
            "model_state": distribution.module.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "rng_state": capture_rng_state(),
            "wandb_run_id": wandb_run_id,
            "metadata": run_config,
        }

    stop_requested = False
    received_signal = None

    def request_stop(signum, _frame):
        nonlocal stop_requested, received_signal
        stop_requested = True
        received_signal = signum

    old_signal_handlers = {
        signal.SIGTERM: signal.getsignal(signal.SIGTERM),
        signal.SIGINT: signal.getsignal(signal.SIGINT),
    }
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    last_completed_step = start_step
    completed_training = start_step >= total_steps
    interrupted = False
    stopped_nonfinite = False
    try:
        for step in range(start_step, loop_end_step):
            current_loss = loss_fn(step)
            read_loss = (
                loss_read_interval <= 1
                # The process's first update reads the loss, so the optimizer creates its state
                # in a graph of its own: created in the same graph as the forward, backward and
                # parameter updates, PyTorch/XLA 2.6 gave the Adam groups' moments the values of
                # parameters (m of the norm weights read 512 = |ones(512)|^2) and training
                # diverged for some seeds.
                or step == start_step
                or (step + 1) % loss_read_interval == 0
                or (step + 1) % eval_steps == 0
                or step + 1 >= loop_end_step
            )
            if not read_loss:
                # Device-only update: no host read, logging or non-finite check this step.
                if post_backward_callback is not None:
                    post_backward_callback(distribution.module, step + 1, current_loss)
                if grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(distribution.module.parameters(), max_norm=grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accelerator.sync()
                completed_steps = step + 1
                if post_optimizer_step_callback is not None:
                    post_optimizer_step_callback(distribution.module, completed_steps)
                last_completed_step = completed_steps
                completed_training = completed_steps >= total_steps
                progress_bar.update(1)
                should_checkpoint = checkpointing_enabled and (
                    completed_steps % checkpoint_interval_steps == 0 or stop_requested
                )
                if should_checkpoint:
                    checkpoint_manager.save_latest_async(
                        make_checkpoint_payload(completed_steps), force=stop_requested
                    )
                if stop_requested:
                    interrupted = True
                    print(f"Stopping at step {completed_steps}/{total_steps} (signal {received_signal}).")
                    break
                continue
            current_loss = float(current_loss)
            if bool(stop_on_nonfinite_loss) and not math.isfinite(float(current_loss)):
                stopped_nonfinite = True
                optimizer.zero_grad()
                print(
                    f"Stopping early at step {step + 1}/{total_steps} because "
                    f"train loss is non-finite: {current_loss}."
                )
                safe_wandb_log(
                    {
                        "optimizer_step": step,
                        "train_loss": current_loss,
                        "learning_rate": scheduler.get_last_lr()[0],
                        "step": step,
                        "progress": step / total_steps,
                        "nonfinite_loss": 1.0,
                    }
                )
                break
            extra_train_stats = {}
            if post_backward_callback is not None:
                callback_stats = post_backward_callback(
                    distribution.module,
                    step + 1,
                    current_loss,
                )
                if callback_stats is not None:
                    extra_train_stats.update(callback_stats)
            if grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(distribution.module.parameters(), max_norm=grad_norm)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            accelerator.sync()

            completed_steps = step + 1
            if post_optimizer_step_callback is not None:
                post_optimizer_step_callback(distribution.module, completed_steps)
            last_completed_step = completed_steps
            completed_training = completed_steps >= total_steps
            phase_boundary_reached = completed_steps >= loop_end_step

            progress_bar.update(1)
            progress_bar.set_postfix({"loss": f"{current_loss:.6f}"})

            safe_wandb_log(
                {
                    "optimizer_step": step,
                    "train_loss": current_loss,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "step": step,
                    "progress": completed_steps / total_steps,
                    **extra_train_stats,
                }
            )

            if (
                (step + 1) % eval_steps == 0
                or step == total_steps - 1
                or phase_boundary_reached
            ):
                stats = {}
                print_str = (
                    f"Step {step + 1}/{total_steps}, "
                    f"Progress: {(step + 1) / total_steps:.2%}, "
                    f"Loss: {current_loss:.6f}"
                )
                for split in val_dataset.keys():
                    val_loss = evaluate(distribution, val_batches[split], precision=precision)
                    stats[f"{split}_loss"] = val_loss.item()
                    print_str += f", {split} Loss: {val_loss.item():.6f}"
                print(print_str)
                if post_eval_callback is not None:
                    post_eval_callback(distribution.module, completed_steps, stats)
                safe_wandb_log({"optimizer_step": step, **stats})

            should_checkpoint = (
                checkpointing_enabled
                and (
                    completed_steps % checkpoint_interval_steps == 0
                    or completed_training
                    or phase_boundary_reached
                    or stop_requested
                )
            )
            if should_checkpoint:
                checkpoint_manager.save_latest_async(
                    make_checkpoint_payload(completed_steps),
                    force=completed_training or phase_boundary_reached or stop_requested,
                )

            if stop_requested:
                interrupted = True
                print(
                    f"Received signal {received_signal}; saved checkpoint at "
                    f"completed step {completed_steps}/{total_steps} and stopping."
                )
                break
    finally:
        progress_bar.close()
        for sig, handler in old_signal_handlers.items():
            signal.signal(sig, handler)
        checkpoint_manager.close()

    if save_model and completed_training:
        print(f"Saving model to {model_save_path}")
        if accelerator.XLA:
            distribution.module.to("cpu")
        distribution.module.save(model_save_path)
    elif save_model:
        print(
            f"Not saving final model because training stopped at step "
            f"{last_completed_step}/{total_steps}; latest training checkpoint "
            f"is saved at {checkpoint_manager.latest_path}"
        )
    else:
        print("Not saving model since save_model is False")

    if wandb_online:
        try:
            wandb.finish(exit_code=255 if interrupted else 0)
        except Exception as exc:
            warnings.warn(
                f"W&B finish failed after training completion: {exc!r}",
                RuntimeWarning,
                stacklevel=2,
            )

    distribution.module.training_outcome = {
        "completed_steps": last_completed_step,
        "total_steps": total_steps,
        "interrupted": interrupted,
        "nonfinite": stopped_nonfinite,
    }
    return distribution.module
