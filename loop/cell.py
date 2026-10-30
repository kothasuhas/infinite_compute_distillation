"""Run one loop cell on one GPU: train recipe.py at one compute budget and learning
rate, evaluate the student, and record the result in W&B and in result.json.

Usage: python -m loop.cell <spec.json>

The spec names the cell, its candidate and commit, the budget index, learning rate,
seed, W&B destination and the output directory. Everything this file computes
(compute check, evaluation, the result record) is protected harness code; recipe.py
is the experiment and may change freely within the rules below.

recipe.train_cell(budget_flops=, lr=, seed=, budget_index=, params=, output=) trains
the student and returns:
  model_path            directory with config.json + model.safetensors (teacher architecture)
  student_train_tokens  tokens through student forward+backward passes (6 x params each)
  forward_tokens        tokens through forward-only passes of the teacher or the
                        student, e.g. teacher labels or sampling (2 x params each)
  extra_flops           any other training computation, in FLOPs (optional)
  divergent             true if training stopped on a non-finite loss (optional)
It must log its training curve to the W&B run named by WANDB_RUN_ID.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Paths under the experiment checkout that the cells tool and this record protect.
PROTECTED = (
    "loop",
    "accelerator.py",
    "settings.py",
    "pyproject.toml",
    "uv.lock",
    "assets",
    "experiments/true_target/native.py",
    "experiments/true_target/data.py",
    "experiments/true_target/spec.py",
    "scripts/fetch_teacher.py",
    "scripts/fetch_data.py",
    "scripts/fetch_models.py",
    "scripts/artifact_utils.py",
)
# The original baseline's updates of 4096 rows at the five budgets.
UPDATES = (1024, 2048, 4096, 8192, 16384)
ROWS, POSITIONS = 4096, 15
TRAIN_FLOPS, FORWARD_FLOPS = 6, 2
TOLERANCE = 1.01


def protected_digest(root=ROOT):
    """sha256 over (path, content sha256) of every protected file, in path order."""
    files = []
    for name in PROTECTED:
        path = Path(root) / name
        candidates = sorted(path.rglob("*")) if path.is_dir() else [path]
        for item in candidates:
            if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc":
                files.append(item)
    digest = hashlib.sha256()
    for item in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        digest.update(item.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(item.read_bytes()).hexdigest().encode() + b"\n")
    return digest.hexdigest()


def budget_flops(index, params):
    return UPDATES[index] * ROWS * POSITIONS * (TRAIN_FLOPS + FORWARD_FLOPS) * params


def _wandb_key():
    """Iris delivers secrets as files; a local run inherits the environment."""
    if os.environ.get("WANDB_API_KEY"):
        return
    path = Path(os.environ.get("RIGGING_SECRETS_DIR", "/run/rigging/secrets")) / "WANDB_API_KEY"
    if path.is_file():
        os.environ["WANDB_API_KEY"] = path.read_text().strip()
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("WANDB_API_KEY is not available; cells require online W&B")


# The campaign's only training inputs: "dclm" (the DCLM training rows) or "samples" (the
# stored teacher samples, independent of the tune and test samples).
TRAINING_INPUTS = "samples"
TRAIN_SPLIT = {"dclm": "dclm_train", "samples": "samples_train"}[TRAINING_INPUTS]
# What a cell can read: the teacher, the training inputs and the independent
# teacher-sample tune and test splits.
INSTALLED = (
    "ckpts/tpu_teacher_ctx16_v1",
    f"data/true_target/{TRAIN_SPLIT}",
    "data/true_target/samples_tune",
    "data/true_target/samples_test",
)
FETCH = {
    "dclm": (["--dataset", "dclm", "--splits", "train"], ["--splits", "tune", "test"]),
    "samples": (["--splits", "train", "tune", "test"],),
}[TRAINING_INPUTS]


def _install(work):
    """Share an installed teacher and data when given them; verify either way."""
    shared = os.environ.get("ICD_SHARED_WORKDIR")
    if shared:
        for relative in INSTALLED:
            link = work / relative
            if not link.exists():
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(Path(shared) / relative, target_is_directory=True)
    python = sys.executable
    for command in (["scripts.fetch_teacher"], *(["scripts.fetch_data", *a] for a in FETCH)):
        subprocess.run([python, "-m", *command], cwd=ROOT, check=True)


def _params():
    from safetensors import safe_open

    from experiments.true_target.spec import FROZEN

    with safe_open(str(FROZEN / "model.safetensors"), "pt") as weights:
        return sum(_numel(weights.get_slice(name).get_shape()) for name in weights.keys())


def _numel(shape):
    count = 1
    for size in shape:
        count *= size
    return count


def _publish(spec, record, breakdown, output):
    """Append the evaluation to the recipe's W&B run; it must already exist."""
    import wandb

    wandb_spec = spec["wandb"]
    path = f"{wandb_spec['entity']}/{wandb_spec['project']}/{record['run_id']}"
    try:
        wandb.Api().run(path)
    except Exception as error:
        if record["status"] in {"completed", "divergent"}:
            record.update(
                status="failed",
                error=f"the recipe did not log to W&B run WANDB_RUN_ID ({type(error).__name__})",
            )
    run = wandb.init(
        entity=wandb_spec["entity"],
        project=wandb_spec["project"],
        id=record["run_id"],
        resume="allow",
        group=spec["candidate"],
        job_type="cell",
    )
    run.config.update(
        {f"loop_{key}": spec[key] for key in ("campaign", "cell", "candidate", "commit")}
        | {"loop_budget": spec["budget"], "loop_lr": spec["lr"], "loop_seed": spec["seed"]},
        allow_val_change=True,
    )
    run.summary.update(
        {f"cell/{key}": value for key, value in record.items() if not isinstance(value, dict)}
    )
    artifact = wandb.Artifact(f"cell-{record['run_id']}", type="cell-result")
    artifact.add_file(str(output / "result.json"))
    if breakdown is not None:
        artifact.add_file(str(output / "breakdown.json"))
    run.log_artifact(artifact)
    record["wandb_url"] = run.url
    run.finish()


def run(spec):
    output = Path(spec["output"])
    work = output / "work"
    work.mkdir(parents=True, exist_ok=True)
    os.environ["ICD_WORKDIR"] = str(work)
    os.environ["ICD_WANDB"] = "1"
    os.environ["WANDB_ENTITY"] = spec["wandb"]["entity"]
    os.environ["WANDB_PROJECT"] = spec["wandb"]["project"]
    # A fresh process is a fresh W&B run; the cell id groups its attempts.
    run_id = f"{spec['cell']}-{uuid.uuid4().hex[:6]}"
    os.environ["WANDB_RUN_ID"] = run_id
    os.environ["WANDB_RUN_GROUP"] = spec["candidate"]
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    record = {
        "cell": spec["cell"],
        "run_id": run_id,
        "candidate": spec["candidate"],
        "commit": spec["commit"],
        "budget": spec["budget"],
        "lr": spec["lr"],
        "seed": spec["seed"],
        "protected_sha256": protected_digest(),
        "status": "failed",
        "started_at": time.time(),
    }
    breakdown = None
    try:
        _wandb_key()
        _install(work)
        import torch

        import accelerator

        record["gpu"] = accelerator.device_name()
        params = _params()
        budget = budget_flops(spec["budget"], params)
        record.update(params=params, budget_flops=budget)
        import recipe

        start = time.time()
        outcome = recipe.train_cell(
            budget_flops=budget,
            lr=spec["lr"],
            seed=spec["seed"],
            budget_index=spec["budget"],
            params=params,
            output=work / "student",
        )
        record["train_seconds"] = time.time() - start
        flops = (
            TRAIN_FLOPS * params * int(outcome["student_train_tokens"])
            + FORWARD_FLOPS * params * int(outcome.get("forward_tokens", 0))
            + float(outcome.get("extra_flops", 0))
        )
        record.update(
            flops=flops,
            compute_ratio=flops / budget,
            student_train_tokens=int(outcome["student_train_tokens"]),
            forward_tokens=int(outcome.get("forward_tokens", 0)),
        )
        if outcome.get("divergent"):
            record["status"] = "divergent"
        elif flops > TOLERANCE * budget:
            record.update(status="over_budget", error="compute exceeds 1.01 x the budget")
        else:
            from loop.evaluate import evaluate

            start = time.time()
            metrics, breakdown = evaluate(outcome["model_path"])
            record.update(metrics, eval_seconds=time.time() - start, status="completed")
        if spec.get("keep_model") and outcome.get("model_path"):
            shutil.copytree(outcome["model_path"], output / "model", dirs_exist_ok=True)
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"[:4000]
        record["traceback"] = traceback.format_exc()[-8000:]
    finally:
        record["finished_at"] = time.time()
        if breakdown is not None:
            (output / "breakdown.json").write_text(json.dumps(breakdown, indent=1) + "\n")
        (output / "result.json").write_text(json.dumps(record, indent=1) + "\n")
        try:
            _publish(spec, record, breakdown, output)
        except Exception as error:
            record.update(status="failed", error=f"W&B publication failed: {error}"[:4000])
        (output / "result.json").write_text(json.dumps(record, indent=1) + "\n")
        # Trained weights and checkpoints are not kept unless asked for.
        shutil.rmtree(work, ignore_errors=True)
    printable = {k: v for k, v in record.items() if k != "traceback"}
    print("ICD_CELL_RESULT=" + json.dumps(printable), flush=True)
    return record


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    record = run(spec)
    sys.exit(0 if record["status"] in {"completed", "divergent", "over_budget"} else 1)


if __name__ == "__main__":
    main()
