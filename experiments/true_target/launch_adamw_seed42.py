"""Repeat the original AdamW sweep from the teacher's seed-42 initialization."""
import argparse
import json
import math
import shutil
import subprocess
import time

from experiments.true_target.launch import GPUS, CPUS, MEM, MAX_CONCURRENT, ENV
from experiments.true_target.queue_policy import QUEUE, GPU_LAUNCH_OPTIONS
from experiments.true_target.spec import *
from slurm_launch import launch_job, launch_job_array

BATCH_SIZE = BATCH
SEED = TARGET_SEED


def variant_output(objective, initialization="random"):
    variant = experiment_variant("adamw", BATCH_SIZE, SEED, objective, initialization)
    return variant, RESULTS / variant


def train_student(tokens, lr, objective="sample_nll", initialization="random"):
    from experiments.true_target.train import train_model
    return train_model(kind="student", tokens=tokens, lr=lr, optimizer_name="adamw",
                       batch_size=BATCH_SIZE, student_seed=SEED, objective=objective, initialization=initialization)


def debug_initialization(objective="sample_nll", initialization="random"):
    from experiments.true_target.initialization import validate_initialization_record
    from experiments.true_target.train import train_model
    start = time.time()
    _, output = variant_output(objective, initialization)
    if initialization == "teacher_checkpoint":
        from experiments.true_target.teacher_start import ensure_baseline
        baseline = ensure_baseline(output)
        assert abs(baseline["test"]["conditional_kl"]["mean"]) < 1e-7
    result = train_model("student", tokens=HORIZONS[0], lr=.001, debug=True,
                         batch_size=BATCH_SIZE, student_seed=SEED, objective=objective, initialization=initialization)
    assert result["outcome"]["completed_steps"] == result["outcome"]["total_steps"] == 8
    assert result["model_seed"] == SEED
    if initialization == "teacher_checkpoint":
        from experiments.true_target.teacher_start import validate_teacher_start
        validate_teacher_start(result["initialization"])
        assert result["history"][0]["step"] == 0
    else:
        assert result["initialization"]["teacher_initialization_matches"]
        validate_initialization_record(result["initialization"])
    assert result["batch_size"] == BATCH_SIZE and result["num_micro_batches"] == 4
    assert result["predicted_tokens"] == 8 * BATCH_SIZE * PAYLOAD
    assert result["input_tokens"] == 8 * BATCH_SIZE * CONTEXT
    assert result["optimizer"]["name"] == "adamw" and result["optimizer"]["weight_decay"] == .1
    assert math.isfinite(result["final_validation_nll"])
    assert result["training_objective"] == objective
    assert result["student_initialization"] == initialization
    if objective == "teacher_cross_entropy":
        diagnostics = result["distillation_training"]
        assert diagnostics["teacher_frozen"]
        assert diagnostics["teacher_forward_calls"] == 8 * 4
        assert diagnostics["supervised_positions"] == 8 * BATCH_SIZE * PAYLOAD
    for row in result["history"]:
        assert row["input_tokens"] == row["step"] * BATCH_SIZE * CONTEXT
        assert row["predicted_tokens"] == row["step"] * BATCH_SIZE * PAYLOAD
    verification = dict(passed=True, student_seed=SEED, batch_size=BATCH_SIZE, num_micro_batches=4,
                        training_objective=objective, distillation_training=result.get("distillation_training"),
                        student_initialization=initialization,
                        initialization=result["initialization"],
                        input_tokens_per_update=BATCH_SIZE * CONTEXT,
                        predicted_tokens_per_update=BATCH_SIZE * PAYLOAD,
                        final_target_sample_validation_nll=result["final_validation_nll"],
                        target_sha256=result["target_sha256"], elapsed_seconds=time.time() - start)
    write_json(output / "verification.json", verification)
    print(f"SEED42_DEBUG_PASS={json.dumps(verification)}", flush=True)
    return verification


def calls_for(cells, objective="sample_nll", initialization="random"):
    return [f"train_student(tokens={tokens}, lr={lr!r}, objective={objective!r}, initialization={initialization!r})"
            for tokens, lr in sorted(cells, reverse=True)]


def submit_cells(cells, dependency=None, objective="sample_nll", initialization="random"):
    calls = calls_for(cells, objective, initialization)
    print(f"AdamW {objective}, seed {SEED}, batch {BATCH_SIZE}: {len(calls)} cells, {QUEUE}, concurrency={MAX_CONCURRENT}")
    for call in calls:
        print(call)
    return launch_job_array(calls, QUEUE, GPUS, cpus=CPUS, mem=MEM, max_concurrent=MAX_CONCURRENT,
                            dependency=dependency, extra_env=ENV, **GPU_LAUNCH_OPTIONS, time_limit="12:00:00")


def submit_finalizer(job, round_number=0, retry_round=0, objective="sample_nll", initialization="random"):
    return launch_job(f"finalize(round_number={round_number}, retry_round={retry_round}, objective={objective!r}, initialization={initialization!r})", "john", 0,
                      cpus=4, mem=64, dependency=f"afterany:{job}", extra_env=ENV, time_limit="01:00:00")


def submit_debug_watch(debug, objective, initialization="random"):
    return launch_job(f"watch_debug(debug={debug!r}, objective={objective!r}, initialization={initialization!r})", "john", 0,
                      cpus=2, mem=8, dependency=f"afterany:{debug}", extra_env=ENV, time_limit="00:10:00")


def watch_debug(debug, objective="sample_nll", initialization="random"):
    """Do not leave the sweep silently stranded behind a failed debug job."""
    _, output = variant_output(objective, initialization)
    pipeline_record = json.loads((output / "pipeline.json").read_text())
    if str(pipeline_record["debug"]) != str(debug):
        return  # A newer repair already owns the gate.
    verification_path = output / "verification.json"
    verification = json.loads(verification_path.read_text()) if verification_path.exists() else {}
    if (verification.get("passed") and verification.get("training_objective") == objective
            and verification.get("student_initialization", "random") == initialization):
        return
    if pipeline_record.get("debug_attempt", 0) >= 3:
        write_json(output / "attention_required.json", dict(stage="debug", job=debug,
                   reason="GPU check failed after three repairs; inspect Slurm logs"))
        raise RuntimeError("Repeated GPU debug failure")
    return recover_debug(submit=True, objective=objective, initialization=initialization)


def recover_debug(submit=False, objective="sample_nll", initialization="random"):
    """Replace a failed GPU gate while preserving its queued array and finalizer."""
    _, output = variant_output(objective, initialization)
    path = output / "pipeline.json"
    record = json.loads(path.read_text())
    debug = str(record["debug"])
    accounting = subprocess.run(["sacct", "-X", "-n", "-P", "-j", debug, "--format=JobID,State"],
                                capture_output=True, text=True, check=True)
    state = next(line.split("|")[1].split()[0] for line in accounting.stdout.splitlines()
                 if line.split("|")[0] == debug)
    if state not in {"FAILED", "NODE_FAIL", "BOOT_FAIL", "OUT_OF_MEMORY", "TIMEOUT", "CANCELLED", "COMPLETED"}:
        raise RuntimeError(f"GPU gate {debug} is {state}; no duplicate check submitted")
    queued = subprocess.run(["squeue", "-r", "-h", "-j", str(record["sweep"]), "-o", "%T"],
                            capture_output=True, text=True, check=True).stdout.splitlines()
    if not queued or any(row.strip() != "PENDING" for row in queued):
        raise RuntimeError("Recovery requires the production array to remain entirely pending")
    print(json.dumps(dict(objective=objective, previous_debug=debug, state=state,
                          sweep=record["sweep"], submit=submit)), flush=True)
    if not submit:
        return
    from experiments.true_target.initialization import audit_initialization
    if initialization == "random":
        audit_initialization()
    replacement = launch_job(f"debug_initialization(objective={objective!r}, initialization={initialization!r})", QUEUE, GPUS,
                             cpus=CPUS, mem=MEM, extra_env=ENV, **GPU_LAUNCH_OPTIONS, time_limit="00:10:00")
    subprocess.run(["scontrol", "update", f"JobId={record['sweep']}",
                    f"Dependency=afterok:{replacement}"], check=True)
    watcher = submit_debug_watch(replacement, objective, initialization)
    attempt = record.get("debug_attempt", 0) + 1
    record.update(debug=replacement, debug_watch=watcher, debug_attempt=attempt)
    write_json(output / f"retry_debug_{attempt}.json", dict(previous_debug=debug, debug=replacement,
               debug_watch=watcher, sweep=record["sweep"], objective=objective, attempt=attempt))
    write_json(path, record)
    return record


def finalize(round_number=0, retry_round=0, objective="sample_nll", initialization="random"):
    variant, output = variant_output(objective, initialization)
    required = json.loads((output / "required.json").read_text())
    missing = []
    for tokens, lr in required:
        path = output / f"{student_id(tokens, lr, SEED)}.json"
        row = json.loads(path.read_text()) if path.exists() else {}
        if not (row.get("complete") and ("test" in row or row.get("divergent"))):
            missing.append((tokens, lr))
    if missing:
        if retry_round >= 2:
            write_json(output / "attention_required.json", dict(stage="students", missing=missing))
            raise RuntimeError(f"Seed-42 AdamW cells repeatedly incomplete: {missing}")
        job = submit_cells(missing, objective=objective, initialization=initialization)
        next_job = submit_finalizer(job, round_number, retry_round + 1, objective, initialization)
        write_json(output / f"retry_{round_number}_{retry_round}.json",
                   dict(job=job, finalize=next_job, cells=missing))
        return
    from experiments.true_target.analyze import analyze
    result = analyze(optimizer_name="adamw", batch_size=BATCH_SIZE, student_seed=SEED, objective=objective,
                     initialization=initialization)
    extra = []
    if result["boundaries"] and round_number < 2:
        for best in result["best"]:
            tokens = best["predicted_tokens"]
            if tokens not in result["boundaries"]:
                continue
            tried = [lr for horizon, lr in required if horizon == tokens]
            lr = best["lr"] / 3 if best["lr"] == min(tried) else best["lr"] * 1.5
            extra.append((tokens, lr))
    if extra:
        write_json(output / "required.json", required + extra)
        job = submit_cells(extra, objective=objective, initialization=initialization)
        next_job = submit_finalizer(job, round_number + 1, objective=objective, initialization=initialization)
        write_json(output / f"lr_expansion_{round_number}.json", dict(job=job, finalize=next_job, cells=extra))
        return
    write_json(output / "finalized.json", dict(complete=initialization == "teacher_checkpoint" or not result["boundaries"],
               student_initialization=initialization, lr_coverage_complete=not result["boundaries"],
               student_seed=SEED, training_objective=objective, boundary_optima=result["boundaries"], fits=result["fits"],
               figure=str(PLOTS / variant / "scaling.png")))
    if result["boundaries"] and initialization != "teacher_checkpoint":
        write_json(output / "attention_required.json", dict(stage="lr_coverage", horizons=result["boundaries"]))
        raise RuntimeError("Seed-42 AdamW optimum remains on an LR boundary after two expansions")


def pipeline(submit=False, objective="sample_nll", initialization="random"):
    _, output = variant_output(objective, initialization)
    required = [(tokens, lr) for tokens in HORIZONS for lr in LEARNING_RATES]
    print(f"AdamW {objective}, seed {SEED}, batch {BATCH_SIZE}: {len(HORIZONS)} horizons x {len(LEARNING_RATES)} LRs = {len(required)} runs")
    print(f"Initialization: {initialization}; GPU queue: {QUEUE}; input tokens/update: {BATCH_SIZE * CONTEXT}; LRs: {LEARNING_RATES}")
    for call in calls_for(required, objective, initialization):
        print(call)
    if not submit:
        return
    output.mkdir(parents=True, exist_ok=True)
    if (output / "pipeline.json").exists():
        print("Seed-42 AdamW pipeline already submitted", flush=True)
        return json.loads((output / "pipeline.json").read_text())
    if shutil.disk_usage(SCRATCH).free < 5 * 1024 ** 3:
        raise RuntimeError("Seed-42 sweep needs at least 5 GiB free for final model exports")
    manifest = frozen_manifest()
    for split in ("train", "tune", "test"):
        metadata = json.loads((DATA / f"samples_{split}" / "metadata.json").read_text())
        assert metadata["target_sha256"] == manifest["sha256"]
    from experiments.true_target.initialization import audit_initialization
    if initialization == "random":
        assert audit_initialization()["target_sha256"] == manifest["sha256"]
    write_json(output / "required.json", required)
    debug = launch_job(f"debug_initialization(objective={objective!r}, initialization={initialization!r})", QUEUE, GPUS, cpus=CPUS, mem=MEM, extra_env=ENV,
                       **GPU_LAUNCH_OPTIONS, time_limit="00:10:00")
    # The production grid waits for a real GPU check of the initial weights and eight updates.
    job = submit_cells(required, dependency=f"afterok:{debug}", objective=objective, initialization=initialization)
    finalizer = submit_finalizer(job, objective=objective, initialization=initialization)
    debug_watch = submit_debug_watch(debug, objective, initialization)
    record = dict(debug=debug, sweep=job, finalize=finalizer, required=required,
                  debug_watch=debug_watch, debug_attempt=0,
                  batch_size=BATCH_SIZE, student_seed=SEED, training_objective=objective,
                  student_initialization=initialization,
                  gpu_queue=QUEUE, learning_rates=LEARNING_RATES)
    write_json(output / "pipeline.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--recover-debug", action="store_true")
    parser.add_argument("--objective", choices=["sample_nll", "teacher_cross_entropy"], default="sample_nll")
    parser.add_argument("--initialization", choices=["random", "teacher_checkpoint"], default="random")
    args = parser.parse_args()
    if args.recover_debug:
        recover_debug(args.submit, args.objective, args.initialization)
    else:
        pipeline(args.submit, args.objective, args.initialization)
