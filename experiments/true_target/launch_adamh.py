"""Auditable AdamH follow-up on the existing fixed target and sample corpus."""
import argparse
import json
import math
import shutil
import time

import torch

from experiments.true_target.adamh import provenance
from experiments.true_target.assignment2_hyperball import should_use_adamh
from experiments.true_target.launch import QUEUE, GPUS, CPUS, MEM, MAX_CONCURRENT, ENV, EXCLUDE
from experiments.true_target.spec import *
from slurm_launch import launch_job, launch_job_array

OUTPUT = RESULTS / "adamh"


def train_student(tokens, lr):
    from experiments.true_target.train import train_model
    return train_model(kind="student", tokens=tokens, lr=lr, optimizer_name="adamh")


def debug_adamh():
    """Eight real updates with the production data/config, checking matrix norms."""
    import experiments.true_target.train as worker
    initial_norms = {}
    maximum_drift = 0.
    original_train = worker.train

    def matrices(model):
        for module_name, module in model.named_modules():
            for name, parameter in module.named_parameters(recurse=False):
                if should_use_adamh(module, name, parameter):
                    yield f"{module_name}.{name}", parameter

    def check_norms(model, step):
        nonlocal maximum_drift
        for name, parameter in matrices(model):
            drift = abs(parameter.detach().float().norm().item() / initial_norms[name] - 1)
            maximum_drift = max(maximum_drift, drift)
        if maximum_drift > 1e-5:
            raise RuntimeError(f"AdamH matrix norm drift at step {step}: {maximum_drift}")

    def checked_train(*args, **kwargs):
        callback = kwargs.get("post_init_callback")

        def initialize(model):
            initial_norms.update({name: p.detach().float().norm().item() for name, p in matrices(model)})
            if callback:
                callback(model)

        kwargs.update(post_init_callback=initialize, post_optimizer_step_callback=check_norms,
                      force_run=True)
        return original_train(*args, **kwargs)

    start = time.time()
    worker.train = checked_train
    try:
        result = worker.train_model("student", tokens=HORIZONS[0], lr=.003,
                                    optimizer_name="adamh", debug=True)
    finally:
        worker.train = original_train
    assert result["outcome"]["completed_steps"] == 8
    assert math.isfinite(result["final_validation_nll"])
    assert len(initial_norms) == 57
    verification = dict(passed=True, matrix_tensors=len(initial_norms), maximum_relative_norm_drift=maximum_drift,
                        final_target_sample_validation_nll=result["final_validation_nll"],
                        target_sha256=result["target_sha256"], elapsed_seconds=time.time() - start,
                        **provenance())
    write_json(OUTPUT / "verification.json", verification)
    print(f"ADAMH_DEBUG_PASS={json.dumps(verification)}", flush=True)
    return verification


def calls_for(cells):
    return [f"train_student(tokens={tokens}, lr={lr!r})" for tokens, lr in sorted(cells, reverse=True)]


def submit_cells(cells, dependency=None):
    calls = calls_for(cells)
    print(f"AdamH grid: {len(calls)} cells, {QUEUE}, {GPUS} GPU/cell, concurrency={MAX_CONCURRENT}")
    for call in calls:
        print(call)
    return launch_job_array(calls, QUEUE, GPUS, cpus=CPUS, mem=MEM, max_concurrent=MAX_CONCURRENT,
                            dependency=dependency, extra_env=ENV, exclude=EXCLUDE, time_limit="12:00:00")


def submit_finalizer(job, round_number=0, retry_round=0):
    return launch_job(f"finalize(round_number={round_number}, retry_round={retry_round})", "john", 0,
                      cpus=4, mem=64, dependency=f"afterany:{job}", extra_env=ENV, time_limit="01:00:00")


def launch_sweep():
    verification = json.loads((OUTPUT / "verification.json").read_text())
    assert verification["passed"] and verification["source_sha256"] == provenance()["source_sha256"]
    manifest = frozen_manifest()
    for split in ("train", "tune", "test"):
        metadata = json.loads((DATA / f"samples_{split}" / "metadata.json").read_text())
        assert metadata["target_sha256"] == manifest["sha256"]
    if (OUTPUT / "sweep.json").exists():
        print("AdamH sweep already submitted; preserving its job IDs", flush=True)
        return json.loads((OUTPUT / "sweep.json").read_text())
    required = [(tokens, lr) for tokens in HORIZONS for lr in LEARNING_RATES]
    write_json(OUTPUT / "required.json", required)
    job = submit_cells(required)
    finalizer = submit_finalizer(job)
    record = dict(sweep=job, finalize=finalizer, cells=len(required), **provenance())
    write_json(OUTPUT / "sweep.json", record)
    return record


def finalize(round_number=0, retry_round=0):
    required = json.loads((OUTPUT / "required.json").read_text())
    missing = []
    for tokens, lr in required:
        path = OUTPUT / f"{student_id(tokens, lr)}.json"
        row = json.loads(path.read_text()) if path.exists() else {}
        if not (row.get("complete") and ("test" in row or row.get("divergent"))):
            missing.append((tokens, lr))
    if missing:
        if retry_round >= 2:
            write_json(OUTPUT / "attention_required.json", dict(stage="students", missing=missing))
            raise RuntimeError(f"AdamH cells repeatedly incomplete: {missing}")
        job = submit_cells(missing)
        next_job = submit_finalizer(job, round_number, retry_round + 1)
        write_json(OUTPUT / f"retry_{round_number}_{retry_round}.json",
                   dict(job=job, finalize=next_job, cells=missing))
        return
    from experiments.true_target.analyze import analyze
    result = analyze(optimizer_name="adamh")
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
        write_json(OUTPUT / "required.json", required + extra)
        job = submit_cells(extra)
        next_job = submit_finalizer(job, round_number + 1)
        write_json(OUTPUT / f"lr_expansion_{round_number}.json", dict(job=job, finalize=next_job, cells=extra))
        return
    record = dict(complete=not result["boundaries"], boundary_optima=result["boundaries"],
                  fits=result["fits"], figure=str(PLOTS / "adamh/scaling.png"))
    write_json(OUTPUT / "finalized.json", record)
    if result["boundaries"]:
        write_json(OUTPUT / "attention_required.json", dict(stage="lr_coverage", horizons=result["boundaries"]))
        raise RuntimeError("AdamH optimum still on an LR boundary after two expansions")


def pipeline(submit=False):
    required = [(tokens, lr) for tokens in HORIZONS for lr in LEARNING_RATES]
    print(f"AdamH: {len(HORIZONS)} horizons x {len(LEARNING_RATES)} LRs = {len(required)} runs")
    print(json.dumps(provenance(), indent=2))
    print("Debug: debug_adamh(); after success: launch_sweep(); after sweep: finalize()")
    for call in calls_for(required):
        print(call)
    if not submit:
        return
    # Final FP32 exports need about 3.6 GB for the base grid. AdamH training
    # omits intermediate optimizer snapshots; retries restart deterministically.
    if shutil.disk_usage(SCRATCH).free < 5 * 1024 ** 3:
        raise RuntimeError("AdamH sweep needs at least 5 GiB free scratch for final model exports")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "pipeline.json").exists():
        print("AdamH pipeline already submitted", flush=True)
        return json.loads((OUTPUT / "pipeline.json").read_text())
    debug = launch_job("debug_adamh()", QUEUE, GPUS, cpus=CPUS, mem=MEM, extra_env=ENV,
                       exclude=EXCLUDE, time_limit="00:30:00")
    dispatcher = launch_job("launch_sweep()", "john", 0, cpus=2, mem=16, extra_env=ENV,
                            dependency=f"afterok:{debug}", time_limit="00:15:00")
    record = dict(debug=debug, dispatcher=dispatcher, required=required, **provenance())
    write_json(OUTPUT / "pipeline.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    pipeline(args.submit)
