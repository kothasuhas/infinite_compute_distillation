"""AdamW batch-1024 sweep on the existing fixed-target samples."""
import argparse
import json
import math
import shutil
import time

from experiments.true_target.launch import GPUS, CPUS, MEM, MAX_CONCURRENT, ENV, EXCLUDE as BASE_EXCLUDE
from experiments.true_target.spec import *
from slurm_launch import launch_job, launch_job_array

QUEUE = "gpu"
BATCH_SIZE = QUARTER_BATCH
LEARNING_RATES = QUARTER_BATCH_LEARNING_RATES
VARIANT = experiment_variant("adamw", BATCH_SIZE)
OUTPUT = RESULTS / VARIANT
EXCLUDE = BASE_EXCLUDE


def train_student(tokens, lr):
    from experiments.true_target.train import train_model
    return train_model(kind="student", tokens=tokens, lr=lr, optimizer_name="adamw", batch_size=BATCH_SIZE)


def debug_batch():
    from experiments.true_target.train import train_model
    start = time.time()
    result = train_model("student", tokens=HORIZONS[0], lr=.001, debug=True, batch_size=BATCH_SIZE)
    assert result["outcome"]["completed_steps"] == result["outcome"]["total_steps"] == 8
    assert result["batch_size"] == 1024 and result["num_micro_batches"] == 1
    assert result["predicted_tokens"] == 8 * BATCH_SIZE * PAYLOAD
    assert result["input_tokens"] == 8 * BATCH_SIZE * CONTEXT
    assert result["optimizer"]["name"] == "adamw" and result["optimizer"]["weight_decay"] == .1
    assert math.isfinite(result["final_validation_nll"])
    for row in result["history"]:
        assert row["input_tokens"] == row["step"] * BATCH_SIZE * CONTEXT
        assert row["predicted_tokens"] == row["step"] * BATCH_SIZE * PAYLOAD
    verification = dict(passed=True, batch_size=BATCH_SIZE, num_micro_batches=1,
                        input_tokens_per_update=BATCH_SIZE * CONTEXT,
                        predicted_tokens_per_update=BATCH_SIZE * PAYLOAD,
                        final_target_sample_validation_nll=result["final_validation_nll"],
                        target_sha256=result["target_sha256"], elapsed_seconds=time.time() - start)
    write_json(OUTPUT / "verification.json", verification)
    print(f"QUARTER_BATCH_DEBUG_PASS={json.dumps(verification)}", flush=True)
    return verification


def calls_for(cells):
    return [f"train_student(tokens={tokens}, lr={lr!r})" for tokens, lr in sorted(cells, reverse=True)]


def submit_cells(cells, dependency=None):
    calls = calls_for(cells)
    print(f"AdamW batch {BATCH_SIZE}: {len(calls)} cells, jag only, concurrency={MAX_CONCURRENT}")
    for call in calls:
        print(call)
    return launch_job_array(calls, QUEUE, GPUS, cpus=CPUS, mem=MEM, max_concurrent=MAX_CONCURRENT,
                            dependency=dependency, extra_env=ENV, exclude=EXCLUDE, time_limit="12:00:00")


def submit_finalizer(job, round_number=0, retry_round=0):
    return launch_job(f"finalize(round_number={round_number}, retry_round={retry_round})", "john", 0,
                      cpus=4, mem=64, dependency=f"afterany:{job}", extra_env=ENV, time_limit="01:00:00")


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
            raise RuntimeError(f"Quarter-batch cells repeatedly incomplete: {missing}")
        job = submit_cells(missing)
        next_job = submit_finalizer(job, round_number, retry_round + 1)
        write_json(OUTPUT / f"retry_{round_number}_{retry_round}.json",
                   dict(job=job, finalize=next_job, cells=missing))
        return
    from experiments.true_target.analyze import analyze
    result = analyze(optimizer_name="adamw", batch_size=BATCH_SIZE)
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
    write_json(OUTPUT / "finalized.json", dict(complete=not result["boundaries"],
               boundary_optima=result["boundaries"], fits=result["fits"],
               figure=str(PLOTS / VARIANT / "scaling.png")))
    if result["boundaries"]:
        write_json(OUTPUT / "attention_required.json", dict(stage="lr_coverage", horizons=result["boundaries"]))
        raise RuntimeError("Quarter-batch optimum remains on an LR boundary after two expansions")


def pipeline(submit=False):
    required = [(tokens, lr) for tokens in HORIZONS for lr in LEARNING_RATES]
    print(f"AdamW batch {BATCH_SIZE}: {len(HORIZONS)} horizons x {len(LEARNING_RATES)} LRs = {len(required)} runs")
    print(f"GPU queue: {QUEUE}; input tokens/update: {BATCH_SIZE * CONTEXT}; LRs: {LEARNING_RATES}")
    for call in calls_for(required):
        print(call)
    if not submit:
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "pipeline.json").exists():
        print("Quarter-batch pipeline already submitted", flush=True)
        return json.loads((OUTPUT / "pipeline.json").read_text())
    if shutil.disk_usage(SCRATCH).free < 5 * 1024 ** 3:
        raise RuntimeError("Quarter-batch sweep needs at least 5 GiB free for final model exports")
    manifest = frozen_manifest()
    for split in ("train", "tune", "test"):
        metadata = json.loads((DATA / f"samples_{split}" / "metadata.json").read_text())
        assert metadata["target_sha256"] == manifest["sha256"]
    write_json(OUTPUT / "required.json", required)
    debug = launch_job("debug_batch()", QUEUE, GPUS, cpus=CPUS, mem=MEM, extra_env=ENV,
                       exclude=EXCLUDE, time_limit="00:30:00")
    # Queue the grid now; Slurm releases it only after the real GPU check passes.
    job = submit_cells(required, dependency=f"afterok:{debug}")
    finalizer = submit_finalizer(job)
    record = dict(debug=debug, sweep=job, finalize=finalizer, required=required,
                  batch_size=BATCH_SIZE, gpu_queue=QUEUE, learning_rates=LEARNING_RATES)
    write_json(OUTPUT / "pipeline.json", record)
    return record



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    pipeline(args.submit)
