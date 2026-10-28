"""Auditable staged launch; use --stage prepare/target/samples/sweep/analyze."""
import argparse
import json
import re
import subprocess

from experiments.true_target.data import prepare_dclm
from experiments.true_target.train import train_model, debug_target
from experiments.true_target.spec import *
from slurm_launch import launch_job, launch_job_array

from settings import SLURM_EXCLUDE

QUEUE = "gpu"
EXCLUDE = SLURM_EXCLUDE
GPUS = 1
CPUS = 2
MEM = 32
MAX_CONCURRENT = 8
ENV = {"HARD_DL_RUNTIME_DIR": str(SCRATCH / "runtime"), "WANDB_DIR": str(SCRATCH / "wandb"),
       "WANDB_MODE": "offline",
       "OMP_NUM_THREADS": "2",
       "TMPDIR": str(SCRATCH / "runtime/tmp"), "TEMP": str(SCRATCH / "runtime/tmp"),
       "TMP": str(SCRATCH / "runtime/tmp"),
       "TORCHINDUCTOR_CACHE_DIR": str(SCRATCH / "runtime/torchinductor"),
       "TRITON_CACHE_DIR": str(SCRATCH / "runtime/triton")}


def launch(stage, submit=False, dependency=None):
    if stage == "prepare":
        calls = ["prepare_dclm()"]
    elif stage == "debug":
        calls = ["debug_target()"]
    elif stage == "integration":
        calls = ["verify_student_pipeline()"]
    elif stage == "target":
        calls = ["train_model(kind='target')"]
    elif stage == "target_samples":
        calls = ["target_and_samples()"]
    elif stage == "samples":
        if submit:
            frozen_manifest()
        calls = ["sample_all()"]
    elif stage == "sweep":
        if submit:
            frozen_manifest()
            assert (DATA / "samples_train" / "metadata.json").exists()
        calls = [f"train_model(kind='student', tokens={tokens}, lr={lr!r})"
                 for tokens in reversed(HORIZONS) for lr in LEARNING_RATES]
    elif stage == "analyze":
        calls = ["finalize()"]
    else:
        raise ValueError(stage)
    print(f"stage={stage} jobs={len(calls)} submit={submit} dependency={dependency}")
    for call in calls:
        print(call)
    if not submit:
        return None
    for path in [SCRATCH / "wandb", SCRATCH / "runtime/tmp", SCRATCH / "runtime/torchinductor", SCRATCH / "runtime/triton"]:
        path.mkdir(parents=True, exist_ok=True)
    if stage in {"prepare", "analyze"}:
        job = launch_job(calls[0], "john", 0, cpus=4, mem=64,
                         dependency=dependency, extra_env=ENV)
    elif len(calls) == 1:
        job = launch_job(calls[0], QUEUE, GPUS, cpus=CPUS, mem=MEM,
                         dependency=dependency, extra_env=ENV, exclude=EXCLUDE,
                         time_limit="00:15:00" if stage in {"debug", "integration"} else "12:00:00")
    else:
        job = launch_job_array(calls, QUEUE, GPUS, cpus=CPUS, mem=MEM,
                               max_concurrent=MAX_CONCURRENT, dependency=dependency, extra_env=ENV,
                               time_limit="12:00:00", exclude=EXCLUDE)
    write_json(RESULTS / f"launch_{stage}.json", dict(stage=stage, job_id=job, calls=calls))
    return job


def sample_all():
    from experiments.true_target.sample import sample_all as run
    return run()


def verify_student_pipeline():
    from experiments.true_target.verify import verify_student_pipeline as run
    return run()


def target_and_samples():
    train_model(kind="target")
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    sample_all()


def launch_downstream(attempt=0):
    """Dependency dispatcher; resume a failed upstream stage without changing science."""
    ready = all((DATA / f"samples_{split}" / "metadata.json").exists() for split in ["train", "tune", "test"])
    if not ready:
        if attempt >= 2:
            write_json(RESULTS / "attention_required.json", dict(stage="target_samples", reason="Repeated upstream failure"))
            raise RuntimeError("Target/sampling failed repeatedly; see upstream Slurm logs")
        previous = json.loads((RESULTS / (f"upstream_retry_{attempt - 1}.json" if attempt else "pipeline.json")).read_text())
        job_id = previous["target_and_samples"]
        query = subprocess.run(["sacct", "-X", "-j", str(job_id), "-n", "-P", "--format=State"],
                               text=True, capture_output=True, check=True).stdout
        log = SCRATCH / "slurmjobs" / f"{job_id}.out"
        tail = log.read_text()[-16000:] if log.exists() else ""
        infrastructure_failure = any(word in query for word in ["NODE_FAIL", "TIMEOUT", "PREEMPTED", "BOOT_FAIL"])
        infrastructure_failure |= any(word in tail for word in ["ConnectionResetError", "Temporary failure", "Input/output error"])
        if not infrastructure_failure:
            write_json(RESULTS / "attention_required.json", dict(stage="target_samples", job=job_id, state=query, log=str(log)))
            raise RuntimeError(f"Upstream stage needs inspection: {log}")
        retry = launch("target_samples", submit=True)
        dispatch = launch_job(f"launch_downstream(attempt={attempt + 1})", "john", 0, cpus=1, mem=8,
                              dependency=f"afterany:{retry}", extra_env=ENV)
        write_json(RESULTS / f"upstream_retry_{attempt}.json", dict(target_and_samples=retry, dispatch=dispatch))
        return
    frozen_manifest()
    if (RESULTS / "downstream.json").exists():
        print("Downstream jobs already submitted; preserving the existing grid", flush=True)
        return
    job = launch("sweep", submit=True)
    analysis = launch("analyze", submit=True, dependency=f"afterany:{job}")
    write_json(RESULTS / "downstream.json", dict(sweep=job, analysis=analysis))


def launch_pipeline_after_debug(debug_job):
    target = launch("target_samples", submit=True, dependency=f"afterok:{debug_job}" if debug_job else None)
    dispatch = launch_job("launch_downstream()", "john", 0, cpus=1, mem=8,
                          dependency=f"afterany:{target}", extra_env=ENV)
    write_json(RESULTS / "pipeline.json", dict(debug=debug_job, target_and_samples=target, dispatch=dispatch))
    return target, dispatch


def analyze():
    from experiments.true_target.analyze import analyze as run
    return run()


def finalize(round_number=0, retry_round=0):
    missing = []
    required = {(tokens, lr) for tokens in HORIZONS for lr in LEARNING_RATES}
    for path in sorted(RESULTS.glob("lr_expansion_*.json")):
        for call in json.loads(path.read_text())["calls"]:
            match = re.search(r"tokens=(\d+), lr=([\d.eE+-]+)", call)
            if match is None:
                raise ValueError(f"Invalid recorded LR expansion: {call}")
            required.add((int(match[1]), float(match[2])))
    write_json(RESULTS / 'required.json', sorted(required))
    for tokens, lr in sorted(required, reverse=True):
        path = RESULTS / f"{student_id(tokens, lr)}.json"
        row = json.loads(path.read_text()) if path.exists() else {}
        if not (row.get("complete") and ("test" in row or row.get("divergent"))):
            missing.append(f"train_model(kind='student', tokens={tokens}, lr={lr!r})")
    if missing:
        if retry_round >= 2:
            write_json(RESULTS / "attention_required.json", dict(stage="students", missing=missing))
            raise RuntimeError(f"Repeatedly incomplete student cells: {missing}")
        retry = launch_job_array(missing, QUEUE, GPUS, cpus=CPUS, mem=MEM,
                                 max_concurrent=MAX_CONCURRENT, extra_env=ENV, time_limit="12:00:00", exclude=EXCLUDE)
        next_job = launch_job(f"finalize(round_number={round_number}, retry_round={retry_round + 1})", "john", 0,
                              cpus=4, mem=32, dependency=f"afterany:{retry}", extra_env=ENV)
        write_json(RESULTS / f"student_retry_{retry_round}.json", dict(calls=missing, job=retry, finalize=next_job))
        return
    result = analyze()
    extra_calls = []
    if result["boundaries"] and round_number < 2:
        for best in result["best"]:
            tokens = best["predicted_tokens"]
            if tokens not in result["boundaries"]:
                continue
            tried = [json.loads(p.read_text())["lr"] for p in RESULTS.glob(f"d8-t{tokens}-lr*-seed{STUDENT_SEED}.json")]
            rate = best["lr"] / 3 if best["lr"] == min(tried) else best["lr"] * 1.5
            extra_calls.append(f"train_model(kind='student', tokens={tokens}, lr={rate!r})")
    if extra_calls:
        job = launch_job_array(extra_calls, QUEUE, GPUS, cpus=CPUS, mem=MEM,
                               max_concurrent=MAX_CONCURRENT, extra_env=ENV, exclude=EXCLUDE, time_limit="12:00:00")
        followup = launch_job(f"finalize(round_number={round_number + 1})", "john", 0,
                              cpus=4, mem=32, dependency=f"afterany:{job}", extra_env=ENV)
        write_json(RESULTS / f"lr_expansion_{round_number}.json", dict(calls=extra_calls, job=job, finalize=followup))
    else:
        write_json(RESULTS / "finalized.json", dict(complete=not result["boundaries"],
                   remaining_boundary_optima=result["boundaries"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--dependency")
    args = parser.parse_args()
    launch(args.stage, args.submit, args.dependency)
