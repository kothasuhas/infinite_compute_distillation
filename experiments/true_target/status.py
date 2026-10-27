"""Lightweight status snapshot; no training libraries or W&B network calls."""
import json
import argparse
from pathlib import Path
import re
import subprocess

from experiments.true_target.spec import DATA, RESULTS, FROZEN, TARGET_STEPS, PAYLOAD, BATCH, STUDENT_SEED, experiment_variant


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def snapshot():
    pipeline = read(RESULTS / "pipeline.json") or {}
    job_ids = {str(v) for k, v in pipeline.items() if k in {"target_and_samples", "dispatch"} and v}
    for pattern in ["downstream.json", "lr_expansion_*.json", "student_retry_*.json", "upstream_retry_*.json", "finalized.json"]:
        for path in RESULTS.glob(pattern):
            record = read(path)
            job_ids.update(str(v) for k, v in record.items()
                           if k in {"sweep", "analysis", "email", "job", "finalize", "target_and_samples", "dispatch"} and v)
    out = {"frozen_target": (FROZEN / "manifest.json").exists()}
    history = RESULTS / "target-v1.history.jsonl"
    if history.exists():
        records = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
        out["target_validation"] = records[-1]
    latest_job = read(RESULTS / "launch_target_samples.json") or {}
    log = RESULTS.parents[1] / "slurmjobs" / f"{latest_job.get('job_id')}.out"
    if log.exists():
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 16000))
            tail = f.read().decode(errors="replace")
        steps = re.findall(r"(\d+)/" + str(TARGET_STEPS), tail)
        if steps:
            out["target_step"] = max(int(steps[-1]), out.get("target_validation", {}).get("step", 0))
        errors = [line for line in tail.splitlines() if "Error:" in line or "AssertionError" in line]
        if errors:
            out["recent_errors"] = errors[-3:]
    out["samples"] = {}
    for split in ["train", "tune", "test"]:
        meta = read(DATA / f"samples_{split}" / "metadata.json")
        progress = read(DATA / f"samples_{split}" / "progress.json")
        if meta:
            out["samples"][split] = {"complete": True, "generated_tokens": meta["generated_tokens"]}
        elif progress:
            out["samples"][split] = {"complete": False, "generated_tokens": progress["completed_rows"] * PAYLOAD}
    students = [read(p) for p in RESULTS.glob("d8-t*-lr*-seed*.json")]
    out["student_cells"] = {"complete": sum(bool(r.get("complete") and ("test" in r or r.get("divergent"))) for r in students),
                             "awaiting_evaluation": sum(bool(r.get("complete") and "test" not in r and not r.get("divergent")) for r in students)}
    out["finalized"] = read(RESULTS / "finalized.json")
    out["attention"] = read(RESULTS / "attention_required.json")
    if job_ids:
        command = ["squeue", "-h", "-j", ",".join(sorted(job_ids)), "-o", "%i|%T|%M|%R"]
        queue = subprocess.run(command, capture_output=True, text=True)
        out["queue"] = queue.stdout.strip().splitlines()
    return out


def variant_snapshot(optimizer_name, batch_size=BATCH, student_seed=STUDENT_SEED, objective="sample_nll",
                     initialization="random", training_source="teacher_samples"):
    variant = experiment_variant(optimizer_name, batch_size, student_seed, objective, initialization, training_source)
    output = RESULTS / variant
    students = [read(p) for p in output.glob(f"d8-t*-lr*-seed{student_seed}.json")]
    required = read(output / "required.json") or (read(output / "pipeline.json") or {}).get("required", [])
    job_ids = set()
    for pattern in ("pipeline.json", "sweep.json", "retry_*.json", "lr_expansion_*.json"):
        for path in output.glob(pattern):
            record = read(path)
            job_ids.update(str(value) for key, value in record.items()
                           if key in {"debug", "debug_watch", "dispatcher", "sweep", "finalize", "job"} and value)
    progress = []
    for path in output.glob("d8-t*.history.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if rows:
            row = rows[-1]
            progress.append(dict(name=path.name, step=row["step"],
                                 target_sample_val_loss=row.get("target_sample_val_loss")))
    out = dict(optimizer=optimizer_name, batch_size=batch_size, student_seed=student_seed,
               training_objective=objective,
               training_source=training_source,
               student_initialization=initialization,
               verification=read(output / "verification.json"),
               student_cells=dict(required=len(required),
                                  complete=sum(bool(r.get("complete") and ("test" in r or r.get("divergent")))
                                               for r in students),
                                  awaiting_evaluation=sum(bool(r.get("complete") and "test" not in r
                                                               and not r.get("divergent")) for r in students)),
               progress=progress, finalized=read(output / "finalized.json"),
               attention=read(output / "attention_required.json"))
    if job_ids:
        query = subprocess.run(["squeue", "-h", "-j", ",".join(sorted(job_ids)), "-o", "%i|%T|%M|%R"],
                               capture_output=True, text=True)
        out["queue"] = query.stdout.strip().splitlines()
        accounting = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(sorted(job_ids)),
                                      "--format=JobID,State,ExitCode"], capture_output=True, text=True)
        out["failed_jobs"] = []
        for line in accounting.stdout.splitlines():
            job, state, exit_code = line.split("|")[:3]
            if state.split()[0] in {"FAILED", "NODE_FAIL", "BOOT_FAIL", "TIMEOUT", "OUT_OF_MEMORY"}:
                out["failed_jobs"].append(dict(job=job, state=state, exit_code=exit_code))
    return out


def adamh_snapshot():
    return variant_snapshot("adamh")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", choices=["adamw", "adamh", "muonh"], default="adamw")
    parser.add_argument("--batch-size", type=int, default=BATCH)
    parser.add_argument("--student-seed", type=int, default=STUDENT_SEED)
    parser.add_argument("--objective", choices=["sample_nll", "teacher_cross_entropy"], default="sample_nll")
    parser.add_argument("--initialization", choices=["random", "teacher_checkpoint"], default="random")
    parser.add_argument("--training-source", choices=["teacher_samples", "dclm"], default="teacher_samples")
    args = parser.parse_args()
    variant = experiment_variant(args.optimizer, args.batch_size, args.student_seed, args.objective, args.initialization, args.training_source)
    print(json.dumps(variant_snapshot(args.optimizer, args.batch_size, args.student_seed, args.objective, args.initialization, args.training_source)
                     if variant else snapshot(), indent=2))
