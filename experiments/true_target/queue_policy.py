"""Joint jag/MISO scheduling policy and auditable updates of pending sweep arrays."""
import argparse
from datetime import datetime, timezone
import json
import re
import subprocess

from experiments.true_target.spec import RESULTS, SCRATCH, write_json
from slurm_launch import queue_info

from settings import SLURM_EXCLUDE

QUEUE = "gpu"
EXCLUDE = SLURM_EXCLUDE
GPU_LAUNCH_OPTIONS = dict(exclude=EXCLUDE, use_default_exclusions=False)
VARIANTS = ("muonh", "adamw_seed42", "adamw_logits_seed42", "adamw_logits_from_teacher", "adamw_from_teacher")


def job_details(job):
    value = subprocess.run(["scontrol", "show", "job", "-o", str(job)],
                           capture_output=True, text=True, check=True).stdout
    return dict(re.findall(r"(?:^|\s)(\w+)=([^\s]+)", value))


def pending_plan():
    """Retain running jobs; combine an array update only when all live cells wait."""
    plan = []
    for variant in VARIANTS:
        output = RESULTS / variant
        arrays = set()
        for pattern in ("pipeline.json", "sweep.json", "retry_*.json", "lr_expansion_*.json"):
            for path in output.glob(pattern):
                record = json.loads(path.read_text())
                arrays.update(str(record[key]) for key in ("sweep", "job") if record.get(key))
        for array in sorted(arrays):
            result = subprocess.run(["squeue", "-r", "-h", "-j", array, "-o", "%i|%T"],
                                    capture_output=True, text=True)
            if not result.stdout.strip():
                continue
            result.check_returncode()
            rows = [line.split("|") for line in result.stdout.splitlines()]
            pending = [job for job, state in rows if state == "PENDING"]
            jobs = [array] if pending and len(pending) == len(rows) else pending
            for job in jobs:
                before = job_details(job)
                if "gres/gpu=" not in before.get("ReqTRES", ""):
                    raise RuntimeError(f"Refusing to change a non-GPU job: {job}")
                plan.append(dict(variant=variant, job=job,
                                 pending_cells=len(pending) if job == array else 1,
                                 before=before))
    return plan


def broaden_pending(submit=False):
    account, partitions = queue_info(QUEUE)
    plan = pending_plan()
    for item in plan:
        item["command"] = ["scontrol", "update", f"JobId={item['job']}", f"Account={account}",
                           f"Partition={partitions}", f"ExcNodeList={EXCLUDE}"]
        print(json.dumps(dict(variant=item["variant"], pending_cells=item["pending_cells"],
                              command=item["command"], submit=submit)), flush=True)
    if not submit:
        return plan
    for item in plan:
        subprocess.run(item["command"], check=True)
        after = job_details(item["job"])
        assert after["Account"] == account
        assert after["ExcNodeList"] == (EXCLUDE or "(null)")
        if after["JobState"] == "PENDING":
            assert set(after["Partition"].split(",")) == set(partitions.split(","))
        item["after"] = after
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    policy = dict(queue=QUEUE, account=account, partitions=partitions, exclude=EXCLUDE,
                  use_default_exclusions=False, updated_utc=stamp)
    for variant in VARIANTS:
        output = RESULTS / variant
        changes = [item for item in plan if item["variant"] == variant]
        write_json(output / f"queue_update_{stamp}.json", dict(policy=policy, changes=changes))
        for name in ("pipeline.json", "sweep.json"):
            path = output / name
            if path.exists():
                record = json.loads(path.read_text())
                record.update(gpu_queue=QUEUE, scheduling=policy)
                write_json(path, record)
    print(json.dumps(dict(updated_arrays=len(plan),
                          pending_cells=sum(item["pending_cells"] for item in plan), **policy)), flush=True)
    return plan


def retry_failed_task(task, submit=False):
    """Retry one failed cell without replacing the array or its finalizer."""
    match = re.fullmatch(r"(\d+)_\d+", task)
    if not match:
        raise ValueError("Expected an individual array task ID")
    variant = None
    for candidate in VARIANTS:
        for pattern in ("pipeline.json", "sweep.json", "retry_*.json", "lr_expansion_*.json"):
            for path in (RESULTS / candidate).glob(pattern):
                record = json.loads(path.read_text())
                if match[1] in {str(record.get("sweep")), str(record.get("job"))}:
                    variant = candidate
    if variant is None:
        raise ValueError("Task is not part of these experiment sweeps")
    before = job_details(task)
    if before["JobState"] not in {"FAILED", "NODE_FAIL", "BOOT_FAIL", "OUT_OF_MEMORY", "TIMEOUT"}:
        raise RuntimeError(f"Refusing to restart task in state {before['JobState']}")
    account, partitions = queue_info(QUEUE)
    commands = [["scontrol", "requeuehold", task],
                ["scontrol", "update", f"JobId={task}", f"Account={account}",
                 f"Partition={partitions}", f"ExcNodeList={EXCLUDE}"],
                ["scontrol", "release", task]]
    log = SCRATCH / "slurmjobs" / f"{task}.out"
    evidence = dict(task=task, before=before, commands=commands,
                    failure_log_tail=log.read_text(errors="replace")[-20000:] if log.exists() else None)
    print(json.dumps(dict(task=task, variant=variant, commands=commands, submit=submit)), flush=True)
    if submit:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = RESULTS / variant / f"retry_task_{task}_{stamp}.json"
        write_json(path, evidence)
        for command in commands:
            subprocess.run(command, check=True)
        evidence["after"] = job_details(task)
        write_json(path, evidence)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--retry-task")
    args = parser.parse_args()
    if args.retry_task:
        retry_failed_task(args.retry_task, args.submit)
    else:
        broaden_pending(args.submit)
