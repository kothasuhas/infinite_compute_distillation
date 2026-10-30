"""Run sample_shards on every chip of one TPU host (an Iris job's command).

Installs the golden teacher from <gcs>/work/ckpts/<TEACHER> into a local work directory,
then starts one `sample_shards` process per chip (one visible chip each, as the loop's
cell runner does) on a round-robin share of the tasks, and fails if any process fails.

  python -m experiments.true_target.sample_host --gcs gs://... --out gs://... --tasks ...
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from experiments.true_target.spec import TEACHER

CHIPS = 4


def chip_environment(chip):
    port = 8476 + chip
    return {
        "PJRT_DEVICE": "TPU", "TPU_VISIBLE_CHIPS": str(chip),
        "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1", "TPU_PROCESS_BOUNDS": "1,1,1",
        "TPU_PROCESS_PORT": str(port), "TPU_PROCESS_ADDRESSES": f"localhost:{port}",
        "TPU_MESH_CONTROLLER_ADDRESS": f"localhost:{port}", "TPU_MESH_CONTROLLER_PORT": str(port),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gcs", required=True, help="gs:// root holding work/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    args = parser.parse_args()
    import gcsfs

    fs = gcsfs.GCSFileSystem()
    work = Path.cwd() / "work"
    teacher = work / "ckpts" / TEACHER
    source = f"{args.gcs.removeprefix('gs://')}/work/ckpts/{TEACHER}"
    teacher.mkdir(parents=True, exist_ok=True)
    for path in fs.find(source):
        fs.get(path, str(teacher / path.rsplit("/", 1)[1]))
    print(f"installed {TEACHER}: {sorted(p.name for p in teacher.iterdir())}", flush=True)
    processes = []
    for chip in range(CHIPS):
        share = args.tasks[chip::CHIPS]
        if not share:
            continue
        env = {**os.environ, **chip_environment(chip), "ICD_WORKDIR": str(work),
               "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "8"}
        command = [sys.executable, "-m", "experiments.true_target.sample_shards",
                   "--out", args.out, "--tasks", *share]
        processes.append((chip, subprocess.Popen(command, env=env)))
        print(f"chip {chip}: {share}", flush=True)
    failed = [chip for chip, process in processes if process.wait() != 0]
    if failed:
        raise SystemExit(f"sampling failed on chips {failed}")
    print("all shards done", flush=True)


if __name__ == "__main__":
    main()
