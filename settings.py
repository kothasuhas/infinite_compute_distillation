"""Portable paths and optional service/cluster settings, configured through the environment."""
import getpass
import os
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parent
USER = getpass.getuser()
WORKDIR = Path(os.environ.get("ICD_WORKDIR", os.environ.get("TRUE_TARGET_SCRATCH",
    str(Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "infinite_compute_distillation")))).expanduser()
PLOTS = REPO / "plots"
MODEL_DIR = WORKDIR / "ckpts"
CACHE_DIR = WORKDIR / "cache"
LOG_DIR = WORKDIR / "slurmjobs"
SCRIPT_DIR = WORKDIR / "scripts"
RUNTIME_DIR = WORKDIR / "runtime"
UV = os.environ.get("ICD_UV", shutil.which("uv") or "uv")
UV_ENV = Path(os.environ.get("UV_PROJECT_ENVIRONMENT", REPO / ".venv"))
UV_CACHE = Path(os.environ.get("UV_CACHE_DIR", Path.home() / ".cache" / "uv"))
WANDB_ENTITY = os.environ.get("WANDB_ENTITY", "")
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "infinite_compute_distillation")
WANDB_ENABLED = os.environ.get("ICD_WANDB", "0") == "1"
HF_USER = os.environ.get("HF_USER", "")
DCLM_DATASET = os.environ.get("ICD_DCLM_DATASET", "kothasuhas/dclm_tokenized_n12361963_ctx1024_pg_sp4096_eos")
DCLM_ARROW_DIR = os.environ.get("ICD_DCLM_ARROW_DIR", "")
SLURM_ACCOUNT = os.environ.get("ICD_SLURM_ACCOUNT", "")
SLURM_PARTITIONS = os.environ.get("ICD_SLURM_PARTITIONS", "")
SLURM_CPU_ACCOUNT = os.environ.get("ICD_SLURM_CPU_ACCOUNT", SLURM_ACCOUNT)
SLURM_CPU_PARTITION = os.environ.get("ICD_SLURM_CPU_PARTITION", "")
SLURM_EXCLUDE = os.environ.get("ICD_SLURM_EXCLUDE", "")
