import inspect
import os
import random
from types import SimpleNamespace
from pathlib import Path
import settings


def get_user():
    return settings.USER


USER_CONFIG = SimpleNamespace(
    hf_user=settings.HF_USER, wandb_entity=settings.WANDB_ENTITY,
    wandb_project=settings.WANDB_PROJECT, model_dir=str(settings.MODEL_DIR),
    cache_dir=str(settings.CACHE_DIR), repo_dir=str(settings.REPO),
    slurm_log_dir=str(settings.LOG_DIR), temp_script_dir=str(settings.SCRIPT_DIR),
    uv_path=settings.UV, uv_project_environment=str(settings.UV_ENV),
    uv_cache_dir=str(settings.UV_CACHE), slurm_exclude=settings.SLURM_EXCLUDE)
HF_USER = USER_CONFIG.hf_user
WANDB_ENTITY = USER_CONFIG.wandb_entity
WANDB_PROJECT = USER_CONFIG.wandb_project
MODEL_DIR = USER_CONFIG.model_dir
CACHE_DIR = USER_CONFIG.cache_dir
REPO_DIR = USER_CONFIG.repo_dir
SLURM_LOG_DIR = USER_CONFIG.slurm_log_dir
TEMP_SCRIPT_DIR = USER_CONFIG.temp_script_dir
UV_PATH = USER_CONFIG.uv_path
UV_PROJECT_ENVIRONMENT = USER_CONFIG.uv_project_environment
UV_CACHE_DIR = USER_CONFIG.uv_cache_dir


class LazyBatches:
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_batches = (len(dataset) + batch_size - 1) // batch_size

    def __len__(self):
        return self.num_batches

    def __getitem__(self, idx):
        import torch

        if idx < 0:
            idx += self.num_batches
        if idx < 0 or idx >= self.num_batches:
            raise IndexError(idx)
        start = idx * self.batch_size
        batch_input_ids = self.dataset[start : start + self.batch_size]["input_ids"]
        return torch.as_tensor(batch_input_ids, dtype=torch.long)

    def __iter__(self):
        for idx in range(self.num_batches):
            yield self[idx]


def create_batches(dataset, batch_size):
    return LazyBatches(dataset, batch_size)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def format_token_count(token_count):
    token_count = int(token_count)

    def format_scaled(value, suffix):
        if value >= 100:
            text = f"{value:.0f}"
        elif value >= 10:
            text = f"{value:.1f}"
        else:
            text = f"{value:.2f}"
        text = text.rstrip("0").rstrip(".")
        return f"{text}{suffix}"

    for scale, suffix in [
        (1_000_000_000, "B"),
        (1_000_000, "M"),
        (1_000, "K"),
    ]:
        if token_count >= scale:
            return format_scaled(token_count / scale, suffix)
    return str(token_count)


def seed_everything(seed):
    if seed is not None:
        import numpy as np
        import torch
        import transformers

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        transformers.set_seed(seed)


def extract_import_statement():
    caller_frame = inspect.stack()[2]
    caller_file = caller_frame.filename
    path = str(Path(caller_file).resolve().relative_to(settings.REPO))
    if not path.endswith(".py"):
        raise ValueError(f"Expected Python caller path, got {path}")
    module_path = path[:-3].replace(os.sep, ".")
    return f"from {module_path} import *"


def mix_datasets(input_datasets, shuffle_seed=0):
    import datasets

    concat_dataset = datasets.concatenate_datasets(input_datasets)
    return concat_dataset.shuffle(seed=shuffle_seed)


def ensure_runtime_dirs():
    for path in [
        MODEL_DIR,
        CACHE_DIR,
        SLURM_LOG_DIR,
        TEMP_SCRIPT_DIR,
        UV_PROJECT_ENVIRONMENT,
        UV_CACHE_DIR,
        "cache",
        "plots",
    ]:
        Path(path).mkdir(parents=True, exist_ok=True)
