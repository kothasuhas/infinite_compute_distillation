"""BOS + 15-token disjoint chunks from the existing local DCLM Arrow files."""
from pathlib import Path
from settings import DCLM_DATASET, DCLM_ARROW_DIR
import json
import math
import os

import numpy as np
from experiments.true_target.spec import BOS, CONTEXT, DATA, PAYLOAD, TARGET_ROWS, VOCAB, write_json, digest

SOURCE_NAME = "dclm_tokenized_n12361963_ctx1024_pg_sp4096_eos"


class TokenRows:
    def __init__(self, path, length=None, order=None, repeat=False):
        self.path = Path(path)
        self.metadata = json.loads((self.path / "metadata.json").read_text())
        self.length = self.metadata["num_sequences"] if length is None else int(length)
        self.repeat = repeat
        if self.length <= 0 or (not repeat and self.length > self.metadata["num_sequences"]):
            raise ValueError("Invalid row prefix")
        self.tokens = np.memmap(self.path / "tokens.bin", dtype=np.uint16, mode="c",
                                shape=(self.metadata["num_sequences"], CONTEXT))
        self.order = order

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.length)
            indices = slice(start, stop, step) if self.order is None else self.order[start:stop:step]
            if self.repeat:
                indices = (np.arange(start, stop, step) if self.order is None else indices) % self.metadata["num_sequences"]
        else:
            if idx < 0:
                idx += self.length
            if not 0 <= idx < self.length:
                raise IndexError(idx)
            indices = idx if self.order is None else self.order[idx]
            if self.repeat:
                indices %= self.metadata["num_sequences"]
        return {"input_ids": self.tokens[indices]}

    def select(self, indices):
        if not isinstance(indices, range) or indices.start != 0 or indices.step != 1:
            raise ValueError("Only contiguous prefixes are supported")
        return TokenRows(self.path, indices.stop, self.order, repeat=self.repeat)

    def shuffle(self, seed=None):
        if seed is None:
            return self
        order = np.arange(self.length, dtype=np.int32)
        np.random.default_rng(seed).shuffle(order)
        return TokenRows(self.path, self.length, order, repeat=self.repeat)


def source_files(split):
    if DCLM_ARROW_DIR:
        files = sorted(Path(DCLM_ARROW_DIR).glob(f"*-{split}*.arrow"))
        if not files:
            raise FileNotFoundError(f"No {split} Arrow files under ICD_DCLM_ARROW_DIR")
        return files
    cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "datasets"
    namespace, name = DCLM_DATASET.split("/", 1)
    candidates = sorted(cache_root.glob(f"{namespace}___{name}/default/0.0.0/*/dataset_info.json"))
    return sorted(candidates[-1].parent.glob(f"*-{split}*.arrow")) if candidates else []


def source_batches(split, needed):
    """Read local Arrow or stream only the required tokenized HF row prefix."""
    from datasets import Dataset, concatenate_datasets, load_dataset
    files = source_files(split)
    if files:
        source = concatenate_datasets([Dataset.from_file(str(f)) for f in files])
        if needed > len(source):
            raise ValueError("Insufficient fresh source tokens")
        for start in range(0, needed, 4096):
            yield np.asarray(source[start:min(start + 4096, needed)]["input_ids"])
    else:
        source = load_dataset(DCLM_DATASET, split=split, streaming=True)
        buffer = []
        for index, row in enumerate(source):
            if index >= needed:
                break
            buffer.append(row["input_ids"])
            if len(buffer) == 4096:
                yield np.asarray(buffer)
                buffer = []
        if buffer:
            yield np.asarray(buffer)


def build_split(split, num_rows):
    path = DATA / f"dclm_{split}"
    if (path / "metadata.json").exists():
        cached = TokenRows(path)
        assert len(cached) == num_rows
        assert (path / "tokens.bin").stat().st_size == num_rows * CONTEXT * 2
        return cached.metadata
    files = source_files(split)
    needed = math.ceil(num_rows * PAYLOAD / 1023)
    path.mkdir(parents=True, exist_ok=True)
    out = np.memmap(path / "tokens.bin.tmp", mode="w+", dtype=np.uint16, shape=(num_rows, CONTEXT))
    out[:, 0] = BOS
    written = 0
    pending = np.empty(0, dtype=np.int32)
    for batch_index, rows in enumerate(source_batches(split, needed)):
        assert rows.ndim == 2 and rows.shape[1] == 1024
        assert np.all(rows[:, 0] == BOS)
        assert rows.min() >= 0 and rows.max() < VOCAB
        payload = np.concatenate((pending, rows[:, 1:].reshape(-1)))
        n = min(len(payload) // PAYLOAD, num_rows - written)
        out[written:written + n, 1:] = payload[:n * PAYLOAD].reshape(n, PAYLOAD)
        pending = payload[n * PAYLOAD:]
        written += n
        if batch_index % 20 == 0:
            print(f"DCLM {split}: {written:,}/{num_rows:,} rows", flush=True)
    assert written == num_rows
    out.flush()
    del out
    os.replace(path / "tokens.bin.tmp", path / "tokens.bin")
    meta = dict(num_sequences=num_rows, context_length=CONTEXT, bos_id=BOS,
                input_tokens=num_rows * CONTEXT, predicted_tokens=num_rows * PAYLOAD,
                source_rows_consumed=needed, source_payload_tokens_consumed=num_rows * PAYLOAD,
                source_files=[str(f) for f in files], source_split=split,
                source_repo=DCLM_DATASET,
                packing="Remove source BOS, concatenate unique payloads, pack 15 and prepend BOS; no repetition",
                sha256=digest(path / "tokens.bin"))
    write_json(path / "metadata.json", meta)
    return meta


def prepare_dclm():
    train = build_split("train", TARGET_ROWS)
    val = build_split("validation", 65_536)
    print(json.dumps({"train": train, "validation": val}, indent=2), flush=True)


if __name__ == "__main__":
    prepare_dclm()
