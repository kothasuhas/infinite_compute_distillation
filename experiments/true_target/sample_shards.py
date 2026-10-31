"""Draw the teacher-sample splits from the installed teacher, in shards, on any device.

The splits of experiments/true_target/sample.py (BOS, then exactly 15 unconditional
temperature-one draws; KV cache; BF16 autocast, FP32 softmax) with its per-shard seeds
(sha256 of "<split>:<split seed>:<shard>"), drawn by Gumbel-max from the device's own
generator (an exact categorical draw that needs no CUDA generator). A shard is
SHARD_ROWS rows of one split (tune and test are one shard each). Each shard's uint16 rows
and a small record go to <out>/<split>/shard-<n>.{bin,json}; a shard whose record exists
is skipped, so reruns resume.

  python -m experiments.true_target.sample_shards --out gs://... --tasks train:0 train:1 ...
  python -m experiments.true_target.sample_shards --assemble DIR --split train ...  (CPU)
"""
import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch

import accelerator
from experiments.true_target.native import load_decoder
from experiments.true_target.spec import (
    BOS, CONTEXT, FROZEN, PAYLOAD, SAMPLE_SEEDS, TEST_ROWS, TUNE_ROWS, HORIZONS, frozen_manifest,
)

SHARD_ROWS = 1_048_576
BATCH = 8192
ROWS = {"tune": TUNE_ROWS, "test": TEST_ROWS, "train": max(HORIZONS) // PAYLOAD}


def shard_rows(split, shard):
    return min(SHARD_ROWS, ROWS[split] - shard * SHARD_ROWS)


def shard_seed(split, shard):
    key = f"{split}:{SAMPLE_SEEDS[split]}:{shard}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % (2 ** 63 - 1)


def gumbel(shape, device):
    """Standard Gumbel noise with a fine upper tail. G = -log(-log u) is large only for u near
    1, where a float32 uniform has spacing 2^-24 at best: G is then capped near 16.6 and the
    teacher's tail tokens are drawn too rarely (the first golden shards drew tokens whose NLL
    was 0.006 nats below the entropy). Here v = 1 - u comes from two 24-bit integers, so near
    0 it has resolution 2^-48, and G = -log(-log1p(-v)) reaches about 33."""
    high = torch.randint(0, 1 << 24, shape, device=device, dtype=torch.int32).float()
    low = torch.randint(0, 1 << 24, shape, device=device, dtype=torch.int32).float()
    v = (high + (low + 0.5) * 2.0 ** -24) * 2.0 ** -24  # in (0, 1)
    return -torch.log(-torch.log1p(-v))


@torch.inference_mode()
def decode_batch(model, size, stats=False):
    device = accelerator.device()
    ids = torch.full((size, 1), BOS, device=device, dtype=torch.long)
    rows, past, nll, entropy = [ids], None, [], []
    for _ in range(PAYLOAD):
        with accelerator.autocast_bf16():
            logits, past = model(ids, past=past, last_only=True)
        log_p = torch.log_softmax(logits[:, -1].float(), dim=-1)
        # Gumbel-max: argmax(log p + G) is a draw from p.
        ids = (log_p + gumbel(log_p.shape, device)).argmax(-1, keepdim=True)
        if stats:
            nll.append(-log_p.gather(-1, ids).squeeze(-1))
            entropy.append(-(log_p.exp() * log_p).sum(-1))
        rows.append(ids)
        # One small graph per position (an unrolled 15-step graph exhausts host memory
        # when it compiles); the cache keeps one compiled graph per position and shape.
        accelerator.sync()
    if not stats:
        return torch.cat(rows, dim=1), None, None
    return torch.cat(rows, dim=1), torch.stack(nll, 1), torch.stack(entropy, 1)


@torch.inference_mode()
def cache_check(model):
    """Cached and full forwards of the same rows agree (KL), as sample.py checks."""
    accelerator.manual_seed(1791)
    rows, _, _ = decode_batch(model, 128)
    with accelerator.autocast_bf16():
        full, _ = model(rows)
        accelerator.sync()
        past, parts = None, []
        for position in range(CONTEXT):
            value, past = model(rows[:, position:position + 1], past=past)
            parts.append(value)
            accelerator.sync()
    incremental = torch.cat(parts, 1)
    log_p, log_q = torch.log_softmax(incremental.float(), -1), torch.log_softmax(full.float(), -1)
    return float((log_p.exp() * (log_p - log_q)).sum(-1).mean())


def sample(out, tasks):
    import gcsfs

    fs = gcsfs.GCSFileSystem()
    out = out.removeprefix("gs://")
    manifest = frozen_manifest()
    model = load_decoder(FROZEN)
    check = cache_check(model)
    print(f"cache check KL {check:.2e}", flush=True)
    if check > 1e-3:
        raise RuntimeError(f"cached and full forwards disagree: KL {check}")
    for task in tasks:
        split, shard = task.split(":")
        shard = int(shard)
        base = f"{out}/{split}/shard-{shard:05d}"
        if fs.exists(base + ".json"):
            print(f"{task} done before", flush=True)
            continue
        rows = shard_rows(split, shard)
        seed = shard_seed(split, shard)
        accelerator.manual_seed(seed)
        tokens = np.empty((rows, CONTEXT), dtype=np.uint16)
        start = time.time()
        nll_sum = entropy_sum = gap_sum = gap_squares = 0.0
        for begin in range(0, rows, BATCH):
            size = min(BATCH, rows - begin)
            batch, nll, entropy = decode_batch(model, size, stats=True)
            # Unbiased draws: the drawn tokens' NLL matches the entropy (paired per row).
            gap = (nll - entropy).mean(1).double().cpu().numpy()
            nll_sum += float(nll.mean(1).double().sum().cpu())
            entropy_sum += float(entropy.mean(1).double().sum().cpu())
            gap_sum, gap_squares = gap_sum + float(gap.sum()), gap_squares + float((gap ** 2).sum())
            tokens[begin:begin + size] = batch.cpu().numpy().astype(np.uint16)
        gap_mean = gap_sum / rows
        stats = {"nll": nll_sum / rows, "entropy": entropy_sum / rows, "nll_minus_entropy": gap_mean,
                 "nll_minus_entropy_se": math.sqrt(max(gap_squares / rows - gap_mean ** 2, 0) / rows)}
        local = f"/tmp/{split}-{shard:05d}.bin"
        tokens.tofile(local)
        fs.put(local, base + ".bin")
        record = {"split": split, "shard": shard, "rows": rows, "seed": seed,
                  "target_sha256": manifest["sha256"], "cache_check_kl": check,
                  "sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
                  "seconds": time.time() - start, "device": accelerator.device_name(), **stats}
        fs.pipe(base + ".json", json.dumps(record).encode())
        print(f"{task}: {rows:,} rows in {record['seconds']:.0f}s; nll - entropy "
              f"{gap_mean:+.5f} (se {stats['nll_minus_entropy_se']:.5f})", flush=True)


def assemble(source, split, destination):
    """Concatenate one split's shards into the samples_<split> layout (CPU)."""
    from pathlib import Path

    import gcsfs

    fs = gcsfs.GCSFileSystem()
    source = source.removeprefix("gs://")
    count = math.ceil(ROWS[split] / SHARD_ROWS)
    records = [json.loads(fs.cat(f"{source}/{split}/shard-{i:05d}.json")) for i in range(count)]
    path = Path(destination) / f"samples_{split}"
    path.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with (path / "tokens.bin").open("wb") as handle:
        for i, record in enumerate(records):
            data = fs.cat(f"{source}/{split}/shard-{i:05d}.bin")
            if hashlib.sha256(data).hexdigest() != record["sha256"] or len(data) != record["rows"] * CONTEXT * 2:
                raise RuntimeError(f"{split} shard {i} is not the recorded shard")
            handle.write(data)
            digest.update(data)
    targets = {json.dumps(r["target_sha256"], sort_keys=True) for r in records}
    if len(targets) != 1:
        raise RuntimeError(f"{split} shards come from different teachers")
    metadata = dict(
        num_sequences=ROWS[split], context_length=CONTEXT, generated_tokens=ROWS[split] * PAYLOAD,
        input_tokens=ROWS[split] * CONTEXT, bos_id=BOS, seed=SAMPLE_SEEDS[split],
        target_sha256=records[0]["target_sha256"], sha256=digest.hexdigest(),
        sampler="Gumbel-max categorical from 48-bit device uniforms, KV cache, BOS + 15 "
                "draws, T=1, full support (experiments/true_target/sample_shards.py)",
        batch_size=BATCH, shard_rows=SHARD_ROWS, device=records[0]["device"],
        cache_check_kl=max(r["cache_check_kl"] for r in records),
        nll_minus_entropy=sum(r["nll_minus_entropy"] * r["rows"] for r in records) / ROWS[split],
        nll_minus_entropy_se=math.sqrt(sum((r["nll_minus_entropy_se"] * r["rows"]) ** 2
                                           for r in records)) / ROWS[split],
    )
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(split, metadata["sha256"], flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="gs:// prefix of the shards")
    parser.add_argument("--tasks", nargs="*", default=[])
    parser.add_argument("--assemble", help="assemble the --split shards into this directory")
    parser.add_argument("--split")
    args = parser.parse_args()
    if args.assemble:
        assemble(args.out, args.split, args.assemble)
    else:
        sample(args.out, args.tasks)


if __name__ == "__main__":
    main()
