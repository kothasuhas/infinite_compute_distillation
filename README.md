# Infinite compute distillation

The following repo accompanies the blog post [Distillation under infinite compute and data](https://kothasuhas.github.io/writing/distillation-under-infinite-compute.html). The rest of the README is an AI-generated introduction to setting up the codebase, don't hesitate to reach out to us if anything is sloppy/unclear!

How does a small language model approach a fixed target distribution as training compute grows? This repository contains the context-16 d8 distillation experiments, measured LR sweeps, and plotting code extracted from `hard_dl`.

The target is a frozen 34.6M-parameter d8 model trained on DCLM. After it is fixed, students learn from its samples or logits. Students have the same architecture as the teacher. The original teacher and evaluated student checkpoints are public on [Hugging Face](https://huggingface.co/kothasuhas/infinite_compute_distillation), together with the exact tokenizer. The original sweeps use teacher-sampled inputs; the DCLM-input logit ablation labels the original teacher-training data with teacher probabilities. Evaluation uses the same independent teacher samples for both.

## Reproduce all completed figures on a CPU

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/kothasuhas/infinite_compute_distillation.git
cd infinite_compute_distillation
uv sync --frozen
uv run --frozen python -m scripts.plot_all
```

This regenerates all **12 completed figures** in [`plots/`](plots), using the measured runs checked into [`results/`](results). It needs no CUDA, model downloads, W&B account, Hugging Face account, or local experiment cache. A Palatino/P052 font is preferred; the scripts fall back to DejaVu Serif.

Each experiment has a separate plot script:

| Experiment | Plot command | Figures |
|---|---|---|
| AdamW, batch 4096, seed 123 | `uv run python -m scripts.plot_adamw_seed123` | [scaling](plots/adamw_seed123/scaling.png), [LR](plots/adamw_seed123/lr_sweep.png) |
| AdamH, batch 4096 | `uv run python -m scripts.plot_adamh` | [scaling](plots/adamh/scaling.png), [LR](plots/adamh/lr_sweep.png) |
| AdamW, batch 1024 | `uv run python -m scripts.plot_adamw_bs1024` | [scaling](plots/adamw_bs1024/scaling.png), [LR](plots/adamw_bs1024/lr_sweep.png) |
| MuonH, batch 4096 | `uv run python -m scripts.plot_muonh` | [scaling](plots/muonh/scaling.png), [LR](plots/muonh/lr_sweep.png) |
| AdamW, batch 4096, seed 42 | `uv run python -m scripts.plot_adamw_seed42` | [scaling](plots/adamw_seed42/scaling.png), [LR](plots/adamw_seed42/lr_sweep.png) |
| AdamW logit distillation, batch 4096, seed 42 | `uv run python -m scripts.plot_adamw_logits_seed42` | [scaling](plots/adamw_logits_seed42/scaling.png), [LR](plots/adamw_logits_seed42/lr_sweep.png) |
| Start at the trained teacher | `uv run python -m scripts.plot_adamw_logits_from_teacher --allow-partial` | [partial scaling](plots/adamw_logits_from_teacher/scaling.png), [partial LR](plots/adamw_logits_from_teacher/lr_sweep.png); 12/25 cells at snapshot |

![Logit-distillation LR interpolation and held-out conditional KL](plots/adamw_logits_seed42/scaling.png)

The left panel fits local quadratics in log LR to tune sample NLL. The right panel evaluates independent test KL at that tune-selected LR, on a **linear KL axis**. Stars are interpolation estimates, not additional trained models. Boundary minima remain explicit. The dashed scaling fit has a free KL asymptote; there is no fixed entropy-floor fit or NLL scaling panel. See [methods](docs/METHODS.md) and the [experiment report](docs/EXPERIMENT_REPORT.md).

## Run training

Python 3.10–3.12 and a CUDA-capable PyTorch GPU are required. The original runs used PyTorch 2.6.0, transformers 4.52.4, FP32 weights, and BF16 autocast. A 12 GB GPU sufficed for batch 4096 split into four microbatches. Sampling 1B tokens and the complete sweeps take substantial GPU time.

Keep environments, caches, and generated data on scratch on a cluster:

```bash
export ICD_WORKDIR=/path/to/scratch/infinite_compute_distillation
export UV_PROJECT_ENVIRONMENT="$ICD_WORKDIR/.venv"
export UV_CACHE_DIR=/path/to/scratch/uv
uv sync --frozen --extra train
```

All machine-specific configuration is in [`settings.py`](settings.py), with an [environment example](.env.example). `ICD_WORKDIR` defaults to `~/.cache/infinite_compute_distillation` on ordinary workstations. W&B is disabled by default; set `ICD_WANDB=1` and your own `WANDB_ENTITY` to enable it.

1. **Fetch the original trained target** from the public [HF model repository](https://huggingface.co/kothasuhas/infinite_compute_distillation). No GitHub or HF credentials are needed. The downloader pins an immutable model revision, checks every file hash, and installs under `$ICD_WORKDIR/ckpts/true_target_ctx16_v1`.

   ```bash
   uv run --frozen --extra data python -m scripts.fetch_teacher
   ```

   This includes the original 138 MB FP32 weights, exact config, frozen-teacher manifest, and matching 4096-token tokenizer. The older release archive remains supported with `--archive /path/to/true_target_ctx16_v1.tar.gz`. Architecture, initialization proof, hashes, and provenance are checked into [`assets/`](assets). Large weights stay outside Git history.

2. **Download the exact original sample corpus** from the public [Hugging Face dataset](https://huggingface.co/datasets/kothasuhas/infinite_compute_distillation). This installs the original train/tune/test splits used in the reported experiments; it does not regenerate them. The downloader pins an immutable dataset commit and verifies all six file hashes. No HF authentication, GPU, or DCLM access is needed for downloading. The raw files use about 2.16 GB of disk space.

   ```bash
   uv run --frozen --extra data python -m scripts.fetch_data
   ```

   Default output: `$ICD_WORKDIR/data/true_target/samples_{train,tune,test}/`. To download only held-out data, use `--splits tune test`. To check an installed copy without downloading, use `--verify-only`.

   The training split contains **1,006,632,960 predicted tokens**, plus independent tune/test streams. Each row is BOS + 15 unconditional categorical draws. Files are row-major little-endian uint16 arrays with 16 columns; original metadata records their seeds, shapes, sampler, and teacher hashes. The pinned revision and exact per-file checksums are in [`assets/sample_data.json`](assets/sample_data.json).

   To generate a new corpus instead, the original native PyTorch KV-cache loop is also included:

   ```bash
   uv run --frozen --extra train python -m experiments.true_target.sample
   ```

   Sampling uses no vLLM or HF generation. Existing completed splits are reused; choose a fresh work directory when intentionally generating an independent copy. Original downloads give exact sample reproducibility across machines, while resampling can differ with GPU/software arithmetic.

3. **Run a smoke test or a full cell.** Method names are the same as in the plotting table.

   ```bash
   uv run --frozen --extra train python -m scripts.train_one \
     --method adamw_logits_seed42 --debug --lr 0.003

   uv run --frozen --extra train python -m scripts.train_one \
     --method adamw_logits_seed42 --tokens 62914560 --lr 0.003
   ```

   `--debug` uses eight updates. A normal run evaluates on the full tune split and independent held-out test set. `adamw_seed42` means the teacher's **original random seed**, while `adamw_logits_from_teacher` copies the teacher's **trained weights exactly**, with fresh optimizer state.

4. **Export your measured runs and plot them.** Use a new output directory to retain the published snapshots.

   ```bash
   uv run --frozen python -m scripts.export_results \
     --method adamw_logits_seed42 --output-dir results/my_run
   uv run --frozen python -m scripts.plot_adamw_logits_seed42 \
     --results-dir results/my_run --output-dir plots/my_run
   ```

   Plotting defaults to requiring the full sweep. `--allow-partial` explicitly labels incomplete results and never supplies missing measurements.

## Frozen random-target AdamW control

`adamw_random_target` replaces the trained target with its original seed-42 d8 standard initialization and freezes it after **zero optimizer updates**. Students use the original default AdamW sample-training recipe, batch 4096 and independent seed 123, at the same five horizons and initial LR grid. The pipeline samples a fresh 1,006,632,960-token train stream plus independent tune/test streams from this random target using the native PyTorch loop.

```bash
# Preview; add --submit after configuring your Slurm environment.
uv run --frozen --extra train python -m scripts.sweep --method adamw_random_target
```

The launcher creates `$ICD_WORKDIR/random_target_seed42_v1/` for this experiment's frozen checkpoint, data, results, and student checkpoints. Its manifest is checked in at [`assets/random_target_manifest.json`](assets/random_target_manifest.json). The exact random target is public in the [model repository](https://huggingface.co/kothasuhas/infinite_compute_distillation/tree/main/random_target/teacher). To install that exact artifact before submitting, avoiding initialization rounding differences between CPU hosts:

```bash
uv run --frozen --extra data python -m scripts.fetch_models --model random_target_teacher \
  --destination "$ICD_WORKDIR/random_target_seed42_v1/ckpts/true_target_ctx16_v1"
```

Sampling gates an eight-update student GPU check; the sweep starts after both pass. Upstream failures can retry twice and sampling resumes at completed shards. The shared baseline finalizer handles incomplete student cells and boundary LR expansion. It writes the portable bundle `results/adamw_random_target.json` and central plots under `plots/adamw_random_target/`. LR selection uses random-target tune samples, and the plotted KL is evaluated against the frozen random target on its independent test prefixes. The trained-target figures and results keep their existing names.

```bash
# After results have been produced:
uv run --frozen python -m scripts.plot_adamw_random_target
```

## DCLM-input logit distillation

`adamw_logits_dclm_seed42` changes the training prefixes from teacher samples to the exact original DCLM teacher-training set. The frozen teacher supplies full-vocabulary probability targets at every position; DCLM hard labels are unused. Architecture, seed 42, AdamW, batch 4096, five horizons, LR grid/expansions, and LR interpolation match `adamw_logits_seed42`.

```bash
uv run --frozen --extra data python -m scripts.fetch_teacher
uv run --frozen --extra data python -m scripts.fetch_data --dataset dclm --splits train
uv run --frozen --extra data python -m scripts.fetch_data --splits tune test
# Preview the 25 cells; add --submit after configuring your Slurm environment.
uv run --frozen --extra train python -m scripts.sweep --method adamw_logits_dclm_seed42
```

The longest horizon presents 1,006,632,960 training tokens by cycling the original 614,400,000-token DCLM set from row zero. Its x-axis counts token presentations; unique-token and repeated-row counts are recorded separately. Shorter horizons use contiguous prefixes without repetition. Tune selection and independent test KL use exactly the same teacher-sample splits as the original sweep. KL is the same full-vocabulary `KL(teacher || student)` averaged over held-out teacher prefixes, on a linear vertical axis.

The pipeline gates training on an eight-update GPU check, retries incomplete cells, expands boundary LR minima at most twice, and automatically exports results and generates `plots/adamw_logits_dclm_seed42/{scaling,lr_sweep}.png`. These are pending experiments and are excluded from `plot_all` until a completed result bundle is available. To regenerate the completed plots:

```bash
uv run --frozen --extra train python -m scripts.export_results --method adamw_logits_dclm_seed42
uv run --frozen python -m scripts.plot_adamw_logits_dclm_seed42
```

## Whitened logit MSE ablations

Three methods use the original trained target, the exact teacher-sampled train/tune/test arrays,
seed-42 students, AdamW, batch 4096 (four microbatches), and the existing five horizons and LR grid:

| Method | Training objective |
|---|---|
| `adamw_wmse_scheduled_seed42` | KL + λ(t) × whitened MSE; λ=4 through 50%, linear decay to 0 at 80%, then KL only |
| `adamw_wmse_only_seed42` | Whitened MSE alone with constant multiplier 1; no KL training term |
| `adamw_wmse_fixed_seed42` | KL + 4 × whitened MSE throughout training |

The coefficient ablation keeps the baseline cosine **optimizer LR** schedule. Whitening uses the
FP64 second moment of centered teacher logits on all 61,440 positions in the first effective
4096-sequence batch, retaining the top 511 eigenvectors. Inverse-eigenvalue weights are rescaled
to preserve their eigenvalue-weighted total; the complement uses their geometric mean. The
identical frozen basis is cached across all cells with teacher, data, source, and first-batch hashes.
It never uses held-out data. Loss projections run in FP32, and the teacher stays frozen.

```bash
# Preview all 75 cells; add --submit for the jag/sc-loprio GPU gate and sweep.
uv run --frozen --extra train python -m experiments.true_target.launch_whitened_mse

# Individual cell (fetch the original teacher and sample data first).
uv run --frozen --extra train python -m scripts.train_one \
  --method adamw_wmse_scheduled_seed42 --tokens 62914560 --lr 0.001

# Regenerate the three combined LR/KL figures and the comparison to KL only.
uv run --frozen python -m scripts.plot_whitened_mse
```

All three methods select LRs using the same independent tune sample NLL, then evaluate the same
full-vocabulary conditional KL on held-out teacher-sample prefixes. The left panels retain local
quadratics in log LR; right panels and the comparison use linear KL axes. Standalone LR figures
are omitted for these methods. Interpolated optima are estimates, not additional trained models.
The launcher uses `jag-standard,sc-loprio` with no array concurrency cap, checks all three objectives
on a real GPU before release, retries incomplete cells, and expands boundary LR optima at most twice.
To apply this queue policy to an existing sweep while preserving running cells, use
`python -m experiments.true_target.launch_whitened_mse --update-queue --submit`.
A CPU monitor records progress and refreshes partial figures; the finalizer exports portable
result bundles and plots under the central `results/` and `plots/` directories.

## Whitened logit cross entropy

`adamw_wce_seed42` uses one objective throughout training:
`H(softmax(A centered_teacher_logits), softmax(A centered_student_logits))`, where
`A` is the symmetric square root of the existing whitened-MSE metric. The retained
directions scale by `sqrt(w_k)` and the complement by `sqrt(w_perp)`. This produces
full 4096-dimensional logits. There is no additional KL or MSE term or auxiliary
coefficient schedule; the optimizer uses the original AdamW cosine LR schedule.

The exact cached first-batch basis, teacher-sampled data, batch 4096, seed 42, five
horizons, LR grid, and boundary-expansion procedure match the MSE study. LR selection
still uses ordinary teacher-sample tune NLL, and evaluation uses ordinary conditional
KL to the original teacher on the original held-out teacher prefixes.

```bash
# One objective x five horizons x five LRs. Add --submit to launch.
uv run --frozen --extra train python -m experiments.true_target.launch_whitened_ce

uv run --frozen --extra train python -m scripts.train_one \
  --method adamw_wce_seed42 --tokens 62914560 --lr 0.001

# Combined LR-quadratic / ordinary-KL figure, after evaluated results exist.
uv run --frozen python -m scripts.plot_whitened_ce
```

The launcher uses `jag-standard,sc-loprio` without a concurrency cap and inherits
the MSE sweep's recorded failed-node exclusions. A GPU check gates the 25 initial
cells; CPU jobs monitor progress, retry incomplete cells, expand boundary optima,
and export results plus `plots/adamw_wce_seed42/scaling.png` automatically.

## Student model size scaling

The sample-training AdamW baseline also supports **d6, d7, d9, d10, d11, and d12**,
with the existing d8 results as the reference. The teacher remains the exact original
trained **d8** checkpoint; all sizes use the same teacher-sampled train/tune/test arrays.
There are no teacher-logit training targets. The original architecture recipe scales
depth and width together: depth `d`, width `64*d`, MLP width `224*d`, `d` attention/KV
heads, head dimension 64, untied embeddings, and no QK normalization. Token IDs, RoPE,
context 16, and every other architecture choice come from the pinned teacher config.

Each new size uses student seed 123, default AdamW, batch 4096 in four microbatches,
the original five token horizons (62.9M through 1.007B), and peak LRs
`0.0003, 0.001, 0.003, 0.006, 0.01`. This gives 150 initial cells. Boundary LR optima
expand at most twice using the original procedure. Tune NLL selects the LR; plots
show the same conditional KL to the frozen d8 teacher on independent test prefixes.

```bash
# Fetch the existing teacher and samples as above, then preview the full grid.
# Add --submit to queue the GPU gate, dependent sweep, monitor, and finalizer.
uv run --frozen --extra train python -m experiments.model_sizes.launch

# One GPU cell, with exactly the baseline recipe except model size.
uv run --frozen --extra train python -m scripts.train_one \
  --method adamw_d12_seed123 --tokens 62914560 --lr 0.003

# Export available cells and update figures on CPU, without resubmitting jobs.
uv run --frozen --extra train python -m experiments.model_sizes.launch --analyze

# Recreate the saved per-size LR/KL figures and combined KL plot without GPUs.
uv run --frozen python -m scripts.plot_model_sizes --allow-partial
```

The Slurm sweep is uncapped on `jag-standard,sc-loprio`, with longest estimated work
first and 72-hour cell limits. Use GPUs with at least **24GB** to retain the original
1024-sequence microbatches for the largest models. On Stanford, the launcher records
node-feature exclusions for smaller-memory GPUs and Blackwell devices unsupported
by the pinned PyTorch build; other clusters should configure equivalent exclusions.
An eight-update check of every new architecture,
including native/HF forward parity, gates all training. CPU jobs track progress,
retry incomplete cells, expand LRs, and refresh partial plots. Results and parameter
counts are saved under `results/adamw_d*_seed123.json`; each size has a combined
LR/KL figure under `plots/adamw_d*_seed123/scaling.png`, and the comparison is
`plots/model_sizes/comparison.png`. Checkpoints, pipeline receipts, and logs stay
under the configured scratch work directory. Existing d8 runs are reused.

## Download evaluated student models

The [public model repository](https://huggingface.co/kothasuhas/infinite_compute_distillation) contains the teacher at its root and every fully evaluated finite student checkpoint available at the publication snapshot. Students are organized under `students/<method>/<run>/`, including all measured LRs and horizons. Each includes its original weights/config, matching tokenizer, and measured evaluation metadata.

```bash
# List all published checkpoint IDs without downloading weights.
uv run --frozen --extra data python -m scripts.fetch_models --list

# Fetch the real tune-selected measured checkpoint at the 1B horizon.
uv run --frozen --extra data python -m scripts.fetch_models \
  --best-method adamw_logits_seed42 --tokens 1006632960

# Fetch any specific checkpoint from the list.
uv run --frozen --extra data python -m scripts.fetch_models \
  --model adamw_logits_seed42/d8-t1006632960-lr0.006-seed42
```

Students install under `$ICD_WORKDIR/ckpts/published_students/<method>/<run>/`. The index in [`assets/models.json`](assets/models.json) pins the HF revision, every file hash, all checkpoint IDs/metrics, and the tune-selected best **measured** model per horizon. Interpolated LR vertices are estimates rather than additional trained checkpoints. Pending and divergent runs are excluded; active sweep coverage is recorded explicitly in the index.

The files are also standard transformers models:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
repo = "kothasuhas/infinite_compute_distillation"
teacher = AutoModelForCausalLM.from_pretrained(repo)
tokenizer = AutoTokenizer.from_pretrained(repo)
# Pass subfolder="students/<method>/<run>" to both loaders for any student.
```

The tokenizer retains the original SentencePiece model and an equivalent fast representation, checked against the original normalizer, whitespace handling, Unicode, and literal special-token strings. Research sampling still uses the native PyTorch for-loop; downloading/loading models does not change that path.

To publish newly evaluated runs to your own model repo, the auditable publisher is dry-run by default. Use `uv run --frozen --extra train python -m scripts.publish_models --repo-id YOUR_NAMESPACE/REPO --workdir /path/to/artifacts --submit --public`. It scans only evaluated finite cells and never modifies their weights.

## Slurm sweeps

Local training works without Slurm. To submit on your own cluster, set `ICD_SLURM_ACCOUNT`, `ICD_SLURM_PARTITIONS`, and `ICD_SLURM_CPU_PARTITION` (and optionally `ICD_SLURM_CPU_ACCOUNT` / `ICD_SLURM_EXCLUDE`). No other user's account, paths, or node exclusions are inherited.

```bash
# Print the exact 25-cell grid; submit nothing.
uv run --frozen --extra train python -m scripts.sweep --method adamw_logits_seed42

# Submit a GPU check, a dependent sweep (at most 8 concurrent), and finalization.
uv run --frozen --extra train python -m scripts.sweep --method adamw_logits_seed42 --submit
```

The launchers preserve readable function calls and generated `.py` / `.sbatch` files under `$ICD_WORKDIR/scripts`. Finalizers evaluate results, retry incomplete cells, expand boundary LR grids for at most two rounds, and save analysis. Follow-up runs retain final weights; an interrupted follow-up cell restarts from its initialization. Long-horizon cells launch first. Inspect saved `pipeline.json`, histories, and Slurm logs under your work directory. Finished sweep results can then be exported with the command above.

## Rebuild the DCLM teacher (optional)

The exact prepared context-16 DCLM train and validation arrays used by the original teacher are public in the [same HF dataset](https://huggingface.co/datasets/kothasuhas/infinite_compute_distillation/tree/main). They contain **614,400,000 training payload tokens** and **983,040 validation payload tokens**, using about **1.31 GB**. Their binary hashes match those recorded in the frozen teacher manifest. The original row order, BOS packing, and token IDs are preserved.

Use a fresh work directory without an installed frozen teacher, then:

```bash
uv run --frozen --extra data python -m scripts.fetch_data --dataset dclm
uv run --frozen --extra train python -m scripts.train_one --method teacher --lr 0.003
```

This downloads the original `dclm_train` and `dclm_validation` arrays directly into the training layout. It needs no access to the larger source corpus or authentication. [`assets/dclm_data.json`](assets/dclm_data.json) pins the immutable HF revision and all file hashes. Source/packing provenance is retained; local source-cache paths are reduced to portable filenames in the released metadata.

To repack from the larger original 1024-token source instead, configure `ICD_DCLM_ARROW_DIR` or `ICD_DCLM_DATASET` and run `uv run --frozen --extra train python -m experiments.true_target.data`. The preparation removes each source BOS, concatenates disjoint payloads, and packs BOS + 15 tokens without repetition. It can read local Arrow files or stream the needed source prefix from HF. Existing prepared splits are reused.

The recipe trains 10,000 updates, batch 4096, seed 42, on 614,400,000 DCLM payload tokens. The trained teacher is frozen only after its validation check passes. Use a fresh `ICD_WORKDIR` for a new target: existing frozen targets are immutable and are never replaced. A newly trained target may differ numerically across GPU/software versions; use the release checkpoint for comparisons to the published plots.

## Tests and layout

```bash
uv run --frozen python -m unittest discover -s tests
uv run --frozen --extra train python -m unittest discover -s experiments/true_target -p 'test_*.py'
```

The core tests cover AdamH and MuonH updates/routing, native/HF logits, exact teacher copying, fresh optimizer state, seed matching, and LR interpolation. The real-checkpoint test is skipped until the optional teacher artifact is installed.

- `experiments/true_target/`: DCLM packing, native sampling, training objectives, optimizers, evaluation, and auditable sweep launchers.
- Root training modules: only the small set of shared training/model dependencies needed by these experiments.
- `scripts/`: one plot script per experiment, full-figure regeneration, one-cell training, sweeps, teacher installation, result export.
- `plotting/`: CPU-only figure code, separate from training and cluster services.
- `results/`: measured cell metrics and reference interpolation/fits; no model weights.
- `plots/`: central PNG collection.
- `assets/`: exact d8 configuration, target/data hashes, pinned dataset revision, initialization proof, and extraction provenance.

AdamH is copied from DL Alchemy Assignment 2 with its pinned source hash. MuonH retains the original PyTorch updates and parameter routing. See [third-party notices](THIRD_PARTY.md). This repository starts with a fresh Git history containing only this distillation project.

## Validation of this standalone extraction

Validated with both a fresh CPU-only `uv sync --frozen` environment and a fresh `--extra train` environment: all 12 completed figures regenerated, the six sweeps recovered their saved LR vertices/KL values and fitted asymptotes, 13 portability/reproduction/download/tokenizer tests passed, and all 15 core CPU tests passed with the anonymously downloaded public teacher artifact installed. Native/HF full-prefix FP32 logits matched exactly on CPU. A separate Slurm GPU smoke job completed from this checkout: exact copying of all 75 teacher tensors, native/native held-out control KL 0, eight logit-distillation updates, 32 training teacher forwards, and a frozen teacher. All seven sweep entry points were dry-run without submitting production jobs.

The exact teacher-sample train/tune/test arrays and prepared DCLM teacher-training/validation arrays are public on Hugging Face. The original student sweeps use teacher samples; the DCLM-input ablation and rebuilding the teacher use the DCLM arrays. Both downloads pin revisions and verify all hashes.

The public model snapshot contains the original teacher and 170 evaluated students. All 1,197 model/tokenizer/metadata files were verified against public HF file hashes. Anonymous teacher and student downloads succeeded, both loaded with standard transformers classes, and the downloaded student's FP32 logits matched the native decoder exactly on CPU.
