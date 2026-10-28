# Experiment specification

## Fixed target and data

The Llama d8 target has 8 layers, width 512, MLP width 1792, 8 attention heads, head dimension 64, vocabulary 4096, untied input/output embeddings, and no QK normalization. The exact RoPE/RMSNorm configuration is in `assets/d8_config.json`. Weight count: 34,611,712. Weights are FP32; matrix multiplications use BF16 autocast.

The original teacher used seed 42 and 10,000 AdamW updates at peak LR 0.003, batch 4096, betas (0.9, 0.95), masked weight decay 0.1, clipping 1, and cosine decay after 1% warmup. Every row contains BOS plus 15 payload tokens. DCLM packing consumes disjoint source payloads; teacher training used 614,400,000 payload tokens (655,360,000 input tokens including BOS). Its DCLM validation NLL was 3.887239, versus 8.816998 before training.

Teacher weights SHA256: `1337eaec061a873932eaa6de968aa113f221334dd6c3de56d6f09006f06387fe`.

For the original sweeps, all student data comes from the frozen target. Unconditional generation starts every row at BOS=1 and takes exactly 15 categorical draws. EOS=2 is an ordinary draw; no filtering, prompting, early stopping, or temperature adjustment is applied. Generation uses the native PyTorch decoder and a KV-cache loop, with independent RNG seeds for train/tune/test. There is no vLLM or HF generation. The DCLM-input ablation described below replaces only the training prefixes.

## Sweeps

| Method | Seed | Batch | Objective | Initialization |
|---|---:|---:|---|---|
| AdamW baseline | 123 | 4096 | Sample NLL | Random |
| AdamH | 123 | 4096 | Sample NLL | Random |
| AdamW quarter batch | 123 | 1024 | Sample NLL | Random |
| MuonH | 123 | 4096 | Sample NLL | Random |
| AdamW matched seed | 42 | 4096 | Sample NLL | Teacher's original random-seed recipe |
| AdamW logits | 42 | 4096 | Full teacher cross-entropy, temperature 1 | Teacher's original random-seed recipe |
| AdamW from teacher | 42 | 4096 | Full teacher cross-entropy, temperature 1 | Exact trained teacher, fresh optimizer |
| AdamW logits on DCLM | 42 | 4096 | Full teacher cross-entropy on original DCLM prefixes, temperature 1 | Teacher's original random-seed recipe |

The five payload-token horizons are 62,914,560; 125,829,120; 251,658,240; 503,316,480; and 1,006,632,960. At batch 4096 these are 1024, 2048, 4096, 8192, and 16384 updates. Quarter-batch runs use four times as many updates at each horizon. Each horizon consumes the same prefix of the teacher-sample stream.

Initial AdamW/AdamH LRs: `[0.0003, 0.001, 0.003, 0.006, 0.01]`. Quarter-batch LRs: `[0.0001, 0.0003, 0.001, 0.003, 0.006]`. MuonH LRs: `[0.001, 0.003, 0.01, 0.03, 0.1]`. Endpoint winners can trigger at most two grid expansions. AdamH's completed sweep includes expanded LRs; all measured cells are retained in the result bundles.

AdamH uses the unmodified pinned DL Alchemy Assignment 2 implementation: matrix weights use Hyperball Adam, and the other parameters use ordinary Adam at `(0.000656 / 0.00630) * matrix_lr`. MuonH uses momentum 0.95, Nesterov, and five Newton–Schulz steps for hidden matrices, AdamH for the output head, and the same auxiliary Adam LR ratio. AdamH and MuonH use no weight decay. AdamW uses masked decay 0.1. All use clipping 1 and the same warmup/cosine schedule.

## Held-out evaluation and LR interpolation

Periodic validation uses 4096 tune rows. Full tune evaluation uses 65,536 independently generated rows and is the only split that selects LR. Independent test sample NLL uses 262,144 rows. Conditional KL integrates the entire 4096-token vocabulary on the first 65,536 test prefixes, at all 15 positions:

`mean_prefix sum_v p_teacher(v | prefix) * (log p_teacher(v | prefix) - log p_student(v | prefix))`.

The teacher and student both use the native implementation for final KL. Reported measured standard errors cluster by sequence, not token. They describe held-out sampling uncertainty, not seed-to-seed training variation or interpolation uncertainty.

At each horizon, fit a quadratic to tune NLL versus log LR through the best measured LR and its immediate neighbors. Accept the vertex only for a convex fit lying strictly inside the bracket. Evaluate separate test-NLL and KL quadratics at that same tune-selected LR. A boundary/invalid fit retains its measured value and explicit selection status; there is no extrapolation beyond the observed LR bracket. Interpolated points estimate an untrained intermediate LR configuration.

The displayed scaling curve is `KL(D) = a / (D / 1e8)^beta + c`, with a freely fitted nonnegative KL asymptote `c`. It is a finite-horizon, single-seed estimate, not a measured infinite-compute limit. KL remains on a linear vertical axis. No fixed entropy-floor fit, non-KL scaling panel, or separate best-measured-LR overlay is displayed.

## Original-DCLM input ablation

`adamw_logits_dclm_seed42` uses the exact prepared `dclm_train` array whose SHA256 is recorded in the frozen teacher manifest. It keeps the same architecture, random seed 42, optimizer, batch/microbatch sizes, horizons, LR grid, boundary expansion policy, and temperature-one full-vocabulary teacher cross-entropy as `adamw_logits_seed42`. DCLM hard next-token labels are unused. The teacher is frozen and labels all 15 next-token positions on the DCLM prefixes.

The first four horizons consume contiguous prefixes of the original training set. The 1,006,632,960-token horizon cycles the 614,400,000-token set in its original row order, so it contains 614,400,000 unique payload tokens and 392,232,960 repeated token presentations. This x-axis is training-token presentations, not fresh teacher samples. No DCLM validation or test loss selects LR or enters the scaling law: the original independent teacher-sample tune and test arrays and the conditional KL formula above remain unchanged. The plotted LR interpolation and KL fit use the shared analysis code.

## Frozen random-target control

`adamw_random_target` freezes the seed-42 d8 `std` initialization before any optimizer update. Its tensor-state digest matches the recorded original teacher initialization, `5a5e1328ca1487b764f3c1578bb70a6460210ae51d0ebe2784dac616b16636b0`. The exported random weights have SHA256 `0de428f0ff15b7c9b7d224be053060699de84fa5c64286d4e1f71b3d7c679a64`; the architecture/config is identical to the trained target. The target receives no data and no training updates.

The control uses the default sample-NLL AdamW baseline, independent student seed 123, batch 4096, four microbatches, the same five horizons and LR grid/expansion procedure, and the same tune-selected LR interpolation. A new native-sampled 1.006B-token training stream and independent tune/test streams come from this random target. KL integrates the full vocabulary on its held-out test prefixes and is plotted on a linear vertical axis. Seed 123 differs from the target's seed 42; the GPU gate verifies that the initial student's KL is positive and the target remains unchanged. Artifact directories and plot/result names separate this control from the trained-target experiments.

## Exact teacher-start ablation

This ongoing ablation copies every trained teacher tensor exactly and creates a new optimizer. Its unchanged-teacher native/native control has test KL exactly zero. Positive-LR training measures drift from that starting point; it does not support fitting a recovery asymptote. The periodic 512-prefix diagnostic compares the HF student forward with the native teacher forward, so BF16 implementation rounding can produce tiny nonzero step-zero KL despite exact weights. Final test KL uses native/native execution as in the other sweeps.

The teacher-start result snapshot is explicitly partial and excluded from the default `plot_all` command. Refresh it using `scripts.export_results` as the runs finish.

## Reproducibility scope

The six completed sweeps' measured cells and reference estimates are included. Plot reproduction needs only those JSON files and the locked CPU plotting dependencies. Exact teacher weights and every fully evaluated finite student checkpoint at the publication snapshot are hosted publicly at `https://huggingface.co/kothasuhas/infinite_compute_distillation`. The code pins a revision and validates all file hashes; real tune-selected measured checkpoints are indexed separately from interpolated LR estimates. The original prepared DCLM arrays are also public: 614,400,000 training payload tokens and 983,040 validation payload tokens, with SHA256 values matching the frozen teacher manifest. Download these using `scripts.fetch_data --dataset dclm`. Original token bytes are preserved; only local source-cache paths in the released metadata are reduced to portable filenames.

The original 1B-token train stream and held-out splits are publicly hosted at `https://huggingface.co/datasets/kothasuhas/infinite_compute_distillation`. Use `scripts.fetch_data` to install the exact original arrays from a pinned revision. Large token arrays and student checkpoints are not checked into Git. Regeneration with the supplied sampler remains optional. GPU kernels, BF16 arithmetic, and CPU initialization SIMD rounding can cause numerical differences between machines. Same-seed initialization checks record their per-tensor tolerances rather than claiming all hosts produce identical bits.
