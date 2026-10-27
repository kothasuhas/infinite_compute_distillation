> Historical experiment report. For the portable setup and current script names, see the root README. The teacher-start sweep remains ongoing; its bundled snapshot contains 12 evaluated cells.

# Fixed d8 true-target experiments

## Experimental setup

All student validation and scaling metrics below are measured on held-out samples
from the frozen true target. DCLM is used only to train and assess the original
target; it is never used for student validation, LR selection, or scaling fits.

Standalone project: `infinite_compute_distillation`. This report records the original experiment execution. Source working-tree snapshot: `ab2b810`.
Model: d8, 8 layers, width 512, MLP width 1792, 8 attention heads, head width 64,
4096 vocabulary, untied embeddings, standard initialization, no QK norm (the actual trainer default).
AdamW, beta=(0.9,0.95), masked weight decay 0.1, clipping 1, 1% warmup, cosine schedule,
FP32 weights with BF16 autocast, batch 4096 x 16 = 65,536 input tokens/update.
Four microbatches of 1024 sequences preserve that effective batch.

The target trains once for 10,000 updates on 655,360,000 input tokens, containing
614,400,000 unique DCLM payload tokens. Source BOS tokens are removed before packing
15 fresh payload tokens plus BOS per row. Train and validation use separate original splits.
The target is accepted only if completed, finite, below 6.5 nats/token and at least 0.5
nats/token better than its random initialization. It is frozen under `$ICD_WORKDIR/ckpts/true_target_ctx16_v1` with
read-only weights and SHA256 provenance; all downstream stages verify the hashes.

Sampling uses the native PyTorch decoder, a Python loop, KV caching, full categorical
sampling at temperature 1, and independent BOS starts. There is no vLLM or Hugging Face
generation. EOS neither truncates nor restarts sequences. The train corpus contains
1,006,632,960 generated tokens (1,073,741,824 input tokens including BOS), all fresh draws.
Training, tune, and test RNG streams are independent. Native FP32 inference is verified
against training-model logits and incremental decoding. The BF16 inference convention
matches training compute precision; matrix-shape rounding can differ between full and cached passes.

Students match the target architecture exactly, start from scratch with seed 123 (target seed 42),
and train once on nested prefixes of the target corpus. Original DCLM data is not used
after the target is fixed. Five horizons in generated tokens: [62914560, 125829120, 251658240, 503316480, 1006632960].
LR grid: [0.0003, 0.001, 0.003, 0.006, 0.01]. During student training, `target_sample_val_loss` tracks
the first 4,096 held-out tune sequences (61,440 generated tokens), with about 30
evaluations per run. Final validation and LR selection use all 65,536 independent
tune sequences (983,040 generated tokens).
For the revised scaling analysis, select the LR by a local quadratic interpolation of
tune NLL in log LR, then estimate test metrics at that same LR using the same three runs.
The original measured winners are retained for comparison; no new models are trained.
Final test NLL uses 262,144 other sequences, and conditional KL integrates the complete
4096-token vocabulary on the first 65,536 test sequences. Conditional KL reduces the
noise of subtracting two sampled NLLs. Standard errors cluster by sequence.

## Hypotheses and decision rules

H1: LR-tuned student population loss decreases toward target entropy as fresh sampled
tokens increase. The operational test is held-out loss and conditional KL at five horizons.
Nondecreasing optimized loss or persistent KL after adding tokens weakens this hypothesis.

H2: A finite-horizon power law approximates excess loss. Fit both free asymptote and the
realizable target-entropy floor. Strong residual curvature, unstable fitted floors, or boundary
LR optima weaken an asymptotic claim. Boundary optima require expanding the LR grid.

## Reproduction

Run `python -m experiments.true_target.launch --stage STAGE --submit` for
`prepare`, `debug`, `target`, `samples`, `sweep`, and `analyze` in that order.
Without `--submit`, exact calls are printed. Submission records and per-run JSON/history
are in `$ICD_WORKDIR/cache/true_target`; Slurm scripts are persisted under `temp_scripts/slurm`.
To regenerate the interpolated analysis directly without submitting jobs, run
`python -m experiments.true_target.analyze`.

## Frozen target

DCLM validation NLL: 8.816998 at initialization, 3.887239 after training. Weights SHA256: `1337eaec061a873932eaa6de968aa113f221334dd6c3de56d6f09006f06387fe`. Canonical provenance is saved in `TARGET.json`.

## Results

| Target tokens | Best measured LR | Measured test NLL | Estimated LR | Estimated tune NLL | Estimated test NLL | Estimated conditional KL |
|---:|---:|---:|---:|---:|---:|---:|
| 62,914,560 | 0.001 | 4.259533 | 0.00161507 | 4.250731 | 4.247254 | 0.328816 |
| 125,829,120 | 0.003 | 4.140780 | 0.00182218 | 4.116308 | 4.112105 | 0.193418 |
| 251,658,240 | 0.003 | 4.067553 | 0.00186700 | 4.053009 | 4.048512 | 0.129561 |
| 503,316,480 | 0.003 | 4.027129 | 0.00190548 | 4.022549 | 4.018234 | 0.099326 |
| 1,006,632,960 | 0.003 | 4.003819 | 0.00188702 | 4.002915 | 3.998548 | 0.079395 |

Completed 25 cells (25 finite). Boundary LR optima: none.

### LR interpolation

At each horizon, fit a quadratic in natural log learning rate through the best measured tune NLL and its two adjacent LRs. Use the convex quadratic's vertex only when it lies inside that measured bracket; otherwise retain the measured winner. All 5 of 5 horizons have valid interior estimates. Fit separate test-NLL and conditional-KL quadratics through the same three runs, and evaluate them at the LR selected by tune NLL. Test data never select the LR. These are estimates for untrained LRs, not additional training runs or guaranteed global minima. No LR extrapolation is used. Local quadratic coefficients, brackets, source runs, measured winners, and both versions of the scaling fits are saved in `analysis.json` in the results cache.

The scaling plot fits the interpolated test estimates (red stars), and faint points show all trained LRs. Interpolated stars have no error bars because the measured sampling errors do not quantify interpolation bias, training-seed variation, or shared-test covariance. The left panel shows tune loss versus LR, with dashed local quadratics and red estimated minima, beside the conditional-KL scaling panel. KL uses a linear vertical axis, and only the free-asymptote fit is displayed. A separate LR plot is also saved.

![Scaling](../plots/adamw_seed123/scaling.png)

![LR sweeps](../plots/adamw_seed123/lr_sweep.png)

## Asymptotic estimates

Fit $L(D)=L_\infty+A(D/10^8)^{-\beta}$ to the five interpolated estimates. The true-target entropy estimate is 3.919460 nats/token. Identical architectures make this an attainable population-loss floor in principle. The empirical free-floor fit is a finite-horizon extrapolation, not proof of an optimization floor.

The default recipe retains AdamW weight decay 0.1. A positive excess-loss asymptote could therefore reflect regularization or optimization bias as well as an inaccurate extrapolation. Target entropy is a representational lower bound; matching architecture alone does not guarantee that this fixed optimizer/weight-decay recipe reaches it as the horizon grows.

- nll_free: asymptote=3.985375, exponent=1.0312, RMSE=0.001426. Leaving one horizon out gives asymptotes in [3.979972, 3.991361].
- nll_entropy_floor: asymptote=3.919460, exponent=0.5966, RMSE=0.013323. Leaving one horizon out gives asymptotes in [3.919460, 3.919460].
- kl_free: asymptote=0.066171, exponent=1.0297, RMSE=0.001469. Leaving one horizon out gives asymptotes in [0.060728, 0.072350].
- kl_zero_floor: asymptote=0.000000, exponent=0.5957, RMSE=0.013346. Leaving one horizon out gives asymptotes in [0.000000, 0.000000].

The measured-grid free NLL asymptote was 3.968839; after LR interpolation it is 3.985375. Lower finite-horizon estimates need not imply a lower extrapolated asymptote: the interpolation changes the fitted curvature, especially at the shortest horizons. This comparison is a method-sensitivity check, not a confidence interval.

## Hypothesis verdicts

H1: Supported over the measured range: interpolated conditional KL changes from 0.328816 to 0.079395 nats/token. This does not establish the infinite-horizon limit.

H2: The fitted curves and leave-one-horizon sensitivity quantify a provisional scaling-law approximation. An additional longer horizon or independent seed is needed to validate an extrapolated free asymptote.

Five horizons span only a factor of 16. Fits are sensitive to horizon range, LR coverage, schedule, local interpolation assumptions, and single-seed variation. Estimated optimal LRs have not been trained; rerunning them would test interpolation accuracy. Selected LRs use tune NLL; test points and conditional KL never select the LR. The target and students use distinct initialization seeds.

## AdamH follow-up

Uses the unmodified [Assignment 2 Hyperball implementation](https://github.com/deep-learning-alchemy/assignments/blob/069e18c52c93a0c6626b00f1c79de070ba30275f/experiments/a2/hyperball.py), SHA256 `3e959f40e30de794ef2352a955cf1bf9b5c8361bb88d9839591fdd821239e35d`. Linear weights use norm-preserving Hyperball updates; embeddings, norm parameters, and biases use ordinary Adam at 0.000656/0.00630 times the listed LR. Both groups share the cosine multiplier, with 1% warmup. Weight decay is zero, as specified by the assignment. The frozen true target, all train/tune/test samples, horizons, initial LR grid, student seed, architecture, batch, clipping, and evaluation/interpolation procedure match AdamW. Results and checkpoints are separate from AdamW; original DCLM data is not used.

| Target tokens | Best measured LR | Measured test NLL | Estimated LR | Estimated tune NLL | Estimated test NLL | Estimated conditional KL |
|---:|---:|---:|---:|---:|---:|---:|
| 62,914,560 | 0.01 | 4.227089 | 0.00990422 | 4.230467 | 4.227079 | 0.308446 |
| 125,829,120 | 0.015 | 4.125725 | 0.01231413 | 4.126566 | 4.122905 | 0.203977 |
| 251,658,240 | 0.015 | 4.059949 | 0.01239602 | 4.062974 | 4.058789 | 0.139756 |
| 503,316,480 | 0.01 | 4.024429 | 0.01085805 | 4.028790 | 4.024378 | 0.105403 |
| 1,006,632,960 | 0.01 | 4.004003 | 0.00814989 | 4.007737 | 4.003621 | 0.084355 |

Completed 32 cells; boundary LR optima: none.

![AdamH scaling and LR interpolation](../plots/adamh/scaling.png)

- kl_free: asymptote=0.054736, exponent=0.7779, RMSE=0.000816.
- nll_free: asymptote=3.974018, exponent=0.7783, RMSE=0.000827.

These are finite-horizon, single-seed estimates at interpolated LRs. Hyperball additionally constrains matrix norms to their student initialization values, so shared architecture alone does not guarantee exact recovery of the target.

## AdamW quarter-batch follow-up

AdamW uses batch 1024 (one microbatch of 1024), 16,384 input tokens and 15,360 generated training tokens per update. The LR grid shifts one cell lower to [0.0001, 0.0003, 0.001, 0.003, 0.006]. The same five token horizons use four times as many updates as the batch-4096 baseline. The target, train/tune/test samples and their order, architecture, seed 123, AdamW betas, masked weight decay 0.1, clipping 1, and cosine schedule with 1% warmup match the baseline. All GPU experiments run on jag only. Final models are retained without intermediate optimizer snapshots.

| Target tokens | Best measured LR | Measured test NLL | Estimated LR | Estimated tune NLL | Estimated test NLL | Estimated conditional KL |
|---:|---:|---:|---:|---:|---:|---:|
| 62,914,560 | 0.001 | 4.192451 | 0.00119830 | 4.193995 | 4.190861 | 0.272329 |
| 125,829,120 | 0.001 | 4.113663 | 0.00115469 | 4.116519 | 4.112911 | 0.193876 |
| 251,658,240 | 0.001 | 4.059618 | 0.00112725 | 4.063972 | 4.059309 | 0.140352 |
| 503,316,480 | 0.001 | 4.026166 | 0.00122140 | 4.029934 | 4.025786 | 0.106794 |
| 1,006,632,960 | 0.001 | 4.006146 | 0.00107958 | 4.009933 | 4.006126 | 0.086867 |

Completed 25 cells; boundary LR optima: none.

![Quarter-batch AdamW scaling and LR interpolation](../plots/adamw_bs1024/scaling.png)

- kl_free: asymptote=0.046767, exponent=0.6304, RMSE=0.000814.
- nll_free: asymptote=3.965906, exponent=0.6294, RMSE=0.000922.

Local quadratic LR fits select the optimum using held-out tune samples. Test metrics are interpolated at that LR. The right panel shows conditional KL on a linear vertical axis. The free asymptote is a finite-horizon extrapolation from one seed.

## MuonH follow-up

Uses the repository's pinned PyTorch MuonH implementation: momentum 0.95, Nesterov, five Newton–Schulz steps for hidden linear weights, and Hyperball projection to preserve matrix norms. The output head uses AdamH at the listed LR; embeddings, norms, and biases use ordinary Adam at 0.000656/0.00630 times that LR. Weight decay is zero. Implementation fingerprint: `39ab8101e901015b5bccb55c65fe8b55af3be5f822e005280343ee85dd3b556a`. The initial LR grid is [0.001, 0.003, 0.01, 0.03, 0.1]; batch 4096, all five horizons, data order, seed, architecture, target, tune/test samples, clipping, and cosine schedule match the original comparison. GPU jobs use jag-standard, miso, and miso-lo under the MISO account, with no node exclusions.

| Target tokens | Best measured LR | Measured test NLL | Estimated LR | Estimated tune NLL | Estimated test NLL | Estimated conditional KL |
|---:|---:|---:|---:|---:|---:|---:|
| 62,914,560 | 0.03 | 4.166448 | 0.02154007 | 4.166460 | 4.162818 | 0.243996 |
| 125,829,120 | 0.01 | 4.100090 | 0.01632764 | 4.096562 | 4.092607 | 0.173376 |
| 251,658,240 | 0.01 | 4.049663 | 0.01310529 | 4.051891 | 4.048103 | 0.128967 |
| 503,316,480 | 0.01 | 4.019785 | 0.01032436 | 4.023161 | 4.019778 | 0.100678 |
| 1,006,632,960 | 0.01 | 4.001455 | 0.00811740 | 4.004714 | 4.001038 | 0.081933 |

Completed 25 cells; boundary LR optima: none.

![MuonH scaling and LR interpolation](../plots/muonh/scaling.png)

- kl_free: asymptote=0.050255, exponent=0.6503, RMSE=0.000226.
- nll_free: asymptote=3.968882, exponent=0.6458, RMSE=0.000176.

These are finite-horizon, single-seed interpolation estimates. Fixed matrix norms can constrain target recovery despite the shared architecture.

## AdamW teacher-initialization follow-up

Students start from seed 42, matching the teacher's original seed. Every run checks its initial weights against the original seed-42 teacher recipe on its own worker. Bitwise matches are recorded; SIMD rounding differences must pass per-tensor FP32 tolerances (rtol 2e-6, atol 2e-8), with measured differences retained. The separate audit-host replay has SHA256 `5a5e1328ca1487b764f3c1578bb70a6460210ae51d0ebe2784dac616b16636b0`; CPU arithmetic can change bit patterns across hosts. The initializer sources are unchanged from the teacher snapshot, and every GPU run checks its initial weights. Batch 4096, LR grid [0.0003, 0.001, 0.003, 0.006, 0.01], the five horizons, AdamW settings, frozen teacher, sample datasets and ordering, held-out evaluation, and LR interpolation match the original AdamW sweep. GPU jobs use jag-standard, miso, and miso-lo under the MISO account, with no node exclusions.

| Target tokens | Best measured LR | Measured test NLL | Estimated LR | Estimated tune NLL | Estimated test NLL | Estimated conditional KL |
|---:|---:|---:|---:|---:|---:|---:|
| 62,914,560 | 0.001 | 4.255444 | 0.00154617 | 4.248202 | 4.244493 | 0.326016 |
| 125,829,120 | 0.003 | 4.139313 | 0.00180884 | 4.111111 | 4.107512 | 0.188564 |
| 251,658,240 | 0.003 | 4.065357 | 0.00186379 | 4.051773 | 4.047770 | 0.128717 |
| 503,316,480 | 0.003 | 4.025267 | 0.00188140 | 4.019144 | 4.015429 | 0.096218 |
| 1,006,632,960 | 0.003 | 4.001996 | 0.00187509 | 4.000162 | 3.996530 | 0.077310 |

Completed 25 cells; boundary LR optima: none.

![Seed-42 AdamW scaling and LR interpolation](../plots/adamw_seed42/scaling.png)

- kl_free: asymptote=0.065079, exponent=1.0458, RMSE=0.002028.
- nll_free: asymptote=3.984320, exponent=1.0453, RMSE=0.002011.

Local quadratics select LR on tune samples; test metrics use that same LR. KL uses a linear vertical axis. Free asymptotes remain finite-horizon, single-seed extrapolations.

## AdamW logit-distillation follow-up

Students start from seed 42, matching the teacher's original seed. Every run checks its initial weights against the original seed-42 teacher recipe on its own worker. Bitwise matches are recorded; SIMD rounding differences must pass per-tensor FP32 tolerances (rtol 2e-6, atol 2e-8), with measured differences retained. The separate audit-host replay has SHA256 `5a5e1328ca1487b764f3c1578bb70a6460210ae51d0ebe2784dac616b16636b0`; CPU arithmetic can change bit patterns across hosts. The initializer sources are unchanged from the teacher snapshot, and every GPU run checks its initial weights. Batch 4096, LR grid [0.0003, 0.001, 0.003, 0.006, 0.01], the five horizons, AdamW settings, frozen teacher, sample datasets and ordering, held-out evaluation, and LR interpolation match the original AdamW sweep. GPU jobs use jag-standard, miso, and miso-lo under the MISO account, with no node exclusions.

Training minimizes full-vocabulary teacher-to-student cross-entropy at temperature 1 on the existing teacher-sampled prefixes, averaging all 15 next-token positions. The native PyTorch teacher runs online, stays frozen, and is excluded from the optimizer. There is no hard-label training term. Tune sample NLL still selects LR, and the independent test NLL and conditional-KL evaluation match the hard-label experiments. Horizons count sampled continuation positions, not vocabulary entries.

| Target tokens | Best measured LR | Measured test NLL | Estimated LR | Estimated tune NLL | Estimated test NLL | Estimated conditional KL |
|---:|---:|---:|---:|---:|---:|---:|
| 62,914,560 | 0.003 | 4.074074 | 0.00190839 | 4.048884 | 4.045053 | 0.125978 |
| 125,829,120 | 0.003 | 4.008372 | 0.00210557 | 4.004801 | 4.001407 | 0.082075 |
| 251,658,240 | 0.003 | 3.983764 | 0.00259423 | 3.987060 | 3.983437 | 0.064100 |
| 503,316,480 | 0.003 | 3.970874 | 0.00369702 | 3.974005 | 3.970611 | 0.051275 |
| 1,006,632,960 | 0.006 | 3.962973 | 0.00425902 | 3.963733 | 3.960074 | 0.040768 |

Completed 25 cells; boundary LR optima: none.

![Seed-42 AdamW scaling and LR interpolation](../plots/adamw_logits_seed42/scaling.png)

- kl_free: asymptote=0.033984, exponent=0.8504, RMSE=0.001869.
- nll_free: asymptote=3.953142, exponent=0.8445, RMSE=0.001858.

Local quadratics select LR on tune samples; test metrics use that same LR. KL uses a linear vertical axis. Free asymptotes remain finite-horizon, single-seed extrapolations.

## AdamW logit distillation from the trained teacher

Submitted 2026-10-27. This ablation initializes every student with all 75 tensors from the **trained frozen true target**, copied exactly, and creates a fresh AdamW optimizer. This differs from the preceding seed-42 sweeps, which replay the teacher's original random initialization. Teacher weights SHA256: `1337eaec061a873932eaa6de968aa113f221334dd6c3de56d6f09006f06387fe`.

The comparison uses the preceding logit-distillation objective: full-vocabulary teacher cross-entropy at temperature 1 on the same teacher-sampled prefixes, batch 4096, four microbatches, AdamW weight decay 0.1, betas (0.9, 0.95), gradient clipping 1, and cosine decay with 1% warmup. The five token horizons are 62,914,560; 125,829,120; 251,658,240; 503,316,480; and 1,006,632,960. The initial LR grid is [0.0003, 0.001, 0.003, 0.006, 0.01], giving 25 cells. Train/tune/test streams and their order are unchanged.

An unchanged-teacher control receives the full held-out evaluation before training is released. Each run records step-zero and periodic conditional KL on 512 tune prefixes, alongside the original periodic sample NLL. These training-time KL diagnostics use the Hugging Face student forward and native teacher forward, so BF16 execution differences can produce a small numerical discrepancy at step zero even when the weights are identical. Final independent test KL and the unchanged-teacher control use the same native implementation for both models.

The GPU check verifies exact weight copying, the unchanged-teacher control, eight training updates, a frozen teacher, batch accounting, and 32 training teacher forwards. Fifteen CPU tests passed, including exact copying of the real checkpoint, fresh optimizer state, and independence of teacher/student storage. Synthetic analysis checks recovered known LR vertices and exercised explicit boundary handling and Slurm rendering.

GPU check **18129041 passed**: 75 exact copied tensors, a fresh optimizer, eight finite updates, 32 training teacher forwards, and a frozen teacher. The unchanged-teacher test control measured **KL = 0.0** on 65,536 independent prefixes and sample NLL 3.91963651 on 262,144 sequences. The 512-prefix diagnostic KL was 0.00002575 at step zero (HF/native BF16 numerical difference), then 0.01134430 after eight updates at LR 0.001; this short check is not a completed horizon cell. The production sweep started after the successful check.

Production array: **18129042** (25 cells, at most eight concurrent, dependent on a successful GPU check). Finalizer: **18129043**. Debug watcher/recovery: **18129044**. GPU jobs use the MISO account and jag-standard, miso, and miso-lo. After six cells failed during CUDA initialization on jagupard31, that node was excluded and all six cells were requeued within the original array (tasks 3, 4, 8, 9, 10, and 11). The remaining jag nodes stay eligible; pending cells and future retries/expansions inherit the exclusion. These failures occurred before loading the teacher weights or any updates. The finalizer retries incomplete cells, permits two rounds of LR-grid expansion, and generates the two-panel KL/LR figure plus the standalone LR plot.

Tune sample NLL selects LR, using the same local quadratic interpolation when bracketed. A boundary winner remains explicit after bounded expansion. The unchanged teacher already attains zero conditional KL without updates; this ablation measures drift at positive LRs and does not fit an asymptotic recovery law.

Results: `$ICD_WORKDIR/cache/true_target/adamw_logits_from_teacher/`.

Launch: `python -m experiments.true_target.launch_teacher_start --submit`.

Status: `python -m experiments.true_target.status --student-seed 42 --objective teacher_cross_entropy --initialization teacher_checkpoint`.

Plots will be written under `plots/true_target/adamw_logits_from_teacher/` after the completed sweep is analyzed.
