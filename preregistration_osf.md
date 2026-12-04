# Preregistration (OSF Preregistration template): Merge consensus from the OT plan as an uncertainty and OOD signal

> **Status at registration.** This document is registered on OSF before `user_cnn_consensus_v14.py` is run on the full data. So far only the CPU smoke test (`--smoke`: 1 epoch, 2000 training images, 1 to 6 pairs, synthetic corruptions) has been run, to check that the pipeline works. No confirmatory data exist yet. The smoke results are not used for any inference.

---

## 1. Study information

**Title.** Does merge consensus know what the merged model does not know? A preregistered test of optimal-transport consensus as a cheap uncertainty and out-of-distribution signal for heterogeneous model merging.

**Author.** Jan Knochenhauer (independent researcher; Dipl.-Wirt.-Inf.).

**Companion work.** "Probing Geometric Predictors of Heterogeneous Model Merging" (paper 1, script `user_cnn_fusion_v13.py`). Paper 2 reuses its merging pipeline unchanged.

**Description.** OTFusion-style merging computes a Sinkhorn transport plan *P* between the channels of a host *A* (the wider model) and a satellite *B*, and normally discards it after weight interpolation. From *P* and the activation correlation of matched partners on calibration data, I derive two per-channel quantities and store them with the merged weights:
- a consensus κ_j ∈ [0,1];
- a provenance asymmetry δ_j ∈ [−1,1].

At inference, the input-level score c(x) = Σ_j κ_j |h_j(x)| / Σ_j |h_j(x)| is read from the late layer conv3. The study tests whether c(x) helps with three tasks:
- detecting the merged model's errors;
- detecting its errors under covariate shift;
- detecting OOD inputs;

and in each case whether it does so beyond standard softmax-based scores.

**Hypotheses** (all two-sided; Δ is oriented so that Δ > 0 favours the consensus signal):

| ID | Data | Metric | Comparison |
|---|---|---|---|
| H1a | CIFAR-10 test (clean) | AUROC, correct vs. wrong | c vs. MSP |
| H1b | CIFAR-10 test (clean) | AURC (lower = better) | c vs. MSP |
| H2a | CIFAR-10-C, mean over cells | AUROC | c vs. MSP |
| H2b | CIFAR-10-C | AURC | c vs. MSP |
| H2c | CIFAR-10-C | AUROC | logistic(MSP, c) vs. MSP |
| H2d | CIFAR-10-C | AURC | logistic(MSP, c) vs. MSP |
| H3a | CIFAR-10 (ID) vs. SVHN (OOD) | AUROC | c vs. MSP |
| H3b | CIFAR-10 vs. SVHN | AUROC | c vs. energy |
| H3c | CIFAR-10 vs. SVHN | FPR at 95% TPR (lower = better) | c vs. MSP |
| H3d | CIFAR-10 vs. SVHN | FPR95 | c vs. energy |
| Ca–Cc | clean / C10C / SVHN | AUROC | c vs. mean of κ-permuted c (control family) |

**Directional expectation, stated openly:**
- H1: no gain is expected, because MSP is very hard to beat in-distribution (Hendrycks & Gimpel 2017; Kalita & Singh 2026). A null result is an acceptable and reportable outcome.
- H2 and H3: a gain is considered possible but uncertain.

## 2. Design plan

**Study type.** A computational experiment with no human participants.

**Blinding.** Not applicable. The analysis code is fixed in advance: `user_cnn_consensus_v14.py`, with its SHA-256 recorded at registration.

**Design.** A within-pair comparison. Every merged pair yields all signals on identical inputs, so all comparisons are paired at the pair level.

**Pipeline** (identical to v13):
- **Models.** 12 bias-free 3-block CNNs: widths 0.5/0.75/1.0/1.5 × (32,64,128) channels, 3 seeds each (11–13, 21–23, 31–33, 41–43). Trained for 18 epochs with AdamW (lr 2e-3, wd 1e-4), a cosine schedule, crop+flip augmentation and bf16 autocast on GPU.
- **Pairs.** All 66 unordered pairs. The host is the wider model (on equal width, the lower index).
- **OT plan.** Computed on images 45000–45511 of the CIFAR-10 training set. Uses uncentred, L2-normalised GAP activations of active channels; cost 2 − 2cos; log-domain Sinkhorn with λ = 0.05 and uniform marginals; the plan is row-normalised to P.
- **Merge.** A 50/50 soft OT merge, followed by sequential multiplicative REPAIR on the same 512 images.
- **Primary model.** The REPAIR-rescaled merge (`--repair on`). The raw merge (`--repair off`) is an exploratory sensitivity analysis.

## 3. Sampling plan

- **Existing data.** No confirmatory data have been collected. Only a CPU smoke test was run to check the code.
- **Data sources:**
  - CIFAR-10 via torchvision.
  - CIFAR-10-C from Zenodo (record 2535967; Hendrycks & Dietterich 2019).
  - SVHN test split via torchvision. The script falls back to the https URL if the torchvision http download fails.
- **Splits of the 50 000 CIFAR-10 training images:**
  - 0–44 999: training;
  - 45 000–45 511: OT and REPAIR;
  - 45 512–47 511: κ correlations and c_dyn partner statistics;
  - 47 512–49 999: clean validation, used to fit temperature scaling, T(x) and the logistic MSP+c model, and for the c_dyn sanity check.
- **Evaluation sets:**
  - The full CIFAR-10 test set (10 000 images).
  - CIFAR-10-C: all 15 corruptions × 5 severities, on a fixed random subset of 2 000 test indices (seed 45) that is identical across cells.
  - 10 000 SVHN test images, fixed random subset (seed 44).
- **Sample size.** 66 pairs from 12 models. This is fixed by the design of paper 1; there is no power analysis and no optional stopping.
- **Seeds.** The global seed is 42. Model seeds are as listed above. κ permutations use seed 42·7919 + 100·i + j per pair.

## 4. Variables

**Per-channel metadata (conv1–conv3; conv3 is confirmatory):**
- **Concentration:** conc_j = 1 − H(P̄_j·) / log(n_B^active), where P̄_j· is the row normalised to sum 1.
- **Partner correlation:** ρ_j = Pearson(h^A_j, Σ_k P_jk h^B_k), computed on the κ split.
- **Consensus:** κ_j = conc_j · max(0, ρ_j). Dead host rows get κ_j = 0.
- **Provenance:** δ_j = (‖½W_A,j‖ − ‖½(P W_B P_inᵀ)_j‖) / (sum of both). Descriptive only.

**Per-input scores** (higher means more confident or more in-distribution):
- **c(x)** = Σ_j κ_j|h_j(x)| / Σ_j|h_j(x)|, computed on the conv3 GAP of the merged model. This is the confirmatory score.
- **Baselines:** MSP; negative entropy; energy (logsumexp of the logits); temperature-scaled MSP, with T fitted on the validation split by NLL.
- **MSP+c:** a logistic regression on the standardised features (MSP, c) with target "merged prediction correct". It is fitted on the clean validation split only and then applied unchanged to the test sets.
- **κ-permuted c:** κ shuffled across the conv3 channels; 200 permutations per pair.
- **Pair-level Sinkhorn cost:** the mean OT cost over the layers. It is a global signal, constant within a pair.
- **Ensemble reference** (2× inference cost): the ensemble MSP and the negative Jensen–Shannon divergence between p_A and p_B.

**Exploratory scores:**
- **c_dyn (binding formula, one-sided, active channels only):**
  - d_i(x) = max(0, h_i(x) − μ^p_i) / (σ^p_i + ε) if h_i(x) > 0, and d_i(x) = 0 otherwise (d is not computed for inactive channels)
  - c_dyn(x) = Σ_i κ_i |h_i(x)| exp(−d_i(x)) / (Σ_i |h_i(x)| + ε), with ε = 1e-6. An inactive channel has |h_i| = 0, so it contributes nothing to numerator or denominator.
  - Rationale: μ^p and σ^p are GAP-level statistics over images (the same quantity as h_i). GAP-of-ReLU activations are ≥ 0 and right-skewed with many zeros, so a symmetric z-score would penalise channels that are merely inactive for an input.
  - **Secondary variant c_dyn_sym** (logged for comparison): the symmetric d_i = |h_i(x) − μ^p_i| / (σ^p_i + ε) on all channels.
  - The one-sided design was fixed before registration and before any confirmatory run; it is therefore not a deviation from the preregistration.
- **d_prov (per-input provenance):** d_prov(x) = Σ_j δ_j |h_j(x)| / Σ_j |h_j(x)| ∈ [−1,1] on conv3. It is not oriented as a confidence score; its AUROCs are tested against chance (0.5), exploratory only.
- **c_dyn_unif (exploratory control):** c_dyn with κ_i = 1 for all channels, i.e. c_dyn_unif(x) = Σ_i |h_i(x)| exp(−d_i(x)) / (Σ_i |h_i(x)| + ε) with the same one-sided d_i. It contains the deviation term but no OT-plan information. The paired comparison c_dyn vs. c_dyn_unif (Δ > 0 means κ adds information) is tested over the 66 pairs: AUROC and AURC on clean data and CIFAR-10-C, AUROC on SVHN (tests `E_*_cdyn_vs_unif`). **Placement:** this is part of the *exploratory* block (Holm only within the exploratory set), not a confirmatory family, because c_dyn itself is exploratory.
- **Mahalanobis baseline (exploratory competing baseline; Lee et al. 2018, arXiv:1807.03888):** on the conv3 GAP features f of the merged model, class means μ_k from the true labels and one tied covariance Σ = (1/n) Σ_n (f_n − μ_{y_n})(f_n − μ_{y_n})ᵀ, both fitted on **exactly the same cal_stats split (N = 2000)** that provides μ^p_i/σ^p_i of c_dyn. Regularisation: Σ_reg = Σ + λI with λ = 1e-3 · tr(Σ)/C (C = number of channels, up to 192 at w = 1.5, dead channels included); the precision is computed by a linear solve, with pinv(Σ_reg, rcond = 1e-5) as the fallback if the solve fails. Confidence score = −min_k (f − μ_k)ᵀ Σ_reg⁻¹ (f − μ_k) (larger = more in-distribution/confident). λ, the condition number of Σ_reg and the fallback rate are logged. Comparisons: c vs. Maha and c_dyn vs. Maha (AUROC on clean data, CIFAR-10-C, SVHN) and Maha vs. MSP / energy (tests `E_*_vs_maha`, `B_*_maha_vs_*`). **Placement:** exploratory block; H1–H3 still compare c against MSP / energy only.
- **c_multi:** the mean of c over conv1–conv3.
- **Input-dependent temperature:** T(x) = T0·exp(−η·c(x)), with (T0, η) fitted by NLL on the validation split (η grid −4…4).

**Normalisation state for c_dyn (REPAIR interaction).** (μ^p_i, σ^p_i) are the mean and std of the transported partner activation. In the formula μ^p_i = E[s_i h̃^B_i], σ^p_i = std(s_i h̃^B_i), the quantity h̃^B_i = Σ_k P_ik h^B_k is the GAP-averaged partner activation, while s_i = σ^pre_M,i / σ^pre_partner,i is computed from the post-ReLU pre-GAP channel standard deviations of the evaluated merge M and of the transported partner map (the quantity REPAIR equalises). Because GAP is a linear spatial average, the multiplicative REPAIR factor s_i carries over exactly to the GAP output. The statistics are collected in the same normalisation state as the merged layer in which h_i(x) is read. This is the equivalent REPAIR rescaling:
- With `--repair on`, M is the rescaled merge, so the partner statistics correspond to the post-REPAIR profile.
- With `--repair off`, both sides are read before REPAIR.

The unmapped statistics are logged for comparison.

**c_dyn sanity check** (preregistered; it gates the interpretation of c_dyn, not of H1–H3). On the clean validation split:
- the mean of the one-sided d_i over **active entries** (h_i > 0) of alive channels and validation images should be ≤ 2, i.e. O(1) (the symmetric mean over all entries is logged additionally; so are the unmapped values and the ratio mean(μ^p)/mean(h_M));
- the mean standardised shift (E[h_i] − μ^p_i)/σ^p_i should satisfy |·| ≤ 1.

If fewer than 80% of pairs pass, c_dyn results are reported as "normalisation-confounded" and not interpreted as evidence about input atypicality.

**Outcome metrics.**
- **AUROC:** Mann–Whitney, with ties counted as ½. Positives are the correct predictions for H1/H2 and the in-distribution inputs for H3.
- **AURC:** the mean selective risk over all coverages, with inputs sorted by descending score.
- **FPR95:** the fraction of OOD inputs scoring at or above the 5% quantile of the ID scores.
- For CIFAR-10-C, the per-pair value is the unweighted mean over all corruption × severity cells.

**Other recorded variables:** model accuracies, merged accuracy, newly-dead rate, per-layer OT cost, κ/δ summaries, the coefficient of variation CV(c) across test inputs (risk-1 diagnostic), Spearman(c, MSP), NLL/ECE (none / TS / T(x)), and per-cell metrics.

## 5. Analysis plan

**Statistical models.**
- **Per test:** compute the per-pair difference Δ (66 values) and run a two-sided Wilcoxon signed-rank test (zero differences dropped, scipy default exact/normal method).
- **Effect sizes:**
  - mean and median Δ;
  - the matched-pairs rank-biserial correlation;
  - the fraction of pairs with Δ > 0;
  - a 95% pair-level bootstrap CI (5 000 resamples);
  - a 95% model-cluster bootstrap CI, which resamples the 12 models with replacement and weights each pair by the product of its models' counts (5 000 resamples), because pairs share models.
- **Partial correlations** (Mantel node permutation, 5 000 permutations, partial Spearman as in v13), each controlling for the width difference:
  - pair-mean c vs. OT cost;
  - pair-mean c vs. merged error rate;
  - ΔAUROC (H1/H2/H3) vs. OT cost;
  - ΔAUROC vs. width difference (without a covariate).
- **Pooled pair-quality control.** Across all pairs, the following are pooled and their AUROCs compared:
  - c;
  - the pair-centred c (c − mean of c within the pair);
  - the negative OT cost, constant within a pair.

  If the pair-centred c loses its advantage over MSP while the raw pooled c retains it, c is interpreted as a pair-quality proxy rather than a per-input signal.

**Transformations.** None beyond the definitions above. The logistic features are standardised using the validation-split mean and std.

## 6. Inference criteria

- **Significance level:** α = 0.05, two-sided. Holm correction is applied within each family separately:
  - H1: 2 tests;
  - H2: 4 tests;
  - H3: 4 tests;
  - control family C: 3 tests.

  There is no correction across families. Each family answers a separate question.
- **Decision rule.** A confirmatory hypothesis counts as **supported** only if all three conditions hold:
  1. its Holm-adjusted p < 0.05;
  2. both the mean and the median of Δ are > 0;
  3. the matching κ-permutation control (Ca for H1, Cb for H2, Cc for H3) is Holm-significant with Δ > 0.

  Other outcomes are labelled as follows:
  - If (1) and (2) hold but (3) fails: "baseline beaten, but OT structure not shown to matter".
  - If Holm p < 0.05 and Δ < 0: "consensus signal significantly worse".
  - Otherwise: "not supported (null)".
- The script implements this rule and writes the decision per test into the results JSON (`aggregate.decisions`).

## 7. Data exclusion

- No pairs are excluded for performance reasons. All 66 pairs enter every analysis.
- A metric is set to `null` (excluded from that test only) if it is mathematically undefined:
  - an AUROC where the merged model is 100% correct or 100% wrong on a cell;
  - a layer whose active channels are all dead (OT cost undefined, as in v13).

  The number of valid pairs is reported per test.
- If CIFAR-10-C cannot be downloaded, the script falls back to an approximate re-implementation of 8 corruptions. This is a **deviation**: H2 would then be reported as "H2 on synthetic corruptions", flagged in the paper, and the deviation documented on OSF.
- If SVHN is unavailable, H3 is not evaluable and is reported as such.
- The training recipe is the same as v13, but models are retrained, so they are not bit-identical to paper 1's models because of non-deterministic GPU kernels. This is not a deviation.

## 8. Handling of a null result

- A null result on H1 is the expected outcome. It will be reported with effect sizes and CIs as evidence that, in-distribution, OT consensus carries no information beyond MSP for these models.
- Null results on H2/H3 will be reported in the same way. The paper is written so that the conclusion does not depend on a positive result: the contribution is the definition, the protocol and the answer, whichever it is.
- There will be no post-hoc redefinition of κ, layer, λ or metrics to obtain significance. Any such variation would be clearly labelled as exploratory.

## 9. Confirmatory vs. exploratory

| Confirmatory | Exploratory |
|---|---|
| H1a–b, H2a–d, H3a–d with the REPAIR-rescaled merge (`--repair on`), signal c on conv3 | c_dyn (one-sided, binding formula above), its symmetric variant c_dyn_sym, d_prov (vs. chance) and the sanity check |
| κ-permutation control family Ca–Cc (part of the decision rule) | c_dyn vs. c_dyn_unif (κ added value; `E_*_cdyn_vs_unif`) |
| | Mahalanobis baseline and its comparisons with c, c_dyn, MSP, energy (`E_*_vs_maha`, `B_*_maha_*`) |
| | c_multi (conv1–conv3), MSP+c on clean data and SVHN |
| | T(x) = T0·exp(−η c(x)) vs. temperature scaling (NLL, ECE) |
| | raw merge (`--repair off`) as a sensitivity analysis |
| | ensemble reference (−JS, ensemble MSP), entropy, TS-MSP comparisons |
| | per-corruption / per-severity curves, δ distributions, partial correlations, pooled OT-cost control |

The exploratory tests, including the c_dyn vs. c_dyn_unif and Mahalanobis comparisons, are Holm-corrected among themselves (`p_holm_within_exploratory`, 40 tests in total) for orientation only. The confirmatory structure (H1–H3 with their Holm families and the κ-permutation family Ca–Cc) does not include them and its decision rule does not depend on them.

## 10. Other

- **Repository.** https://github.com/JanKnochenhauer/ot-merge-consensus-uncertainty (registered version: Git tag `v14-prereg`).
- **Software.** The script `user_cnn_consensus_v14.py` is self-contained: the pipeline is copied from v13, and v13 itself is unchanged. Python 3, PyTorch, torchvision, NumPy and SciPy.
- **Hardware.** The primary run is on an NVIDIA RTX 5080 (CUDA). A possible rerun on an AMD R9700 via ROCm uses the same `cuda` device path.
- **Flags:** `--bf16 on` (training) and `--bf16-eval off` (evaluation in fp32); `--cudnn-benchmark on`; `--deterministic` (optional). All defaults are as in the script.
- **Performance and I/O.** Logits and GAP activations of the 12 base models are computed once before the pair loop and cached (about 0.13 GB RAM, float32 on CPU); only the merged model is evaluated inside the pair loop. CIFAR-10-C is streamed cell by cell. `--no-cache` recomputes everything and gives identical numbers (checked on the smoke run). SVHN (MD5 `eb5a983be6a315427106f1b164d9cef3`, as in torchvision) and CIFAR-10-C (Zenodo MD5 `56bf5dcef84df0e2308c6dcbcbbd8499`) are downloaded to a `.tmp` file, MD5-verified and moved into place atomically.
- **Outputs.** `results_v14/consensus_v14_repair_on_results.json`, plus `_pairs.csv` and `_c10c_cells.csv`. JSON is written with `allow_nan=False`; undefined values are `null`. Outputs include the script's SHA-256, timestamp, device and all arguments.
- **Command for the confirmatory run:** `python user_cnn_consensus_v14.py` (defaults), followed by `python user_cnn_consensus_v14.py --repair off` (exploratory).
- **Script SHA-256 at registration:** `d685b399339bcfe6c7bd9d7774d6f8babcf3a8f65c046e5b841afee16688b8a2`
- **Smoke-test status before registration:** passed on CPU (see the report). It ran with 1 epoch, a 2 000-image training subset and synthetic corruptions. It verifies only that the code runs and writes NaN-free outputs; it says nothing about the hypotheses.
