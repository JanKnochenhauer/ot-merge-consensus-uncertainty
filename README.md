# Does Merge Consensus Know What the Merged Model Does Not Know?

A preregistered test of optimal-transport consensus as a cheap uncertainty and out-of-distribution signal for heterogeneous model merging.

**Author.** Jan Knochenhauer, independent researcher.

**Status.** This is a preregistered study. The confirmatory analysis is locked in `user_cnn_consensus_v14.py` before the full run, and this repository reports no confirmatory results. The paper is a protocol version: all result fields are placeholders. Only a CPU smoke test of the pipeline has been run, to check that the code executes; those smoke outputs are not used for inference.

## Summary

One-shot model merging via optimal transport computes a soft transport plan between the channels of two independently trained networks and then discards it once the weights are interpolated. I ask whether that plan carries usable epistemic information about the merged model. From the Sinkhorn plan *P* and the activation correlation of matched partners on calibration data, I derive a per-channel consensus κ<sub>*j*</sub> and a provenance asymmetry δ<sub>*j*</sub>, keep them as construction metadata after merging, and read them out at inference time as an input-dependent consensus score *c*(*x*) over a late convolutional layer (conv3). The read-out costs one weighted sum per input. The protocol reuses the heterogeneous CIFAR-10 pipeline of the companion study (paper 1 / v13): 12 width-scalable CNNs and 66 OTFusion-style merges with REPAIR. Three confirmatory hypothesis families compare *c*(*x*) with the maximum softmax probability (MSP) and the energy score. Because MSP is hard to beat, a null result on clean data is expected and will be reported as such.

## Hypotheses

Taken from the paper and the OSF preregistration. Tests are paired Wilcoxon signed-rank tests over the 66 pairs, with Holm correction within each family at α = 0.05. A hypothesis counts as supported only if its Holm-adjusted *p* is below 0.05, the mean and median Δ (oriented so that Δ > 0 favours the consensus signal) are positive, and the matching κ-permutation control is also Holm-significant with Δ > 0.

**Confirmatory** (primary model: the REPAIR-rescaled merge, `--repair on`; signal *c* on conv3):

- **H1 (clean error detection).** On the CIFAR-10 test set, AUROC (correct vs. wrong, H1a) and AURC (H1b) of *c* differ from those of MSP. A null result is the expected outcome and will be reported as such.
- **H2 (error detection under shift).** On CIFAR-10-C (mean over cells), *c* (H2a: AUROC, H2b: AURC) and the logistic combination MSP+*c* (H2c: AUROC, H2d: AURC) outperform MSP alone. A gain is considered possible but uncertain.
- **H3 (OOD detection).** For CIFAR-10 vs. SVHN, *c* outperforms MSP and energy in AUROC (H3a, H3b) and FPR at 95% TPR (H3c, H3d). A gain is considered possible but uncertain.

The κ-permutation control (clean, CIFAR-10-C, and SVHN) is its own Holm family and is required by the decision rule above.

**Exploratory** (Holm-adjusted only within the exploratory set, 40 tests; they do not affect H1–H3): the dynamic score *c*<sub>dyn</sub> (and its symmetric variant), *c*<sub>dyn</sub> vs. *c*<sub>dyn,unif</sub> (does κ add information beyond the deviation term), a class-conditional Mahalanobis baseline, the provenance score *d*<sub>prov</sub>, the multi-layer score *c*<sub>multi</sub>, the input-dependent temperature *T*(*x*), the raw-merge sensitivity run (`--repair off`), the two-model ensemble reference, and related comparisons.

## Repository contents

- `user_cnn_consensus_v14.py` — confirmatory script (v14). It is self-contained: the v13 merging pipeline is copied in and not imported.
- `knochenhauer_merge_consensus_uncertainty.pdf` / `knochenhauer_merge_consensus_uncertainty.tex` — the protocol paper.
- `preregistration_osf.md` — OSF preregistration text.
- `LICENSE` — MIT for the code; CC BY 4.0 for the paper (PDF and TeX).
- `CITATION.cff` — citation metadata.
- `.gitattributes` — keeps `*.py` files free of CRLF conversion (see below).

## Requirements

The script imports NumPy, PyTorch, torchvision, SciPy (`scipy.special.logsumexp`, `scipy.stats.rankdata` and `wilcoxon`, `scipy.optimize.minimize_scalar`, `scipy.ndimage.gaussian_filter`) and Pillow (`PIL.Image`). No package versions are pinned in the script or the paper. The preregistration specifies Python 3, PyTorch, torchvision, NumPy and SciPy.

Datasets, downloaded on demand: CIFAR-10 and the SVHN test split via torchvision, and CIFAR-10-C from Zenodo (record 2535967). If CIFAR-10-C cannot be downloaded, the script can fall back to synthetic corruptions (this would be a registered deviation for H2).

## Running the experiment

The preregistration is registered on OSF ([osf.io/4rqs2](https://osf.io/4rqs2)). The script writes outputs next to itself, independent of the current working directory. Useful commands, all verified against the script's `argparse`:

```bash
python user_cnn_consensus_v14.py
# confirmatory run (defaults: 12 models, 66 pairs, 18 epochs, --repair on)

python user_cnn_consensus_v14.py --smoke
# tiny CPU-ok smoke test (2 models, 1 epoch, small subsets, synthetic CIFAR-10-C)

python user_cnn_consensus_v14.py --repair off
# exploratory sensitivity run on the raw merge

python user_cnn_consensus_v14.py --c10c-dir /path/to/CIFAR-10-C
# reuse an existing CIFAR-10-C copy

python user_cnn_consensus_v14.py --help
# full flag list
```

The confirmatory command is `python user_cnn_consensus_v14.py` with defaults, followed by the exploratory `python user_cnn_consensus_v14.py --repair off`.

Important optional flags and their defaults:

| Flag | Default | Role |
|---|---|---|
| `--repair {on,off}` | `on` | `on` is the preregistered primary model; `off` is exploratory |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `cuda:N` (ROCm builds also use `cuda`) |
| `--data-root` | `<script dir>/data` | dataset root |
| `--out-dir` | `<script dir>/results_v14` | output directory (`--smoke` writes under `<out-dir>/smoke`) |
| `--ckpt-dir` | `<out-dir>/checkpoints` | trained-model checkpoints |
| `--retrain` | off | retrain even if a checkpoint exists |
| `--no-cache` | off | recompute base-model logits/GAPs inside every pair (slow; equality check) |
| `--c10c {auto,download,synthetic,off}` | `auto` | CIFAR-10-C source; `auto` falls back to synthetic corruptions on failure |
| `--svhn {on,off}` | `on` | SVHN OOD evaluation |
| `--bf16 {on,off}` | `on` | bfloat16 autocast for training (CUDA/ROCm only) |
| `--bf16-eval {on,off}` | `off` | bfloat16 autocast for evaluation (default: fp32) |
| `--cudnn-benchmark {on,off}` | `on` | cuDNN autotune |
| `--deterministic` | off | deterministic PyTorch algorithms (slower) |
| `--n-models` | all 12 | use only the first *k* model configs |
| `--epochs` | 18 | training epochs |
| `--train-subset` | 0 (all 45 000) | optional training-set cap |
| `--seed` | 42 | global seed |

`--smoke` overrides, unless already set otherwise: 2 models, 1 epoch, 2 000 training images, smaller calibration/validation/test splits, at most 500 SVHN images, synthetic CIFAR-10-C with 100 images per cell, and reduced permutation/bootstrap/Mantel counts.

## Expected outputs

For the default confirmatory run (`--repair on`), under `results_v14/`:

- `results_v14/consensus_v14_repair_on_results.json`
- `results_v14/consensus_v14_repair_on_pairs.csv`
- `results_v14/consensus_v14_repair_on_c10c_cells.csv`
- checkpoints in `results_v14/checkpoints/` (`cnn_w{width}_s{seed}_e{epochs}_n{train_subset}.pt`)

The filename tag is `repair_{on|off}`, prefixed with `smoke_` when `--smoke` is set and suffixed with `_nocache` when `--no-cache` is set. Smoke outputs go to `results_v14/smoke/` (or `<out-dir>/smoke` if `--out-dir` is given). JSON is written with `allow_nan=False`; undefined values are `null`. The payload includes the script's SHA-256, a UTC timestamp, the device, all arguments, and the pair-level records. Datasets are stored under `<script dir>/data` unless `--data-root` is set.

## Hardware and runtime

The preregistration names an NVIDIA RTX 5080 (CUDA) as the machine for the primary run. A possible rerun on an AMD R9700 via ROCm uses the same `cuda` device path. Defaults are `--bf16 on` (training) and `--bf16-eval off` (evaluation in fp32), with `--cudnn-benchmark on`. The paper notes that because of non-deterministic GPU kernels the retrained models are not bit-identical to those of the companion study. Logits and GAP activations of the 12 base models are computed once and cached (about 0.13 GB RAM); `--no-cache` recomputes them and gives identical numbers. Neither the paper nor the script states a wall-clock runtime for the full run. The script's own help text describes `--smoke` as a tiny CPU-ok test.

## Reproducibility

Registered SHA-256 of `user_cnn_consensus_v14.py` (LF line endings, trailing newline):

```
d685b399339bcfe6c7bd9d7774d6f8babcf3a8f65c046e5b841afee16688b8a2
```

Check it as follows:

```bash
# Linux / macOS
sha256sum user_cnn_consensus_v14.py

# Windows
certutil -hashfile user_cnn_consensus_v14.py SHA256
```

CRLF conversion changes this hash. This repository includes a `.gitattributes` file with `*.py -text` so Git does not rewrite line endings on checkout. If you copy the file by hand, keep LF endings and a trailing newline.

The script logs its own SHA-256 into the JSON output. The external timestamps are the OSF registration and the Git tag `v14-prereg`, both created before the confirmatory run.

## Preregistration

The preregistration text is `preregistration_osf.md`. OSF preregistration: [osf.io/4rqs2](https://osf.io/4rqs2).

The preregistration was registered on OSF before the full confirmatory benchmark was run. The registered version of the script and this document is the Git tag `v14-prereg`.

## Citation

```bibtex
@misc{knochenhauer2026consensus,
  author = {Knochenhauer, Jan},
  title  = {Does Merge Consensus Know What the Merged Model Does Not Know?
            A Preregistered Test of Optimal-Transport Consensus as a Cheap
            Uncertainty and Out-of-Distribution Signal for Heterogeneous
            Model Merging},
  year   = {2026},
  note   = {preprint},
  url    = {https://github.com/JanKnochenhauer/ot-merge-consensus-uncertainty}
}
```

A machine-readable `CITATION.cff` is included in this repository.

## License

The code (`user_cnn_consensus_v14.py` and associated files) is licensed under the MIT License. The paper (the `.pdf` and `.tex` files) is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). See `LICENSE`.


## Use of AI tools

AI assistants (xAI's Grok and Google Gemini) were used to help with code, text, preregistration and repository materials, and reference checks. All outputs were reviewed, tested, and revised by the author, who takes full responsibility. Details are in the paper.
