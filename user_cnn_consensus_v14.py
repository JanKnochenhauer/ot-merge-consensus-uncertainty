#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
user_cnn_consensus_v14.py  --  Merge consensus from the OT plan as an uncertainty / OOD signal
==============================================================================================

Companion experiment to the mean-width merging study (user_cnn_fusion_v13.py, paper 1).
Author: Jan Knochenhauer (independent). Preregistration: preregistration_osf.md.

Research question
-----------------
Does the merge consensus that is already contained in the Sinkhorn transport plan P of an
OTFusion-style merge serve as a cheap per-input uncertainty / OOD signal for the merged model?

Signals (all oriented so that HIGHER = MORE CONFIDENT / MORE IN-DISTRIBUTION)
------------------------------------------------------------------------------
  kappa_j  in [0,1]  consensus of merged channel j:
                     kappa_j = conc_j * max(0, rho_j),
                     conc_j = 1 - H(P_j.) / log(n_B_active)   (mass concentrated on one partner)
                     rho_j  = Pearson corr. (calibration split) between host channel j and its
                              transported partner  sum_k P_jk h^B_k
  delta_j  in [-1,1] provenance asymmetry  (||W_A,j|| - ||W~_B,j||) / (||W_A,j|| + ||W~_B,j||)
  c(x)      = sum_j kappa_j |h_j(x)| / sum_j |h_j(x)|           (conv3 = confirmatory layer)
  c_multi   = mean of c over conv1, conv2, conv3                (exploratory)
  c_dyn(x)  = sum_i kappa_i |h_i(x)| exp(-d_i(x)) / (sum_i |h_i(x)| + eps)      (exploratory)
              d_i(x) = max(0, h_i(x) - mu_partner_i) / (sigma_partner_i + eps)  on ACTIVE channels (h_i > 0)
              (one-sided: GAP-of-ReLU activations are right-skewed with many zeros, so an inactive channel is
              not penalised; for h_i = 0 no d is computed and |h_i| = 0 removes it from numerator and
              denominator). Secondary variant c_dyn_sym uses the symmetric d_i = |h_i - mu_i| / (sigma_i + eps)
              on all channels. (mu, sigma) of the matched partner are GAP-level statistics over the
              calibration images, collected in the SAME normalisation state as the merged layer that is read:
              the partner map is multiplied by s_i = sigma^pre_eval,i / sigma^pre_partner,i, i.e. exactly the
              multiplicative REPAIR rescaling that maps it onto the evaluated layer's profile
              (post-REPAIR profile with --repair on, raw-merge profile with --repair off).
              Sanity check: on clean validation data mean d_i (active entries) should be O(1) and unshifted.
  c_dyn_unif(x) = c_dyn with kappa_i = 1 for all channels (pure deviation, no OT-plan information; control)
  d_prov(x) = sum_j delta_j |h_j(x)| / sum_j |h_j(x)|                 (exploratory provenance score)
  maha(x)   = - min_k (f(x)-mu_k)^T Sigma^-1 (f(x)-mu_k)   class-conditional Mahalanobis, tied covariance with
              ridge (Lee et al. 2018, arXiv:1807.03888) on the conv3 GAP features f of the
              merged model, fit on cal_stats (same 2000 images as mu_p/sigma_p); Sigma_reg = Sigma + lambda I,
              lambda = 1e-3 tr(Sigma)/C, pinv(rcond=1e-5) fallback; competing baseline next to MSP / energy
  T(x)      = T0 * exp(-eta * c(x))                              (exploratory, fit on val split)

Baselines / controls: MSP, negative entropy, energy (logsumexp), temperature-scaled MSP,
kappa permuted across channels (n_perm permutations), per-pair Sinkhorn transport cost
(global, pair-constant), and the true A/B ensemble (ensemble MSP and -JS disagreement,
upper reference at 2x inference cost).

Endpoints (preregistered, Holm within each family, alpha = 0.05)
  H1  clean CIFAR-10 test, error detection : AUROC and AURC of c vs MSP
  H2  CIFAR-10-C (15 corruptions x 5 severities; synthetic fallback), error detection :
      AUROC / AURC of c and of logistic(MSP, c) (fit on clean validation split) vs MSP
  H3  SVHN OOD detection : AUROC / FPR95 of c vs MSP and vs energy
  Control family C_perm : c vs kappa-permuted c (clean, CIFAR-10-C, SVHN)
  Exploratory block     : c_dyn vs c_dyn_unif (kappa added value), c / c_dyn vs Mahalanobis, c_dyn_sym, d_prov, ...
                          (Holm within the exploratory set; the confirmatory H1-H3 / C_perm structure is untouched)

Pipeline code (WidthScalableCNN, log-domain Sinkhorn on active channels, soft OT merge,
sequential REPAIR, partial Spearman, Mantel node permutation, Holm) is copied from v13
(unchanged numerics, device passed explicitly). v13 itself is NOT modified or imported.

Usage
-----
  python user_cnn_consensus_v14.py                    # full run (12 models, 66 pairs)
  python user_cnn_consensus_v14.py --smoke            # tiny CPU-ok smoke test (2 models)
  python user_cnn_consensus_v14.py --repair off       # read h before REPAIR consistently
  python user_cnn_consensus_v14.py --help
Outputs go to <script dir>/results_v14 (independent of the current working directory).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import os
import platform
import shutil
import sys
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T
from scipy.special import logsumexp
from scipy.stats import rankdata, wilcoxon
from scipy.optimize import minimize_scalar

SCRIPT_VERSION = "v14"
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DEFAULT_OUT = BASE_DIR / "results_v14"
DEFAULT_DATA = BASE_DIR / "data"

LAYERS = ["conv1", "conv2", "conv3"]
PRIMARY_LAYER = "conv3"
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
EPS = 1e-8

# identical model zoo to v13
CONFIGS_FULL = [
    (0.50, 11), (0.50, 12), (0.50, 13),
    (0.75, 21), (0.75, 22), (0.75, 23),
    (1.00, 31), (1.00, 32), (1.00, 33),
    (1.50, 41), (1.50, 42), (1.50, 43),
]
CONFIGS_SMOKE = [(0.50, 11), (0.75, 21), (1.00, 31), (1.50, 41)]

C10C_CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
]
C10C_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
SVHN_HTTPS_URL = "https://ufldl.stanford.edu/housenumbers/test_32x32.mat"
# MD5 as in torchvision.datasets.SVHN.split_list["test"] (checked against the installed torchvision source)
SVHN_TEST_MD5 = "eb5a983be6a315427106f1b164d9cef3"
# MD5 of CIFAR-10-C.tar as listed by the Zenodo API for record 2535967
C10C_TAR_MD5 = "56bf5dcef84df0e2308c6dcbcbbd8499"

DEV = torch.device("cpu")  # set in main()


# ==============================================================================
# 0. UTILITIES
# ==============================================================================
def set_all_seeds(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_nanmean(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(~np.isfinite(arr)):
        return float("nan")
    return float(np.nanmean(np.where(np.isfinite(arr), arr, np.nan)))


def sanitize_for_json(obj):
    """Recursively converts numpy types and replaces NaN/Inf by None (RFC 8259)."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    return obj


def csv_cell(v):
    v = sanitize_for_json(v)
    if v is None:
        return "null"
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: csv_cell(r.get(k)) for k in keys})


def file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return "unavailable"


def file_md5(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_atomic(url: str, dest: Path, md5: str | None = None, timeout: int = 60) -> None:
    """Download to '<dest>.tmp', verify the MD5 (if given), then os.replace into place.
    The tmp file is deleted on any failure, so no partial file is ever left at `dest`."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
        if md5 is not None:
            got = file_md5(tmp)
            if got != md5:
                raise RuntimeError(f"MD5 mismatch for {dest.name}: expected {md5}, got {got}")
        os.replace(tmp, dest)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


# ==============================================================================
# 1. ARCHITECTURE (copied from v13; forward_feats added, numerics unchanged)
# ==============================================================================
class WidthScalableCNN(nn.Module):
    """3-block bias-free CNN for CIFAR-10 (32x32 -> 16x16 -> 8x8 -> GAP), as in v13."""

    def __init__(self, width_mult: float = 1.0, num_classes: int = 10):
        super().__init__()
        self.width_mult = width_mult
        c1 = max(8, int(round(32 * width_mult)))
        c2 = max(16, int(round(64 * width_mult)))
        c3 = max(32, int(round(128 * width_mult)))
        self.conv1 = nn.Conv2d(3, c1, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(c3, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = x.mean(dim=(2, 3))
        return self.fc(x)

    def forward_feats(self, x: torch.Tensor, want_pre: bool = False):
        """Returns logits, GAP activations per layer (post-ReLU, conv1/2 after pooling, as in
        v13 extract_layer_activations / REPAIR) and optionally the pre-GAP maps."""
        h1 = self.pool(F.relu(self.conv1(x)))
        h2 = self.pool(F.relu(self.conv2(h1)))
        h3 = F.relu(self.conv3(h2))
        gaps = {"conv1": h1.mean(dim=(2, 3)), "conv2": h2.mean(dim=(2, 3)), "conv3": h3.mean(dim=(2, 3))}
        logits = self.fc(gaps["conv3"])
        pre = {"conv1": h1, "conv2": h2, "conv3": h3} if want_pre else None
        return logits, gaps, pre

    @torch.no_grad()
    def extract_layer_activations(self, x: torch.Tensor, center: bool = False):
        acts = {}
        h1 = self.pool(F.relu(self.conv1(x)))
        acts["conv1"] = self._normalize_channels(h1.mean(dim=(2, 3)), center=center)
        h2 = self.pool(F.relu(self.conv2(h1)))
        acts["conv2"] = self._normalize_channels(h2.mean(dim=(2, 3)), center=center)
        h3 = F.relu(self.conv3(h2))
        acts["conv3"] = self._normalize_channels(h3.mean(dim=(2, 3)), center=center)
        return acts

    @staticmethod
    def _normalize_channels(mat_b_c: torch.Tensor, center: bool = False, eps: float = 1e-8):
        v = mat_b_c.T.float().cpu().numpy().astype(np.float64)
        if center:
            v = v - np.mean(v, axis=1, keepdims=True)
        norms = np.linalg.norm(v, axis=1)
        active_mask = norms > eps
        v_norm = np.zeros_like(v)
        v_norm[active_mask] = v[active_mask] / norms[active_mask, None]
        return v_norm, active_mask


# ==============================================================================
# 2. LOG-SINKHORN ON ACTIVE CHANNELS, SOFT OT MERGE, REPAIR (copied from v13)
# ==============================================================================
def _solve_log_sinkhorn(v_a, v_b, reg: float = 0.05, max_iter: int = 1000, tol: float = 1e-7):
    n_a, n_b = v_a.shape[0], v_b.shape[0]
    cost = np.clip(2.0 - 2.0 * (v_a @ v_b.T), 0.0, None)
    log_mu = np.full(n_a, -np.log(n_a))
    log_nu = np.full(n_b, -np.log(n_b))
    log_K = -cost / reg
    f = np.zeros(n_a)
    g = np.zeros(n_b)
    for it in range(max_iter):
        f = log_mu - logsumexp(log_K + g[None, :], axis=1)
        g = log_nu - logsumexp(log_K + f[:, None], axis=0)
        if it % 25 == 0:
            log_plan = f[:, None] + log_K + g[None, :]
            err_a = np.max(np.abs(np.exp(logsumexp(log_plan, axis=1)) - np.exp(log_mu)))
            err_b = np.max(np.abs(np.exp(logsumexp(log_plan, axis=0)) - np.exp(log_nu)))
            if max(err_a, err_b) < tol:
                break
    log_plan = f[:, None] + log_K + g[None, :]
    plan = np.exp(log_plan)
    plan /= plan.sum(axis=1, keepdims=True) * n_a
    ot_cost = float(np.sum(plan * cost))
    return plan, ot_cost


def log_sinkhorn_active_only(v_a_full, v_b_full, active_a, active_b, reg=0.05, max_iter=1000, tol=1e-7):
    c_a, c_b = v_a_full.shape[0], v_b_full.shape[0]
    idx_act_a = np.where(active_a)[0]
    idx_act_b = np.where(active_b)[0]
    P_full = np.zeros((c_a, c_b), dtype=np.float64)
    if len(idx_act_a) == 0 or len(idx_act_b) == 0:
        if len(idx_act_a) > 0:
            P_full[idx_act_a, :] = 1.0 / c_b
        return P_full, float("nan")
    plan_act, ot_cost = _solve_log_sinkhorn(v_a_full[idx_act_a], v_b_full[idx_act_b], reg=reg, max_iter=max_iter, tol=tol)
    P_full[np.ix_(idx_act_a, idx_act_b)] = plan_act * len(idx_act_a)
    return P_full, ot_cost


def _align_conv_b(w_b: torch.Tensor, p_out: torch.Tensor, p_in: torch.Tensor | None) -> torch.Tensor:
    w_b_perm = torch.einsum("oi,ijkl->ojkl", p_out, w_b)
    if p_in is not None:
        w_b_perm = torch.einsum("ojkl,mj->omkl", w_b_perm, p_in)
    return w_b_perm


@torch.no_grad()
def soft_ot_merge_cnns(model_a, model_b, p_matrices, alpha: float = 0.5):
    """Unchanged 50/50 soft OT merge from v13 (host width C_A)."""
    merged = WidthScalableCNN(width_mult=model_a.width_mult).to(DEV)
    P = {l: torch.tensor(p_matrices[l], dtype=torch.float32, device=DEV) for l in LAYERS}
    p_in = {"conv1": None, "conv2": P["conv1"], "conv3": P["conv2"]}
    for l in LAYERS:
        w_a = getattr(model_a, l).weight
        w_b_al = _align_conv_b(getattr(model_b, l).weight, P[l], p_in[l])
        getattr(merged, l).weight.copy_((1.0 - alpha) * w_a + alpha * w_b_al)
    w_fc_b_aligned = model_b.fc.weight @ P["conv3"].T
    merged.fc.weight.copy_((1.0 - alpha) * model_a.fc.weight + alpha * w_fc_b_aligned)
    return merged


@torch.no_grad()
def get_pre_gap_stds(model, cal_batch):
    h1 = model.pool(F.relu(model.conv1(cal_batch)))
    h2 = model.pool(F.relu(model.conv2(h1)))
    h3 = F.relu(model.conv3(h2))
    return {"conv1": h1.std(dim=(0, 2, 3)), "conv2": h2.std(dim=(0, 2, 3)), "conv3": h3.std(dim=(0, 2, 3))}


@torch.no_grad()
def apply_repair_rescaling(merged_in, model_a, model_b, p_matrices, cal_batch, alpha=0.5, eps=1e-6):
    """Sequential multiplicative REPAIR from v13 (identical numerics)."""
    merged = copy.deepcopy(merged_in).to(DEV)
    merged.eval(); model_a.eval(); model_b.eval()
    std_a = get_pre_gap_stds(model_a, cal_batch)
    std_b = get_pre_gap_stds(model_b, cal_batch)
    std_raw_merge = get_pre_gap_stds(merged_in, cal_batch)
    newly_dead = {}
    for l in LAYERS:
        host_alive = std_a[l] > eps
        merge_dead = std_raw_merge[l] <= eps
        newly_dead[l] = float((merge_dead & host_alive).float().mean().item())
    newly_dead["mean"] = safe_nanmean([newly_dead[l] for l in LAYERS])
    for l in LAYERS:
        p_mat = torch.tensor(p_matrices[l], dtype=torch.float32, device=DEV)
        target_std = (1.0 - alpha) * std_a[l] + alpha * (p_mat @ std_b[l])
        cur_std = get_pre_gap_stds(merged, cal_batch)[l]
        alive = cur_std > eps
        scale = torch.ones_like(cur_std)
        scale[alive] = (target_std[alive] / cur_std[alive]).clamp(0.1, 10.0)
        getattr(merged, l).weight.mul_(scale[:, None, None, None])
    return merged, newly_dead


# ==============================================================================
# 3. STATISTICS (partial Spearman, Mantel, Holm copied from v13; new metrics added)
# ==============================================================================
def _pearson_corr(x, y) -> float:
    x_c = x - np.mean(x)
    y_c = y - np.mean(y)
    denom = np.sqrt(np.sum(x_c ** 2) * np.sum(y_c ** 2)) + 1e-15
    return float(np.sum(x_c * y_c) / denom)


def partial_spearman_stat(x, y, covariates) -> float:
    rx = rankdata(x)
    ry = rankdata(y)
    if not covariates:
        return _pearson_corr(rx, ry)
    Z = np.column_stack([np.ones_like(rx)] + [rankdata(c) for c in covariates])
    res_x = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    res_y = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return _pearson_corr(res_x, res_y)


def mantel_permutation_test(x_vec, y_vec, pair_indices, n_models, cov_vecs=None,
                            n_perm=10000, min_valid_pairs=4, seed=999):
    """Node-permutation (Mantel) test with partial Spearman statistic (v13)."""
    cov_vecs = cov_vecs or []
    x_arr = np.asarray(x_vec, dtype=np.float64)
    y_arr = np.asarray(y_vec, dtype=np.float64)
    cov_arrs = [np.asarray(c, dtype=np.float64) for c in cov_vecs]
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    for c in cov_arrs:
        valid &= np.isfinite(c)
    if int(valid.sum()) < max(min_valid_pairs, len(cov_arrs) + 3):
        return float("nan"), float("nan")
    xv, yv = x_arr[valid], y_arr[valid]
    cv = [c[valid] for c in cov_arrs]
    obs = partial_spearman_stat(xv, yv, cv)
    if not np.isfinite(obs):
        return float("nan"), float("nan")
    y_tri = np.full((n_models, n_models), np.nan)
    for k, (u, v) in enumerate(pair_indices):
        a, b = (u, v) if u < v else (v, u)
        y_tri[a, b] = y_arr[k]
    vp = [pair_indices[k] for k in np.where(valid)[0]]
    tu = np.array([min(u, v) for u, v in vp]); tv = np.array([max(u, v) for u, v in vp])
    rng = np.random.default_rng(seed)
    exceed, nvalid = 0, 0
    for _ in range(n_perm):
        perm = rng.permutation(n_models)
        pu, pv = perm[tu], perm[tv]
        ys = y_tri[np.minimum(pu, pv), np.maximum(pu, pv)]
        if not np.all(np.isfinite(ys)):
            continue
        r = partial_spearman_stat(xv, ys, cv)
        if not np.isfinite(r):
            continue
        nvalid += 1
        if abs(r) >= abs(obs):
            exceed += 1
    if nvalid == 0:
        return float(obs), float("nan")
    return float(obs), float((exceed + 1) / (nvalid + 1))


def holm_adjust(p_values) -> list[float]:
    p = np.asarray(p_values, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    idx = np.where(np.isfinite(p))[0]
    m = len(idx)
    if m == 0:
        return out.tolist()
    order = np.argsort(p[idx])
    ranked = p[idx][order] * np.arange(m, 0, -1)
    ranked = np.clip(np.maximum.accumulate(ranked), 0.0, 1.0)
    tmp = np.empty(m); tmp[order] = ranked
    out[idx] = tmp
    return out.tolist()


def auroc(pos: np.ndarray, score: np.ndarray):
    """Mann-Whitney AUROC: P(score_pos > score_neg), ties = 1/2. score may be [N] or [N,K]."""
    pos = np.asarray(pos, dtype=bool)
    n1 = int(pos.sum()); n0 = int(pos.size - n1)
    score = np.asarray(score, dtype=np.float64)
    if n1 == 0 or n0 == 0:
        return float("nan") if score.ndim == 1 else np.full(score.shape[1], np.nan)
    ranks = rankdata(score, axis=0)
    s = ranks[pos].sum(axis=0)
    res = (s - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return float(res) if score.ndim == 1 else res


def aurc(correct: np.ndarray, score: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower = better), Geifman & El-Yaniv."""
    correct = np.asarray(correct, dtype=np.float64)
    n = correct.size
    if n == 0:
        return float("nan")
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="mergesort")
    err = 1.0 - correct[order]
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return float(np.mean(risk))


def fpr_at_95_tpr(s_in: np.ndarray, s_out: np.ndarray) -> float:
    if s_in.size == 0 or s_out.size == 0:
        return float("nan")
    thr = np.quantile(s_in, 0.05)
    return float(np.mean(s_out >= thr))


def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == labels).astype(np.float64)
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll_np(logits: np.ndarray, labels: np.ndarray) -> float:
    lse = logsumexp(logits, axis=1)
    return float(np.mean(lse - logits[np.arange(len(labels)), labels]))


def fit_temperature(logits, labels) -> float:
    if len(labels) == 0:
        return 1.0
    r = minimize_scalar(lambda t: nll_np(logits / t, labels), bounds=(0.05, 20.0), method="bounded")
    return float(r.x)


def fit_input_temperature(logits, labels, c, etas=np.linspace(-4, 4, 33)):
    """Exploratory T(x) = T0 * exp(-eta * c(x)); grid over eta, bounded search over T0."""
    best = (float("inf"), 1.0, 0.0)
    if len(labels) == 0:
        return 1.0, 0.0
    for eta in etas:
        mod = np.exp(-eta * c)[:, None]
        r = minimize_scalar(lambda t0: nll_np(logits / (t0 * mod), labels), bounds=(0.05, 20.0), method="bounded")
        if r.fun < best[0]:
            best = (float(r.fun), float(r.x), float(eta))
    return best[1], best[2]


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 50):
    """Small Newton-Raphson logistic regression with standardisation (no sklearn needed)."""
    mu = X.mean(0); sd = X.std(0) + 1e-12
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return {"mu": mu, "sd": sd, "w": w}


def predict_logistic(model, X: np.ndarray) -> np.ndarray:
    Z = np.column_stack([np.ones(len(X)), (X - model["mu"]) / model["sd"]])
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ model["w"], -30, 30)))


def paired_test(delta: np.ndarray, pairs: list[tuple[int, int]], n_models: int, n_boot: int, seed: int) -> dict:
    """Wilcoxon signed-rank over pairs + pair bootstrap CI + model-cluster bootstrap CI."""
    d = np.asarray(delta, dtype=np.float64)
    ok = np.isfinite(d)
    dv = d[ok]
    pv = [pairs[k] for k in np.where(ok)[0]]
    res = {"n_pairs": int(ok.sum()), "mean_delta": safe_nanmean(dv), "median_delta": float(np.median(dv)) if dv.size else float("nan"),
           "wilcoxon_W": float("nan"), "p_wilcoxon": float("nan"), "rank_biserial_r": float("nan"),
           "ci95_pair_bootstrap": [float("nan"), float("nan")], "ci95_model_cluster_bootstrap": [float("nan"), float("nan")],
           "frac_pairs_positive": float(np.mean(dv > 0)) if dv.size else float("nan")}
    nz = dv[dv != 0]
    if nz.size >= 2:
        try:
            st = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
            res["wilcoxon_W"] = float(st.statistic); res["p_wilcoxon"] = float(st.pvalue)
        except ValueError:
            pass
        r = rankdata(np.abs(nz))
        wp, wm = r[nz > 0].sum(), r[nz < 0].sum()
        res["rank_biserial_r"] = float((wp - wm) / (wp + wm))
    if dv.size >= 2:
        rng = np.random.default_rng(seed)
        bs = [dv[rng.integers(0, dv.size, dv.size)].mean() for _ in range(n_boot)]
        res["ci95_pair_bootstrap"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
        hosts = np.array([u for u, _ in pv]); sats = np.array([v for _, v in pv])
        cb = []
        for _ in range(n_boot):
            cnt = np.bincount(rng.integers(0, n_models, n_models), minlength=n_models)
            w = cnt[hosts] * cnt[sats]
            if w.sum() > 0:
                cb.append(float(np.sum(w * dv) / w.sum()))
        if len(cb) >= 10:
            res["ci95_model_cluster_bootstrap"] = [float(np.quantile(cb, 0.025)), float(np.quantile(cb, 0.975))]
    return res


# ==============================================================================
# 4. DATA: CIFAR-10 splits, SVHN, CIFAR-10-C (download or synthetic fallback)
# ==============================================================================
def to_input(x_uint8_hwc: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(x_uint8_hwc)).to(DEV, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    m = torch.tensor(CIFAR_MEAN, device=DEV).view(1, 3, 1, 1)
    s = torch.tensor(CIFAR_STD, device=DEV).view(1, 3, 1, 1)
    return (x - m) / s


def load_cifar(args):
    root = str(args.data_root)
    tr_aug = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])
    train_aug = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=tr_aug)
    test = torchvision.datasets.CIFAR10(root=root, train=False, download=True)
    Xtr = train_aug.data; ytr = np.asarray(train_aug.targets, dtype=np.int64)
    # disjoint splits of the 50k training images (0..44999 = training, as in v13)
    o_cal = 45000
    o_stats = o_cal + args.cal_ot
    o_val = o_stats + args.cal_stats
    o_end = min(50000, o_val + args.val_size)
    if o_val >= o_end:
        raise ValueError("calibration / validation split sizes exceed the 5000 held-out images")
    splits = {
        "cal_ot": (Xtr[o_cal:o_stats], ytr[o_cal:o_stats]),     # OT plan + REPAIR (v13: 45000..45511)
        "cal_stats": (Xtr[o_stats:o_val], ytr[o_stats:o_val]),  # kappa correlations, partner stats
        "val": (Xtr[o_val:o_end], ytr[o_val:o_end]),            # TS, T(x), logistic fit, sanity check
    }
    Xte = test.data; yte = np.asarray(test.targets, dtype=np.int64)
    test_idx = np.arange(len(yte))
    if args.test_n and args.test_n < len(yte):
        test_idx = np.sort(np.random.default_rng(args.seed + 1).choice(len(yte), args.test_n, replace=False))
    splits["test"] = (Xte[test_idx], yte[test_idx])
    splits["test_full"] = (Xte, yte)
    train_idx = range(0, args.train_subset if args.train_subset else 45000)
    use_cuda = DEV.type == "cuda"
    nw = args.num_workers if args.num_workers >= 0 else (8 if use_cuda else 0)
    g = torch.Generator(); g.manual_seed(args.seed)
    train_loader = DataLoader(Subset(train_aug, train_idx), batch_size=128, shuffle=True, generator=g,
                              num_workers=nw, pin_memory=use_cuda, persistent_workers=(nw > 0))
    return train_loader, splits


def load_svhn(args, info: dict):
    if args.svhn == "off":
        info["svhn"] = {"status": "off", "n": 0}
        return None
    try:
        fp = Path(args.data_root) / "test_32x32.mat"
        if fp.exists() and file_md5(fp) != SVHN_TEST_MD5:
            print("[SVHN] existing test_32x32.mat fails the MD5 check -> removing it")
            fp.unlink()
        if not fp.exists():
            try:  # atomic https download (.tmp + MD5 + os.replace); torchvision's own http:// URL is rejected by some networks
                download_atomic(SVHN_HTTPS_URL, fp, md5=SVHN_TEST_MD5)
            except Exception as e_dl:  # noqa: BLE001
                print(f"[SVHN] atomic https download failed ({e_dl}); trying torchvision's downloader ...")
        ds = torchvision.datasets.SVHN(root=str(args.data_root), split="test", download=not fp.exists())
        X = np.transpose(ds.data, (0, 2, 3, 1))  # [N,3,32,32] -> HWC
        if args.svhn_n and args.svhn_n < len(X):
            idx = np.sort(np.random.default_rng(args.seed + 2).choice(len(X), args.svhn_n, replace=False))
            X = X[idx]
        info["svhn"] = {"status": "ok", "n": int(len(X))}
        return np.ascontiguousarray(X)
    except Exception as e:  # noqa: BLE001
        info["svhn"] = {"status": f"unavailable: {type(e).__name__}: {e}", "n": 0}
        print(f"[WARN] SVHN unavailable -> H3 will be null. ({e})")
        return None


SYNTH_CORRUPTIONS = ["gaussian_noise", "shot_noise", "impulse_noise", "gaussian_blur",
                     "contrast", "brightness", "pixelate", "jpeg_compression"]


def _synthetic_corrupt(x: np.ndarray, name: str, sev: int, rng: np.random.Generator) -> np.ndarray:
    """Fallback re-implementation of a subset of the Hendrycks & Dietterich CIFAR corruptions.
    x: uint8 [N,32,32,3]. Severity parameters follow the CIFAR-10-C reference code where
    feasible; gaussian_blur stands in for defocus_blur; brightness is applied in RGB (not HSV)."""
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    f = x.astype(np.float32) / 255.0
    s = sev - 1
    if name == "gaussian_noise":
        f = f + rng.normal(0, [0.04, 0.06, 0.08, 0.09, 0.10][s], f.shape)
    elif name == "shot_noise":
        c = [500, 250, 100, 75, 50][s]; f = rng.poisson(f * c) / c
    elif name == "impulse_noise":
        a = [0.01, 0.02, 0.03, 0.05, 0.07][s]; u = rng.random(f.shape)
        f = np.where(u < a / 2, 0.0, np.where(u > 1 - a / 2, 1.0, f))
    elif name == "gaussian_blur":
        sig = [0.4, 0.6, 0.7, 0.8, 1.0][s]
        f = gaussian_filter(f, sigma=(0, sig, sig, 0))
    elif name == "contrast":
        c = [0.75, 0.5, 0.4, 0.3, 0.15][s]; m = f.mean(axis=(1, 2, 3), keepdims=True); f = (f - m) * c + m
    elif name == "brightness":
        f = f + [0.05, 0.1, 0.15, 0.2, 0.3][s]
    elif name in ("pixelate", "jpeg_compression"):
        out = np.empty_like(x)
        for i in range(len(x)):
            im = Image.fromarray(x[i])
            if name == "pixelate":
                k = int(32 * [0.95, 0.9, 0.85, 0.75, 0.65][s])
                im = im.resize((k, k), Image.BOX).resize((32, 32), Image.NEAREST)
            else:
                buf = io.BytesIO(); im.save(buf, "JPEG", quality=[80, 65, 58, 50, 40][s]); buf.seek(0)
                im = Image.open(buf).convert("RGB")
            out[i] = np.asarray(im)
        return out
    else:
        raise ValueError(name)
    return (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)


def _try_download_c10c(c10c_dir: Path) -> bool:
    parent = c10c_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    tar_path = parent / "CIFAR-10-C.tar"
    extract_tmp = parent / ".CIFAR-10-C.extract.tmp"
    try:
        if not (tar_path.exists() and file_md5(tar_path) == C10C_TAR_MD5):
            print(f"[C10C] downloading {C10C_URL} (~2.9 GB, MD5 {C10C_TAR_MD5}) ...")
            download_atomic(C10C_URL, tar_path, md5=C10C_TAR_MD5)
        shutil.rmtree(extract_tmp, ignore_errors=True)
        extract_tmp.mkdir(parents=True)
        with tarfile.open(tar_path) as tf:
            try:
                tf.extractall(extract_tmp, filter="data")
            except TypeError:
                tf.extractall(extract_tmp)
        src = extract_tmp / "CIFAR-10-C"
        if not (src / "labels.npy").exists():
            raise RuntimeError("archive does not contain CIFAR-10-C/labels.npy")
        if c10c_dir.exists():
            shutil.rmtree(c10c_dir)
        os.replace(src, c10c_dir)  # atomic directory move into place
        shutil.rmtree(extract_tmp, ignore_errors=True)
        tar_path.unlink(missing_ok=True)
        return (c10c_dir / "labels.npy").exists()
    except Exception as e:  # noqa: BLE001
        shutil.rmtree(extract_tmp, ignore_errors=True)
        print(f"[C10C] download failed: {type(e).__name__}: {e}")
        return False


def load_cifar10c(args, X_test_full: np.ndarray, y_test_full: np.ndarray, info: dict):
    """Returns cells (corruption, severity, X uint8, y); identical image indices in every cell."""
    if args.c10c == "off":
        info["c10c"] = {"status": "off"}
        return []
    c10c_dir = Path(args.c10c_dir) if args.c10c_dir else Path(args.data_root) / "CIFAR-10-C"
    n = min(args.c10c_per_cell, 10000)
    idx = np.sort(np.random.default_rng(args.seed + 3).choice(10000, n, replace=False))
    cells = []
    if args.c10c != "synthetic":
        have = (c10c_dir / "labels.npy").exists()
        if not have:
            have = _try_download_c10c(c10c_dir)
        if have:
            labels = np.load(c10c_dir / "labels.npy")
            for name in C10C_CORRUPTIONS:
                fp = c10c_dir / f"{name}.npy"
                if not fp.exists():
                    continue
                arr = np.load(fp, mmap_mode="r")
                for sev in range(1, 6):
                    sl = (sev - 1) * 10000 + idx
                    cells.append((name, sev, np.ascontiguousarray(arr[sl]), np.asarray(labels[sl], dtype=np.int64)))
            if cells:
                info["c10c"] = {"status": "zenodo", "dir": str(c10c_dir), "n_cells": len(cells), "per_cell": n}
                return cells
        if args.c10c == "download":
            info["c10c"] = {"status": "download failed; synthetic fallback disabled by --c10c download"}
            return []
    cache = Path(args.data_root) / f"c10c_synthetic_n{n}_seed{args.seed}.npz"
    Xb, yb = X_test_full[idx], y_test_full[idx]
    if cache.exists():
        z = np.load(cache)
        for name in SYNTH_CORRUPTIONS:
            for sev in range(1, 6):
                cells.append((name, sev, z[f"{name}_{sev}"], yb))
    else:
        store = {}
        for ci, name in enumerate(SYNTH_CORRUPTIONS):
            for sev in range(1, 6):
                xr = _synthetic_corrupt(Xb, name, sev, np.random.default_rng(args.seed * 1000 + ci * 10 + sev))
                store[f"{name}_{sev}"] = xr
                cells.append((name, sev, xr, yb))
        try:
            np.savez_compressed(cache, **store)
        except OSError:
            pass
    info["c10c"] = {"status": "synthetic_fallback", "corruptions": SYNTH_CORRUPTIONS, "n_cells": len(cells), "per_cell": n,
                    "note": "approximate re-implementation, NOT the official CIFAR-10-C files"}
    print(f"[C10C] using synthetic fallback ({len(cells)} cells x {n} images)")
    return cells


# ==============================================================================
# 5. TRAINING (as v13; bf16 configurable) & CHECKPOINTS
# ==============================================================================
def train_model(width_mult, seed, train_loader, epochs, use_bf16):
    torch.manual_seed(seed)
    model = WidthScalableCNN(width_mult=width_mult).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp = use_bf16 and DEV.type == "cuda"
    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def get_models(args, configs, train_loader):
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    models = []
    for w, s in configs:
        fp = ckpt_dir / f"cnn_w{w:.2f}_s{s}_e{args.epochs}_n{args.train_subset or 45000}.pt"
        if fp.exists() and not args.retrain:
            m = WidthScalableCNN(width_mult=w).to(DEV)
            m.load_state_dict(torch.load(fp, map_location=DEV))
            m.eval()
            print(f"  loaded checkpoint {fp.name}")
        else:
            t0 = time.time()
            m = train_model(w, s, train_loader, args.epochs, args.bf16 == "on")
            torch.save(m.state_dict(), fp)
            print(f"  trained width={w:.2f} seed={s} in {time.time() - t0:.1f}s -> {fp.name}")
        models.append(m)
    return models


# ==============================================================================
# 6. FORWARD PASSES & CONSENSUS QUANTITIES
# ==============================================================================
def run_model(model, X: np.ndarray, args, want_gaps: bool = True):
    lo, g = run_model_f32(model, X, args, want_gaps)
    return lo.astype(np.float64), ({l: v.astype(np.float64) for l, v in g.items()} if want_gaps else None)


@torch.no_grad()
def run_model_f32(model, X: np.ndarray, args, want_gaps: bool = True):
    """Forward pass in eval_bs batches; returns float32 numpy (logits, per-layer GAP activations)."""
    model.eval()
    logits, gaps = [], {l: [] for l in LAYERS}
    amp = args.bf16_eval == "on" and DEV.type == "cuda"
    for i in range(0, len(X), args.eval_bs):
        x = to_input(X[i:i + args.eval_bs])
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            lo, g, _ = model.forward_feats(x)
        logits.append(lo.float().cpu().numpy())
        if want_gaps:
            for l in LAYERS:
                gaps[l].append(g[l].float().cpu().numpy())
    out_l = np.concatenate(logits)
    out_g = {l: np.concatenate(gaps[l]) for l in LAYERS} if want_gaps else None
    return out_l, out_g


@torch.no_grad()
def pre_gap_channel_std(model, X: np.ndarray, layer: str, args, P_t: torch.Tensor | None = None):
    """Per-channel std over (images, spatial) of the post-ReLU pre-GAP map of `layer`
    (the same quantity REPAIR equalises). If P_t is given, the map is first transported:
    sum_k P_jk h_k (= partner map of model B in host coordinates)."""
    s1 = s2 = None
    cnt = 0
    for i in range(0, len(X), args.eval_bs):
        _, _, pre = model.forward_feats(to_input(X[i:i + args.eval_bs]), want_pre=True)
        h = pre[layer].double()
        if P_t is not None:
            h = torch.einsum("oi,bihw->bohw", P_t.double(), h)
        a = h.sum(dim=(0, 2, 3)); b = (h * h).sum(dim=(0, 2, 3))
        s1 = a if s1 is None else s1 + a
        s2 = b if s2 is None else s2 + b
        cnt += h.shape[0] * h.shape[2] * h.shape[3]
    mean = s1 / cnt
    var = (s2 / cnt - mean * mean).clamp_min(0.0) * cnt / max(cnt - 1, 1)
    return var.sqrt().cpu().numpy()


def consensus_kappa(P: np.ndarray, gA: np.ndarray, gB: np.ndarray):
    """kappa_j = conc_j * max(0, rho_j). Returns kappa, conc, rho, partner GAP activations."""
    row = P.sum(1)
    active_rows = row > EPS
    n_b_act = int((P.sum(0) > EPS).sum())
    Pn = np.zeros_like(P)
    Pn[active_rows] = P[active_rows] / row[active_rows, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.sum(np.where(Pn > 0, Pn * np.log(np.where(Pn > 0, Pn, 1.0)), 0.0), axis=1)
    conc = 1.0 - H / np.log(n_b_act) if n_b_act > 1 else np.ones(P.shape[0])
    conc = np.clip(np.where(active_rows, conc, 0.0), 0.0, 1.0)
    partner = gB @ P.T  # [N, C_A]: transported partner activation of each host channel
    a = gA - gA.mean(0); b = partner - partner.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    rho = np.where(den > 1e-12, (a * b).sum(0) / np.maximum(den, 1e-12), 0.0)
    kappa = conc * np.clip(rho, 0.0, 1.0)
    return kappa, conc, rho, partner


@torch.no_grad()
def provenance_delta(model_a, model_b, P_np: dict, layer: str, alpha=0.5):
    """delta_j = (||(1-a) W_A,j|| - ||a W~_B,j||) / (sum): +1 = mostly host A, -1 = mostly B."""
    P = {l: torch.tensor(P_np[l], dtype=torch.float32, device=DEV) for l in LAYERS}
    p_in = {"conv1": None, "conv2": P["conv1"], "conv3": P["conv2"]}[layer]
    w_a = (1 - alpha) * getattr(model_a, layer).weight
    w_b = alpha * _align_conv_b(getattr(model_b, layer).weight, P[layer], p_in)
    na = w_a.flatten(1).norm(dim=1).cpu().numpy(); nb = w_b.flatten(1).norm(dim=1).cpu().numpy()
    return (na - nb) / (na + nb + 1e-12)


def c_score(gap: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    h = np.abs(gap)
    den = h.sum(1)
    return np.where(den > 0, (h @ kappa) / np.maximum(den, 1e-30), 0.0)


def c_dyn_score(gap: np.ndarray, kappa: np.ndarray, mu_p: np.ndarray, sd_p: np.ndarray,
                eps: float = 1e-6, one_sided: bool = True):
    """Exploratory dynamic consensus. The partner statistics (mu_p, sd_p) are GAP-level, over images.
    GAP-of-ReLU activations are >= 0 and right-skewed with many zeros, so a symmetric z-score would
    penalise channels that are merely inactive for this input. Primary (one_sided=True):
       active_i(x) = [h_i(x) > 0]
       d_i(x)      = max(0, h_i(x) - mu_partner_i) / (sigma_partner_i + eps)   on active channels, 0 otherwise
       c_dyn(x)    = sum_i kappa_i |h_i(x)| exp(-d_i(x)) / (sum_i |h_i(x)| + eps)
    (an inactive channel has |h_i| = 0 and therefore contributes 0 to numerator and denominator; d is
    not computed for it). Secondary, logged for comparison (one_sided=False, c_dyn_sym):
       d_i(x) = |h_i(x) - mu_partner_i| / (sigma_partner_i + eps)   on all channels.
    Returns (score [N], d [N, C], active mask [N, C])."""
    h = np.abs(gap)
    active = gap > 0
    den = sd_p[None, :] + eps
    if one_sided:
        d = np.where(active, np.maximum(gap - mu_p[None, :], 0.0) / den, 0.0)
    else:
        d = np.abs(gap - mu_p[None, :]) / den
    return (h * np.exp(-d)) @ kappa / (h.sum(1) + eps), d, active


def d_prov_score(gap: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Exploratory per-input provenance: sum_j delta_j |h_j| / sum_j |h_j| in [-1, 1]
    (+1: the input runs through host-A-dominated channels, -1: through satellite-B-dominated ones).
    Not oriented as a confidence score (sign of any AUROC is not assumed)."""
    h = np.abs(gap)
    den = h.sum(1)
    return np.where(den > 0, (h @ delta) / np.maximum(den, 1e-30), 0.0)


def fit_mahalanobis(feats: np.ndarray, labels: np.ndarray, n_classes: int = 10):
    """Class-conditional Gaussians with ONE tied covariance (Lee et al. 2018, arXiv:1807.03888) on the
    conv3 GAP features of the merged model, fit on the cal_stats split (the same N = 2000 images that give
    mu_p / sigma_p of c_dyn). Class means from the true labels; tied covariance
       Sigma = (1/n) sum_k (f_k - mu_y_k)(f_k - mu_y_k)^T
       Sigma_reg = Sigma + lambda I,   lambda = 1e-3 * tr(Sigma) / C   (C = number of channels, dead ones included)
    The precision is obtained by a linear solve; if that fails (singular), pinv(Sigma_reg, rcond=1e-5)."""
    n, d = feats.shape
    glob = feats.mean(0)
    mus = np.stack([feats[labels == k].mean(0) if np.any(labels == k) else glob for k in range(n_classes)])
    xc = feats - mus[labels]
    sigma = xc.T @ xc / n
    lam = 1e-3 * float(np.trace(sigma)) / d
    sigma_reg = sigma + lam * np.eye(d)
    used_pinv = False
    try:
        prec = np.linalg.solve(sigma_reg, np.eye(d))
        if not np.all(np.isfinite(prec)):
            raise np.linalg.LinAlgError("non-finite precision")
    except np.linalg.LinAlgError:
        prec = np.linalg.pinv(sigma_reg, rcond=1e-5)
        used_pinv = True
    return {"mus": mus, "prec": prec, "lambda": lam, "used_pinv": used_pinv,
            "cond": float(np.linalg.cond(sigma_reg)) if np.all(np.isfinite(sigma_reg)) else float("nan")}


def maha_score(model, feats: np.ndarray) -> np.ndarray:
    """Confidence-oriented Mahalanobis score: minus the smallest class-conditional squared distance."""
    prec, mus = model["prec"], model["mus"]
    xp = feats @ prec
    quad_x = np.sum(xp * feats, axis=1)
    mp = mus @ prec
    quad_m = np.sum(mp * mus, axis=1)
    d = quad_x[:, None] - 2.0 * (xp @ mus.T) + quad_m[None, :]
    return -d.min(axis=1)


def score_bundle(logits, gaps, logitsA, logitsB, kappas, cdyn_stats, T_ts, tx_params, logit_model, delta3, maha_model):
    """All per-input scores, oriented so that higher = more confident / more in-distribution."""
    p = softmax_np(logits)
    out = {
        "msp": p.max(1),
        "neg_entropy": np.sum(p * np.log(np.clip(p, 1e-30, 1)), axis=1),
        "energy": logsumexp(logits, axis=1),           # = -E(x), Liu et al. 2020
        "msp_ts": softmax_np(logits / T_ts).max(1),
    }
    for l in LAYERS:
        out[f"c_{l}"] = c_score(gaps[l], kappas[l])
    out["c"] = out[f"c_{PRIMARY_LAYER}"]
    out["c_multi"] = np.mean([out[f"c_{l}"] for l in LAYERS], axis=0)
    out["c_dyn"] = c_dyn_score(gaps[PRIMARY_LAYER], kappas[PRIMARY_LAYER], cdyn_stats["mu_p"], cdyn_stats["sd_p"])[0]
    out["c_dyn_sym"] = c_dyn_score(gaps[PRIMARY_LAYER], kappas[PRIMARY_LAYER], cdyn_stats["mu_p"], cdyn_stats["sd_p"],
                                   one_sided=False)[0]
    # control: identical one-sided deviation term but kappa_i = 1 for all channels (no OT-plan information)
    out["c_dyn_unif"] = c_dyn_score(gaps[PRIMARY_LAYER], np.ones_like(kappas[PRIMARY_LAYER]), cdyn_stats["mu_p"],
                                    cdyn_stats["sd_p"])[0]
    out["d_prov"] = d_prov_score(gaps[PRIMARY_LAYER], delta3)
    out["maha"] = maha_score(maha_model, gaps[PRIMARY_LAYER])
    T0, eta = tx_params
    out["msp_tx"] = softmax_np(logits / (T0 * np.exp(-eta * out["c"]))[:, None]).max(1)
    out["msp_plus_c"] = predict_logistic(logit_model, np.column_stack([out["msp"], out["c"]]))
    pA, pB = softmax_np(logitsA), softmax_np(logitsB)
    pm = 0.5 * (pA + pB)

    def ent(q):
        return -np.sum(q * np.log(np.clip(q, 1e-30, 1)), axis=1)
    out["ens_msp"] = pm.max(1)
    out["ens_neg_js"] = -(ent(pm) - 0.5 * (ent(pA) + ent(pB)))
    return out


ERR_SIGNALS = ["msp", "neg_entropy", "energy", "msp_ts", "msp_tx", "c", "c_conv1", "c_conv2", "c_multi",
               "c_dyn", "c_dyn_sym", "c_dyn_unif", "d_prov", "maha", "msp_plus_c", "ens_msp", "ens_neg_js"]


# ==============================================================================
# 6b. BASE-MODEL CACHE (logits / GAP activations of the 12 base models are pair-independent)
# ==============================================================================
class BaseCache:
    """Caches, once before the pair loop, everything that depends only on a base model and an eval set:
       - logits (float32, CPU) on test, SVHN and every CIFAR-10-C cell  (ensemble reference),
       - GAP activations (float32, CPU) on the cal_stats split           (kappa, partner statistics),
       - normalised calibration activations on cal_ot                    (Sinkhorn plans).
    Values are stored exactly as the non-cached path produces them (float32 -> float64 on retrieval),
    so cached and non-cached results are bit-identical. enabled=False (--no-cache) recomputes every time.
    Rough RAM: 12 models x (170k images x 10 logits x 4 B ~ 6.8 MB + gaps/acts ~ 4 MB) ~ 0.13 GB."""

    def __init__(self, enabled, args, models, splits, data_eval, cal_ot_t):
        self.enabled, self.args, self.models = enabled, args, models
        self.logit_store, self.gap_store, self.act_store = {}, {}, {}
        self.nbytes = 0
        if not enabled:
            return
        t0 = time.time()
        sets = {"test": splits["test"][0]}
        if data_eval["svhn"] is not None:
            sets["svhn"] = data_eval["svhn"]
        for ci, (_, _, x, _) in enumerate(data_eval["c10c"]):
            sets[("c10c", ci)] = x
        Xs = splits["cal_stats"][0]
        for i, m in enumerate(models):
            for key, X in sets.items():
                lo, _ = run_model_f32(m, X, args, want_gaps=False)
                self.logit_store[(i, key)] = lo
                self.nbytes += lo.nbytes
            _, g = run_model_f32(m, Xs, args, want_gaps=True)
            self.gap_store[i] = g
            self.nbytes += sum(v.nbytes for v in g.values())
            self.act_store[i] = m.extract_layer_activations(cal_ot_t, center=False)
            self.nbytes += sum(v.nbytes + msk.nbytes for v, msk in self.act_store[i].values())
        print(f"[cache] base-model cache built: {len(models)} models, {len(sets)} eval sets, "
              f"{self.nbytes / 1e6:.1f} MB RAM, {time.time() - t0:.1f}s")

    def logits(self, i, key, X):
        if self.enabled:
            return self.logit_store[(i, key)].astype(np.float64)
        return run_model(self.models[i], X, self.args, want_gaps=False)[0]

    def stats_gaps(self, i, Xs):
        if self.enabled:
            return {l: v.astype(np.float64) for l, v in self.gap_store[i].items()}
        return run_model(self.models[i], Xs, self.args)[1]

    def cal_ot_acts(self, i, cal_ot_t):
        if self.enabled:
            return self.act_store[i]
        return self.models[i].extract_layer_activations(cal_ot_t, center=False)


# ==============================================================================
# 7. PER-PAIR EVALUATION
# ==============================================================================
def _perm_p(perm_vals, obs) -> float:
    perm_vals = np.asarray(perm_vals, dtype=np.float64)
    perm_vals = perm_vals[np.isfinite(perm_vals)]
    if not np.isfinite(obs) or perm_vals.size == 0:
        return float("nan")
    return float((1 + np.sum(perm_vals >= obs)) / (1 + perm_vals.size))


def evaluate_pair(args, models, accs, idx_a, idx_b, configs, splits, cal_ot_t, data_eval, rng_seed, cache):
    mA, mB = models[idx_a], models[idx_b]
    rec = {"host_idx": idx_a, "sat_idx": idx_b, "host_width": configs[idx_a][0], "sat_width": configs[idx_b][0],
           "host_seed": configs[idx_a][1], "sat_seed": configs[idx_b][1],
           "width_diff": abs(configs[idx_a][0] - configs[idx_b][0]),
           "host_acc": accs[idx_a], "sat_acc": accs[idx_b], "repair": args.repair}
    # --- OT plans exactly as in v13 (uncentred, active channels only, reg 0.05) ---
    actA = cache.cal_ot_acts(idx_a, cal_ot_t)
    actB = cache.cal_ot_acts(idx_b, cal_ot_t)
    P, ot = {}, {}
    for l in LAYERS:
        P[l], ot[l] = log_sinkhorn_active_only(actA[l][0], actB[l][0], actA[l][1], actB[l][1], reg=args.sinkhorn_reg)
        rec[f"ot_{l}"] = ot[l]
    rec["ot_cost"] = safe_nanmean([ot[l] for l in LAYERS])
    merged_raw = soft_ot_merge_cnns(mA, mB, P)
    merged_rep, newly_dead = apply_repair_rescaling(merged_raw, mA, mB, P, cal_ot_t)
    rec["newly_dead_rate_mean"] = newly_dead["mean"]
    M = merged_rep if args.repair == "on" else merged_raw

    # --- kappa / delta on the calibration-statistics split (base-model GAPs come from the cache) ---
    Xs, _ = splits["cal_stats"]
    gA = cache.stats_gaps(idx_a, Xs)
    gB = cache.stats_gaps(idx_b, Xs)
    _, gM = run_model(M, Xs, args)
    kappas, deltas = {}, {}
    partner3 = None
    for l in LAYERS:
        k, conc, rho, partner = consensus_kappa(P[l], gA[l], gB[l])
        kappas[l] = k
        dl = provenance_delta(mA, mB, P, l)
        deltas[l] = dl
        rec[f"kappa_mean_{l}"] = float(k.mean()); rec[f"kappa_std_{l}"] = float(k.std())
        rec[f"conc_mean_{l}"] = float(conc.mean()); rec[f"rho_mean_{l}"] = float(rho.mean())
        rec[f"delta_mean_{l}"] = float(dl.mean()); rec[f"delta_std_{l}"] = float(dl.std())
        rec[f"corr_kappa_absdelta_{l}"] = _pearson_corr(k, np.abs(dl)) if (k.std() > 0 and dl.std() > 0) else float("nan")
        if l == PRIMARY_LAYER:
            partner3 = partner
    k3, delta3 = kappas[PRIMARY_LAYER], deltas[PRIMARY_LAYER]

    # --- c_dyn partner statistics in the SAME normalisation state as the evaluated layer ---
    # REPAIR is purely multiplicative per channel, so mapping the transported partner map with
    # s_i = sigma^pre_eval,i / sigma^pre_partner,i is exactly the equivalent REPAIR rescaling.
    # (mu_p, sd_p) are GAP-level statistics over the cal_stats images, i.e. the same quantity as h_i(x).
    P3 = torch.tensor(P[PRIMARY_LAYER], dtype=torch.float32, device=DEV)
    sd_eval_pre = pre_gap_channel_std(M, Xs, PRIMARY_LAYER, args)
    sd_part_pre = pre_gap_channel_std(mB, Xs, PRIMARY_LAYER, args, P_t=P3)
    scale = np.where(sd_part_pre > 1e-6, sd_eval_pre / np.maximum(sd_part_pre, 1e-12), 0.0)
    mapped = partner3 * scale[None, :]
    ddof = 1 if len(mapped) > 1 else 0
    cdyn_stats = {"mu_p": mapped.mean(0), "sd_p": mapped.std(0, ddof=ddof)}
    unmapped = {"mu_p": partner3.mean(0), "sd_p": partner3.std(0, ddof=ddof)}
    gm3 = gM[PRIMARY_LAYER]
    rec["merged_gap_mean_conv3"] = float(gm3.mean())
    rec["partner_mapped_gap_mean_conv3"] = float(cdyn_stats["mu_p"].mean())
    rec["partner_unmapped_gap_mean_conv3"] = float(unmapped["mu_p"].mean())
    # REPAIR-consistency diagnostic: mean(mu_p) / mean(h_merged) should be ~1 when the mapping is consistent
    rec["dyn_mu_ratio_mapped"] = float(cdyn_stats["mu_p"].mean() / max(gm3.mean(), 1e-12))
    rec["dyn_mu_ratio_unmapped"] = float(unmapped["mu_p"].mean() / max(gm3.mean(), 1e-12))

    def d_diag(gap, st):
        """(mean one-sided d over ACTIVE entries of alive channels, mean standardised shift,
            mean symmetric d over all entries of alive channels, fraction of active entries)."""
        alive = st["sd_p"] > 1e-6
        if not alive.any():
            return float("nan"), float("nan"), float("nan"), float("nan")
        _, d1, act = c_dyn_score(gap, k3, st["mu_p"], st["sd_p"], one_sided=True)
        _, d2, _ = c_dyn_score(gap, k3, st["mu_p"], st["sd_p"], one_sided=False)
        a = act[:, alive]
        d1m = float(d1[:, alive][a].mean()) if a.any() else float("nan")
        shift = (gap.mean(0) - st["mu_p"]) / (st["sd_p"] + 1e-6)
        return d1m, float(np.mean(shift[alive])), float(d2[:, alive].mean()), float(a.mean())

    rec["dyn_mean_d_cal"], rec["dyn_shift_cal"], rec["dyn_mean_d_sym_cal"], _ = d_diag(gm3, cdyn_stats)
    rec["dyn_partner_scale_median"] = float(np.median(scale[scale > 0])) if (scale > 0).any() else float("nan")

    # --- fits on the clean validation split (TS, T(x), logistic MSP+c) + c_dyn sanity check ---
    Xv, yv = splits["val"]
    lv, gv = run_model(M, Xv, args)
    (rec["dyn_mean_d_val"], rec["dyn_shift_val"], rec["dyn_mean_d_sym_val"],
     rec["dyn_active_frac_val"]) = d_diag(gv[PRIMARY_LAYER], cdyn_stats)
    (rec["dyn_mean_d_val_unmapped"], rec["dyn_shift_val_unmapped"],
     rec["dyn_mean_d_sym_val_unmapped"], _) = d_diag(gv[PRIMARY_LAYER], unmapped)
    rec["dyn_sanity_ok"] = bool(np.isfinite(rec["dyn_mean_d_val"]) and rec["dyn_mean_d_val"] <= args.dyn_d_max
                                and abs(rec["dyn_shift_val"]) <= args.dyn_shift_max)
    T_ts = fit_temperature(lv, yv)
    c_val = c_score(gv[PRIMARY_LAYER], k3)
    tx = fit_input_temperature(lv, yv, c_val)
    corr_v = (lv.argmax(1) == yv).astype(np.float64)
    logit_model = fit_logistic(np.column_stack([softmax_np(lv).max(1), c_val]), corr_v)
    rec["T_ts"] = T_ts
    rec["tx_T0"], rec["tx_eta"] = tx
    rec["logit_w_msp"], rec["logit_w_c"] = float(logit_model["w"][1]), float(logit_model["w"][2])
    rec["merged_acc_val"] = float(corr_v.mean() * 100)
    maha_model = fit_mahalanobis(gm3, splits["cal_stats"][1])  # tied-covariance Mahalanobis, fit on cal_stats
    rec["maha_lambda"] = maha_model["lambda"]; rec["maha_used_pinv"] = bool(maha_model["used_pinv"])
    rec["maha_cond"] = maha_model["cond"]

    def bundle(X, key):
        lo, g = run_model(M, X, args)  # only the merged model is evaluated inside the pair loop
        la = cache.logits(idx_a, key, X)
        lb = cache.logits(idx_b, key, X)
        return lo, g, score_bundle(lo, g, la, lb, kappas, cdyn_stats, T_ts, tx, logit_model, delta3, maha_model)

    rng = np.random.default_rng(rng_seed)
    kperm = np.stack([rng.permutation(k3) for _ in range(args.n_perm)], axis=1)  # [C, n_perm]

    def perm_scores(g3):
        h = np.abs(g3)
        return (h @ kperm) / np.maximum(h.sum(1, keepdims=True), 1e-30)

    def cv(x):
        return float(np.std(x) / np.mean(x)) if np.mean(x) > 0 else float("nan")

    # --- H1: clean CIFAR-10 test ---
    Xt, yt = splits["test"]
    lt, gt, st = bundle(Xt, "test")
    corr_t = lt.argmax(1) == yt
    rec["merged_acc_test"] = float(corr_t.mean() * 100)
    for s in ERR_SIGNALS:
        rec[f"clean_auroc_{s}"] = auroc(corr_t, st[s])
        rec[f"clean_aurc_{s}"] = aurc(corr_t, st[s])
    pa = auroc(corr_t, perm_scores(gt[PRIMARY_LAYER]))
    rec["clean_auroc_c_perm_mean"] = safe_nanmean(pa)
    rec["clean_auroc_c_perm_p"] = _perm_p(pa, rec["clean_auroc_c"])
    c = st["c"]
    rec["c_mean_test"] = float(c.mean()); rec["c_std_test"] = float(c.std())
    rec["c_cv_test"] = cv(c)
    rec["c_dyn_cv_test"] = cv(st["c_dyn"])
    rec["c_dyn_sym_cv_test"] = cv(st["c_dyn_sym"])
    rec["c_dyn_unif_cv_test"] = cv(st["c_dyn_unif"])
    rec["corr_cdyn_cdynunif_spearman"] = partial_spearman_stat(st["c_dyn"], st["c_dyn_unif"], []) if st["c_dyn"].std() > 0 and st["c_dyn_unif"].std() > 0 else float("nan")
    rec["d_prov_mean_test"] = float(st["d_prov"].mean()); rec["d_prov_std_test"] = float(st["d_prov"].std())
    rec["corr_c_msp_spearman"] = partial_spearman_stat(c, st["msp"], []) if c.std() > 0 else float("nan")
    rec["clean_nll_none"] = nll_np(lt, yt); rec["clean_ece_none"] = ece_score(softmax_np(lt), yt)
    rec["clean_nll_ts"] = nll_np(lt / T_ts, yt); rec["clean_ece_ts"] = ece_score(softmax_np(lt / T_ts), yt)
    Tx = (tx[0] * np.exp(-tx[1] * c))[:, None]
    rec["clean_nll_tx"] = nll_np(lt / Tx, yt); rec["clean_ece_tx"] = ece_score(softmax_np(lt / Tx), yt)
    pooled = {"clean": {"c": c, "msp": st["msp"], "correct": corr_t}}

    # --- H2: CIFAR-10-C, streamed cell by cell (keeps RAM flat; per-cell scores are discarded) ---
    cells_out = []
    cells = data_eval["c10c"]
    if cells:
        n_tot = int(sum(len(x) for _, _, x, _ in cells))
        sub = np.sort(np.random.default_rng(rng_seed + 7).choice(n_tot, min(n_tot, args.pooled_c10c_n), replace=False))
        off = 0
        perm_cell, pool_c, pool_m, pool_y = [], [], [], []
        agg = {f"{m}_{s}": [] for m in ("auroc", "aurc") for s in ERR_SIGNALS}
        n_ok, sum_c = 0, 0.0
        for ci, (name, sev, x, y) in enumerate(cells):
            lc, gc, sc = bundle(x, ("c10c", ci))
            corr_c = lc.argmax(1) == y
            cr = {"corruption": name, "severity": sev, "acc": float(corr_c.mean() * 100)}
            for s in ERR_SIGNALS:
                cr[f"auroc_{s}"] = auroc(corr_c, sc[s]); cr[f"aurc_{s}"] = aurc(corr_c, sc[s])
                agg[f"auroc_{s}"].append(cr[f"auroc_{s}"]); agg[f"aurc_{s}"].append(cr[f"aurc_{s}"])
            perm_cell.append(auroc(corr_c, perm_scores(gc[PRIMARY_LAYER])))
            cr["c_mean"] = float(sc["c"].mean())
            cells_out.append(cr)
            n_ok += int(corr_c.sum()); sum_c += float(sc["c"].sum())
            loc = sub[(sub >= off) & (sub < off + len(x))] - off
            pool_c.append(sc["c"][loc]); pool_m.append(sc["msp"][loc]); pool_y.append(corr_c[loc])
            off += len(x)
        for k, v in agg.items():
            rec[f"c10c_{k}"] = safe_nanmean(v)
        pcs = np.stack(perm_cell)
        pm = np.array([safe_nanmean(pcs[:, q]) for q in range(pcs.shape[1])])
        rec["c10c_auroc_c_perm_mean"] = safe_nanmean(pm)
        rec["c10c_auroc_c_perm_p"] = _perm_p(pm, rec["c10c_auroc_c"])
        rec["c10c_acc_mean"] = float(n_ok / n_tot * 100)
        rec["c10c_mean_c"] = float(sum_c / n_tot)
        pooled["c10c"] = {"c": np.concatenate(pool_c), "msp": np.concatenate(pool_m), "correct": np.concatenate(pool_y)}

    # --- H3: SVHN OOD (ID = clean CIFAR-10 test) ---
    Xo = data_eval["svhn"]
    if Xo is not None:
        _, go, so = bundle(Xo, "svhn")
        lab = np.r_[np.ones(len(yt), bool), np.zeros(len(Xo), bool)]
        for s in ERR_SIGNALS:
            rec[f"svhn_auroc_{s}"] = auroc(lab, np.r_[st[s], so[s]])
            rec[f"svhn_fpr95_{s}"] = fpr_at_95_tpr(st[s], so[s])
        pp = auroc(lab, np.vstack([perm_scores(gt[PRIMARY_LAYER]), perm_scores(go[PRIMARY_LAYER])]))
        rec["svhn_auroc_c_perm_mean"] = safe_nanmean(pp)
        rec["svhn_auroc_c_perm_p"] = _perm_p(pp, rec["svhn_auroc_c"])
        rec["svhn_mean_c"] = float(so["c"].mean())
        rec["svhn_mean_d_prov"] = float(so["d_prov"].mean())
        _, d_o, act_o = c_dyn_score(go[PRIMARY_LAYER], k3, cdyn_stats["mu_p"], cdyn_stats["sd_p"], one_sided=True)
        alive = cdyn_stats["sd_p"] > 1e-6
        a_o = act_o[:, alive]
        rec["svhn_mean_d_dyn"] = float(d_o[:, alive][a_o].mean()) if a_o.any() else float("nan")
    return rec, cells_out, pooled


# ==============================================================================
# 8. AGGREGATION ACROSS PAIRS (preregistered families)
# ==============================================================================
# (test name, metric of the c-signal, metric of the baseline, higher_is_better)
# delta is oriented so that POSITIVE = c-signal better than baseline.
FAMILIES = {
    "H1_clean_error_detection": [
        ("H1a_auroc_c_vs_msp", "clean_auroc_c", "clean_auroc_msp", True),
        ("H1b_aurc_c_vs_msp", "clean_aurc_c", "clean_aurc_msp", False),
    ],
    "H2_c10c_error_detection": [
        ("H2a_auroc_c_vs_msp", "c10c_auroc_c", "c10c_auroc_msp", True),
        ("H2b_aurc_c_vs_msp", "c10c_aurc_c", "c10c_aurc_msp", False),
        ("H2c_auroc_mspc_vs_msp", "c10c_auroc_msp_plus_c", "c10c_auroc_msp", True),
        ("H2d_aurc_mspc_vs_msp", "c10c_aurc_msp_plus_c", "c10c_aurc_msp", False),
    ],
    "H3_svhn_ood": [
        ("H3a_auroc_c_vs_msp", "svhn_auroc_c", "svhn_auroc_msp", True),
        ("H3b_auroc_c_vs_energy", "svhn_auroc_c", "svhn_auroc_energy", True),
        ("H3c_fpr95_c_vs_msp", "svhn_fpr95_c", "svhn_fpr95_msp", False),
        ("H3d_fpr95_c_vs_energy", "svhn_fpr95_c", "svhn_fpr95_energy", False),
    ],
    "C_perm_control": [
        ("Ca_clean_auroc_c_vs_perm", "clean_auroc_c", "clean_auroc_c_perm_mean", True),
        ("Cb_c10c_auroc_c_vs_perm", "c10c_auroc_c", "c10c_auroc_c_perm_mean", True),
        ("Cc_svhn_auroc_c_vs_perm", "svhn_auroc_c", "svhn_auroc_c_perm_mean", True),
    ],
}
PERM_FOR = {"H1": "Ca_clean_auroc_c_vs_perm", "H2": "Cb_c10c_auroc_c_vs_perm", "H3": "Cc_svhn_auroc_c_vs_perm"}
EXPLORATORY = [
    # kappa added value (delta > 0: kappa-weighted c_dyn better than the kappa = 1 control c_dyn_unif)
    ("E_clean_auroc_cdyn_vs_unif", "clean_auroc_c_dyn", "clean_auroc_c_dyn_unif", True),
    ("E_clean_aurc_cdyn_vs_unif", "clean_aurc_c_dyn", "clean_aurc_c_dyn_unif", False),
    ("E_c10c_auroc_cdyn_vs_unif", "c10c_auroc_c_dyn", "c10c_auroc_c_dyn_unif", True),
    ("E_c10c_aurc_cdyn_vs_unif", "c10c_aurc_c_dyn", "c10c_aurc_c_dyn_unif", False),
    ("E_svhn_auroc_cdyn_vs_unif", "svhn_auroc_c_dyn", "svhn_auroc_c_dyn_unif", True),
    ("E_clean_auroc_cdyn_vs_maha", "clean_auroc_c_dyn", "clean_auroc_maha", True),
    ("E_c10c_auroc_cdyn_vs_maha", "c10c_auroc_c_dyn", "c10c_auroc_maha", True),
    ("E_svhn_auroc_cdyn_vs_maha", "svhn_auroc_c_dyn", "svhn_auroc_maha", True),
    ("E_clean_auroc_c_vs_maha", "clean_auroc_c", "clean_auroc_maha", True),
    ("E_c10c_auroc_c_vs_maha", "c10c_auroc_c", "c10c_auroc_maha", True),
    ("E_svhn_auroc_c_vs_maha", "svhn_auroc_c", "svhn_auroc_maha", True),
    ("B_clean_auroc_maha_vs_msp", "clean_auroc_maha", "clean_auroc_msp", True),
    ("B_c10c_auroc_maha_vs_msp", "c10c_auroc_maha", "c10c_auroc_msp", True),
    ("B_svhn_auroc_maha_vs_msp", "svhn_auroc_maha", "svhn_auroc_msp", True),
    ("B_svhn_auroc_maha_vs_energy", "svhn_auroc_maha", "svhn_auroc_energy", True),
    ("E_clean_auroc_cdyn_vs_msp", "clean_auroc_c_dyn", "clean_auroc_msp", True),
    ("E_c10c_auroc_cdyn_vs_msp", "c10c_auroc_c_dyn", "c10c_auroc_msp", True),
    ("E_svhn_auroc_cdyn_vs_msp", "svhn_auroc_c_dyn", "svhn_auroc_msp", True),
    ("E_svhn_auroc_cdyn_vs_energy", "svhn_auroc_c_dyn", "svhn_auroc_energy", True),
    ("E_clean_auroc_cdynsym_vs_msp", "clean_auroc_c_dyn_sym", "clean_auroc_msp", True),
    ("E_c10c_auroc_cdynsym_vs_msp", "c10c_auroc_c_dyn_sym", "c10c_auroc_msp", True),
    ("E_svhn_auroc_cdynsym_vs_msp", "svhn_auroc_c_dyn_sym", "svhn_auroc_msp", True),
    ("E_clean_auroc_cdyn_vs_cdynsym", "clean_auroc_c_dyn", "clean_auroc_c_dyn_sym", True),
    ("E_c10c_auroc_cdyn_vs_cdynsym", "c10c_auroc_c_dyn", "c10c_auroc_c_dyn_sym", True),
    ("E_svhn_auroc_cdyn_vs_cdynsym", "svhn_auroc_c_dyn", "svhn_auroc_c_dyn_sym", True),
    ("E_clean_auroc_dprov_vs_chance", "clean_auroc_d_prov", "const:0.5", True),
    ("E_c10c_auroc_dprov_vs_chance", "c10c_auroc_d_prov", "const:0.5", True),
    ("E_svhn_auroc_dprov_vs_chance", "svhn_auroc_d_prov", "const:0.5", True),
    ("E_clean_auroc_cmulti_vs_msp", "clean_auroc_c_multi", "clean_auroc_msp", True),
    ("E_c10c_auroc_cmulti_vs_msp", "c10c_auroc_c_multi", "c10c_auroc_msp", True),
    ("E_svhn_auroc_cmulti_vs_msp", "svhn_auroc_c_multi", "svhn_auroc_msp", True),
    ("E_clean_auroc_mspc_vs_msp", "clean_auroc_msp_plus_c", "clean_auroc_msp", True),
    ("E_svhn_auroc_mspc_vs_msp", "svhn_auroc_msp_plus_c", "svhn_auroc_msp", True),
    ("E_c10c_auroc_c_vs_entropy", "c10c_auroc_c", "c10c_auroc_neg_entropy", True),
    ("E_c10c_auroc_c_vs_msp_ts", "c10c_auroc_c", "c10c_auroc_msp_ts", True),
    ("E_clean_nll_tx_vs_ts", "clean_nll_tx", "clean_nll_ts", False),
    ("E_clean_ece_tx_vs_ts", "clean_ece_tx", "clean_ece_ts", False),
    ("R_clean_auroc_ens_vs_c", "clean_auroc_ens_neg_js", "clean_auroc_c", True),
    ("R_c10c_auroc_ens_vs_c", "c10c_auroc_ens_neg_js", "c10c_auroc_c", True),
    ("R_svhn_auroc_ens_vs_c", "svhn_auroc_ens_neg_js", "svhn_auroc_c", True),
]


def _stable_seed(name: str) -> int:
    import zlib
    return zlib.crc32(name.encode("utf-8")) & 0x7FFFFFFF


def _col(records, key):
    if key.startswith("const:"):  # constant reference value, e.g. chance-level AUROC 0.5
        return np.full(len(records), float(key[6:]))
    return np.array([np.nan if r.get(key) is None else r.get(key) for r in records], dtype=np.float64)


def _delta(records, a, b, hib):
    va, vb = _col(records, a), _col(records, b)
    return (va - vb) if hib else (vb - va)


def _nanstat(fn, x):
    x = np.asarray(x, dtype=np.float64)
    return float(fn(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan")


def aggregate(records, pairs, n_models, pooled_list, args):
    out = {"confirmatory": {}, "controls": {}, "exploratory": {}, "descriptives": {}}
    for fam, tests in FAMILIES.items():
        rows = []
        for name, a, b, hib in tests:
            res = paired_test(_delta(records, a, b, hib), pairs, n_models, args.n_boot, seed=_stable_seed(name))
            res.update({"c_metric": a, "baseline_metric": b, "positive_delta_means": "c-signal better",
                        "mean_c_metric": safe_nanmean(_col(records, a)), "mean_baseline_metric": safe_nanmean(_col(records, b))})
            rows.append((name, res))
        for (name, res), ph in zip(rows, holm_adjust([r["p_wilcoxon"] for _, r in rows])):
            res["p_holm"] = ph
            res["significant_holm_0.05"] = bool(np.isfinite(ph) and ph < 0.05)
            out["confirmatory" if fam.startswith("H") else "controls"].setdefault(fam, {})[name] = res
    rows = []
    for name, a, b, hib in EXPLORATORY:
        res = paired_test(_delta(records, a, b, hib), pairs, n_models, args.n_boot, seed=_stable_seed(name))
        res.update({"c_metric": a, "baseline_metric": b})
        rows.append((name, res))
    for (name, res), ph in zip(rows, holm_adjust([r["p_wilcoxon"] for _, r in rows])):
        res["p_holm_within_exploratory"] = ph
        out["exploratory"][name] = res

    # preregistered decision rule: supported iff Holm-significant, mean AND median delta > 0,
    # AND the matching kappa-permutation control is Holm-significant with delta > 0.
    ctrl = out["controls"].get("C_perm_control", {})
    decisions = {}
    for fam, tests in out["confirmatory"].items():
        pc = ctrl.get(PERM_FOR[fam[:2]], {})
        perm_ok = bool(pc.get("significant_holm_0.05") and (pc.get("mean_delta") or 0) > 0)
        for name, res in tests.items():
            md, med = res["mean_delta"], res["median_delta"]
            if not np.isfinite(res.get("p_holm", np.nan)):
                decisions[name] = "not evaluable"
            elif res["significant_holm_0.05"] and md > 0 and med > 0:
                decisions[name] = "supported" if perm_ok else "baseline beaten, but kappa structure not shown (perm control failed)"
            elif res["significant_holm_0.05"] and md < 0:
                decisions[name] = "c-signal significantly worse than baseline"
            else:
                decisions[name] = "not supported (null)"
    out["decisions"] = decisions

    wd = _col(records, "width_diff")
    desc = {}
    for nm, x, y, cov in [
        ("pairmean_c_vs_ot_cost__ctrl_width", _col(records, "c_mean_test"), _col(records, "ot_cost"), [wd]),
        ("pairmean_c_vs_merged_error__ctrl_width", _col(records, "c_mean_test"), 100 - _col(records, "merged_acc_test"), [wd]),
        ("dAUROC_H1_vs_ot_cost__ctrl_width", _delta(records, "clean_auroc_c", "clean_auroc_msp", True), _col(records, "ot_cost"), [wd]),
        ("dAUROC_H2_vs_ot_cost__ctrl_width", _delta(records, "c10c_auroc_c", "c10c_auroc_msp", True), _col(records, "ot_cost"), [wd]),
        ("dAUROC_H3_vs_ot_cost__ctrl_width", _delta(records, "svhn_auroc_c", "svhn_auroc_msp", True), _col(records, "ot_cost"), [wd]),
        ("dAUROC_H1_vs_width_diff", _delta(records, "clean_auroc_c", "clean_auroc_msp", True), wd, []),
        ("dAUROC_H2_vs_width_diff", _delta(records, "c10c_auroc_c", "c10c_auroc_msp", True), wd, []),
    ]:
        r, p = mantel_permutation_test(x, y, pairs, n_models, cov_vecs=cov, n_perm=args.n_mantel, seed=4242)
        desc[nm] = {"partial_spearman": r, "p_mantel": p}
    out["descriptives"]["partial_correlations"] = desc
    out["descriptives"]["risk1_c_spread"] = {
        "c_cv_test_median": _nanstat(np.median, _col(records, "c_cv_test")),
        "c_cv_test_min": _nanstat(np.min, _col(records, "c_cv_test")),
        "c_cv_test_max": _nanstat(np.max, _col(records, "c_cv_test")),
        "c_dyn_cv_test_median": _nanstat(np.median, _col(records, "c_dyn_cv_test")),
        "c_dyn_sym_cv_test_median": _nanstat(np.median, _col(records, "c_dyn_sym_cv_test")),
        "c_dyn_unif_cv_test_median": _nanstat(np.median, _col(records, "c_dyn_unif_cv_test")),
        "spearman_cdyn_vs_cdynunif_median": _nanstat(np.median, _col(records, "corr_cdyn_cdynunif_spearman")),
        "maha_lambda_median": _nanstat(np.median, _col(records, "maha_lambda")),
        "maha_cond_median": _nanstat(np.median, _col(records, "maha_cond")),
        "maha_frac_pinv": float(np.mean([bool(r.get("maha_used_pinv")) for r in records])) if records else float("nan"),
        "d_prov_mean_test_median": _nanstat(np.median, _col(records, "d_prov_mean_test")),
        "d_prov_std_test_median": _nanstat(np.median, _col(records, "d_prov_std_test")),
        "spearman_c_msp_median": _nanstat(np.median, _col(records, "corr_c_msp_spearman")),
        "kappa_mean_conv3_median": _nanstat(np.median, _col(records, "kappa_mean_conv3")),
        "kappa_std_conv3_median": _nanstat(np.median, _col(records, "kappa_std_conv3")),
    }
    out["descriptives"]["c_dyn_sanity"] = {
        "mean_d_cal_median": _nanstat(np.median, _col(records, "dyn_mean_d_cal")),
        "mean_d_val_median": _nanstat(np.median, _col(records, "dyn_mean_d_val")),
        "shift_val_median": _nanstat(np.median, _col(records, "dyn_shift_val")),
        "mean_d_val_unmapped_median": _nanstat(np.median, _col(records, "dyn_mean_d_val_unmapped")),
        "mean_d_sym_val_median": _nanstat(np.median, _col(records, "dyn_mean_d_sym_val")),
        "mean_d_sym_val_unmapped_median": _nanstat(np.median, _col(records, "dyn_mean_d_sym_val_unmapped")),
        "active_frac_val_median": _nanstat(np.median, _col(records, "dyn_active_frac_val")),
        "mu_ratio_mapped_median": _nanstat(np.median, _col(records, "dyn_mu_ratio_mapped")),
        "mu_ratio_unmapped_median": _nanstat(np.median, _col(records, "dyn_mu_ratio_unmapped")),
        "shift_val_unmapped_median": _nanstat(np.median, _col(records, "dyn_shift_val_unmapped")),
        "frac_pairs_sanity_ok": float(np.mean([bool(r.get("dyn_sanity_ok")) for r in records])) if records else float("nan"),
        "thresholds": {"mean_d_max": args.dyn_d_max, "abs_shift_max": args.dyn_shift_max},
    }
    # pooled control: global pair-level OT cost (constant within a pair) vs per-input c
    pooled = {}
    for ds in ("clean", "c10c"):
        items = [(i, p[ds]) for i, p in enumerate(pooled_list) if ds in p]
        if not items:
            continue
        corr = np.concatenate([p["correct"] for _, p in items])
        otc = np.concatenate([np.full(len(p["c"]), -(np.nan if records[i].get("ot_cost") is None else records[i]["ot_cost"])) for i, p in items])
        pooled[ds] = {
            "n": int(len(corr)),
            "auroc_c": auroc(corr, np.concatenate([p["c"] for _, p in items])),
            "auroc_msp": auroc(corr, np.concatenate([p["msp"] for _, p in items])),
            "auroc_neg_ot_cost_pair_constant": auroc(corr, otc) if np.isfinite(otc).all() else float("nan"),
            "auroc_c_pair_centered": auroc(corr, np.concatenate([p["c"] - p["c"].mean() for _, p in items])),
        }
    out["descriptives"]["pooled_vs_pair_ot_cost"] = pooled
    return out


# ==============================================================================
# 9. CLI & MAIN
# ==============================================================================
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="v14: OT merge consensus as an uncertainty / OOD signal")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU-ok run: 2 models, 1 epoch, small subsets")
    ap.add_argument("--n-models", type=int, default=None, help="use only the first k model configs")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--train-subset", type=int, default=0, help="0 = all 45000 training images")
    ap.add_argument("--repair", choices=["on", "off"], default="on",
                    help="evaluate the REPAIR-rescaled merge (on, preregistered primary) or the raw merge (off); "
                         "c_dyn partner statistics are always mapped to the evaluated layer's normalisation state")
    ap.add_argument("--bf16", choices=["on", "off"], default="on", help="bf16 autocast for training (CUDA/ROCm only)")
    ap.add_argument("--bf16-eval", choices=["on", "off"], default="off", help="bf16 autocast for evaluation passes")
    ap.add_argument("--cudnn-benchmark", choices=["on", "off"], default="on")
    ap.add_argument("--deterministic", action="store_true", help="deterministic torch algorithms (slower)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N (ROCm builds also use 'cuda')")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <script dir>/results_v14")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="default: <out-dir>/checkpoints")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--no-cache", action="store_true",
                    help="recompute base-model logits/GAPs inside every pair (slow; for the equality check only)")
    ap.add_argument("--num-workers", type=int, default=-1)
    ap.add_argument("--eval-bs", type=int, default=1024)
    ap.add_argument("--cal-ot", type=int, default=512, help="OT/REPAIR calibration images (v13: 512)")
    ap.add_argument("--cal-stats", type=int, default=2000, help="kappa / partner-statistics split")
    ap.add_argument("--val-size", type=int, default=2488, help="clean validation split (TS, T(x), logistic, sanity)")
    ap.add_argument("--test-n", type=int, default=0, help="0 = full CIFAR-10 test set")
    ap.add_argument("--svhn", choices=["on", "off"], default="on")
    ap.add_argument("--svhn-n", type=int, default=10000)
    ap.add_argument("--c10c", choices=["auto", "download", "synthetic", "off"], default="auto",
                    help="auto: use/download Zenodo CIFAR-10-C, fall back to synthetic corruptions on failure")
    ap.add_argument("--c10c-dir", type=Path, default=None)
    ap.add_argument("--c10c-per-cell", type=int, default=2000)
    ap.add_argument("--pooled-c10c-n", type=int, default=20000)
    ap.add_argument("--sinkhorn-reg", type=float, default=0.05)
    ap.add_argument("--n-perm", type=int, default=200, help="kappa permutations per pair")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-mantel", type=int, default=5000)
    ap.add_argument("--dyn-d-max", type=float, default=2.0, help="sanity threshold: mean d_i on clean val")
    ap.add_argument("--dyn-shift-max", type=float, default=1.0, help="sanity threshold: |mean standardised shift|")
    ap.add_argument("--max-pairs", type=int, default=0, help="debug only: stop after k pairs")
    args = ap.parse_args(argv)
    if args.smoke:
        args.n_models = args.n_models or 2
        args.epochs = 1 if args.epochs == 18 else args.epochs
        args.train_subset = args.train_subset or 2000
        args.cal_ot, args.cal_stats, args.val_size = 128, 256, 256
        args.test_n = args.test_n or 1000
        args.svhn_n = min(args.svhn_n, 500)
        args.c10c = "synthetic" if args.c10c == "auto" else args.c10c
        args.c10c_per_cell = min(args.c10c_per_cell, 100)
        args.n_perm, args.n_boot, args.n_mantel = 10, 200, 200
        args.eval_bs = min(args.eval_bs, 256)
    base_out = args.out_dir or DEFAULT_OUT
    args.out_dir = base_out / "smoke" if args.smoke else base_out
    return args


def _fmt(v, nd=3):
    return "null" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def main(argv=None):
    global DEV
    args = parse_args(argv)
    DEV = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if DEV.type == "cuda":
        torch.backends.cudnn.benchmark = args.cudnn_benchmark == "on" and not args.deterministic
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    set_all_seeds(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.data_root).mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    sha = file_sha256(script_path)
    t_start = time.time()
    configs = (CONFIGS_SMOKE if args.smoke else CONFIGS_FULL)[: (args.n_models or len(CONFIGS_FULL))]
    print(f"[v14] sha256={sha[:16]}... device={DEV} repair={args.repair} smoke={args.smoke} models={len(configs)}")

    info = {}
    train_loader, splits = load_cifar(args)
    Xtf, ytf = splits["test_full"]
    c10c_cells = load_cifar10c(args, Xtf, ytf, info)
    svhn = load_svhn(args, info)
    data_eval = {"c10c": c10c_cells, "svhn": svhn}

    print(f"[v14] training / loading {len(configs)} models ...")
    models = get_models(args, configs, train_loader)
    Xt, yt = splits["test"]
    cal_ot_t = to_input(splits["cal_ot"][0])
    cache = BaseCache(not args.no_cache, args, models, splits, data_eval, cal_ot_t)
    accs, model_summaries = [], []
    for mi, ((w, s), m) in enumerate(zip(configs, models)):
        lo = cache.logits(mi, "test", Xt)
        acc = float((lo.argmax(1) == yt).mean() * 100)
        accs.append(acc)
        model_summaries.append({"width_mult": w, "seed": s, "test_acc": acc})
        print(f"  model w={w:.2f} s={s}: test acc {acc:.2f}%")

    records, cells_rows, pooled_list, pairs = [], [], [], []
    n = len(models)
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            if args.max_pairs and k >= args.max_pairs:
                break
            idx_a, idx_b = (i, j) if configs[i][0] >= configs[j][0] else (j, i)
            t0 = time.time()
            rec, cells_out, pooled = evaluate_pair(args, models, accs, idx_a, idx_b, configs, splits, cal_ot_t,
                                                   data_eval, rng_seed=args.seed * 7919 + i * 100 + j, cache=cache)
            records.append({"pair_i": i, "pair_j": j, **rec})
            pairs.append((i, j))
            pooled_list.append(pooled)
            cells_rows.extend({"pair_i": i, "pair_j": j, **cr} for cr in cells_out)
            k += 1
            print(f"  pair {k:2d} ({i},{j}) host w={rec['host_width']:.2f} sat w={rec['sat_width']:.2f} | "
                  f"acc {rec['merged_acc_test']:.2f}% | clean AUROC c={_fmt(rec['clean_auroc_c'])} "
                  f"msp={_fmt(rec['clean_auroc_msp'])} | CV(c)={_fmt(rec['c_cv_test'])} | "
                  f"mean d_val={_fmt(rec['dyn_mean_d_val'], 2)} (unmapped {_fmt(rec['dyn_mean_d_val_unmapped'], 2)}; "
                  f"sym {_fmt(rec['dyn_mean_d_sym_val'], 2)}/{_fmt(rec['dyn_mean_d_sym_val_unmapped'], 2)}) | "
                  f"{time.time() - t0:.1f}s")

    agg = aggregate(records, pairs, n, pooled_list, args)
    tag = ("smoke_" if args.smoke else "") + f"repair_{args.repair}" + ("_nocache" if args.no_cache else "")
    payload = {
        "script": script_path.name, "script_version": SCRIPT_VERSION, "script_sha256": sha,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "runtime_s": time.time() - t_start,
        "device": str(DEV),
        "device_name": torch.cuda.get_device_name(DEV) if DEV.type == "cuda" else (platform.processor() or platform.machine()),
        "torch": torch.__version__, "torchvision": torchvision.__version__, "python": sys.version.split()[0],
        "args": {key: (str(v) if isinstance(v, Path) else v) for key, v in vars(args).items()},
        "data": info, "cache": {"enabled": cache.enabled, "ram_mb": cache.nbytes / 1e6},
        "models": model_summaries, "n_pairs": len(records),
        "families": {f: [t[0] for t in ts] for f, ts in FAMILIES.items()},
        "aggregate": agg, "pair_results": records,
    }
    jp = args.out_dir / f"consensus_v14_{tag}_results.json"
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(sanitize_for_json(payload), f, indent=2, allow_nan=False)
    write_csv(args.out_dir / f"consensus_v14_{tag}_pairs.csv", records)
    write_csv(args.out_dir / f"consensus_v14_{tag}_c10c_cells.csv", cells_rows)

    print("\n" + "#" * 96)
    print("CONFIRMATORY (Wilcoxon over pairs, Holm within family; positive delta = c-signal better)")
    for fam, tests in agg["confirmatory"].items():
        print(f"  {fam}")
        for name, r in tests.items():
            print(f"    {name:<26} mean delta={_fmt(r['mean_delta'], 4)}  p_holm={_fmt(r['p_holm'], 4)}  -> {agg['decisions'][name]}")
    print("EXPLORATORY kappa added value / Mahalanobis (Holm within exploratory set; positive delta = first signal better)")
    for name in ("E_clean_auroc_cdyn_vs_unif", "E_c10c_auroc_cdyn_vs_unif", "E_svhn_auroc_cdyn_vs_unif",
                 "E_clean_auroc_cdyn_vs_maha", "E_c10c_auroc_cdyn_vs_maha", "E_svhn_auroc_cdyn_vs_maha"):
        r = agg["exploratory"][name]
        print(f"    {name:<30} mean delta={_fmt(r['mean_delta'], 4)}  p_holm_expl={_fmt(r['p_holm_within_exploratory'], 4)}")
    print("MAHALANOBIS baseline (mean AUROC over pairs): " + json.dumps(sanitize_for_json({
        k: safe_nanmean(_col(records, k)) for k in ("clean_auroc_maha", "clean_auroc_msp", "c10c_auroc_maha", "c10c_auroc_msp",
                                                  "svhn_auroc_maha", "svhn_auroc_msp", "svhn_auroc_energy")})))
    print("CONTROL (kappa permutation)")
    for name, r in agg["controls"].get("C_perm_control", {}).items():
        print(f"    {name:<26} mean delta={_fmt(r['mean_delta'], 4)}  p_holm={_fmt(r['p_holm'], 4)}")
    print("c_dyn sanity :", json.dumps(sanitize_for_json(agg["descriptives"]["c_dyn_sanity"])))
    print("risk-1 spread:", json.dumps(sanitize_for_json(agg["descriptives"]["risk1_c_spread"])))
    print(f"[Export] {jp}")
    print("#" * 96)
    return payload


if __name__ == "__main__":
    main()
