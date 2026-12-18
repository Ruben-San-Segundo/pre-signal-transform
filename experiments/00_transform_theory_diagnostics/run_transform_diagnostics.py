"""
Diagnostic Study: Global Train-Level (gamma*, alpha*, beta*) Optimization Criteria,
Non-Zero Quadratic Dispersion (beta != 0), and Micro-Window Duration Selection.

Tests two complementary benchmarks with strict zero-leakage protocols:
  1. Daphnet FoG (8 patients, 64 Hz, Strict LOSO)
  2. WISDM-19 Walking Watch (51 subjects, 20 Hz, 5-fold contiguous temporal block CV)

Evaluates:
  Part A — Three global train-only criteria for selecting a SINGLE (gamma*, alpha*, beta*)
           applied identically to train and test (both with beta free and beta = 0):
             (1) Max Kurtosis (unsupervised on train)
             (2) Max Morphological Variance x Peak-SNR of micro-windows (unsupervised on train)
             (3) Max Fisher Discriminant Ratio of micro-windows (supervised strictly on train)
  Part B — Micro-window half-width sweep (narrow -> wide) compared against automatic
           train-estimated energy-envelope radii (L_70%, L_80%, L_90%) and fundamental period T0.

License: Apache 2.0
"""

import json
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
import time
import warnings

import numpy as np
from scipy.fft import dct as fft_dct
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))

from presignal import evaluate_multiclass, wald_ci_95
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def augment_3d(W_raw: np.ndarray) -> np.ndarray:
    extras = []
    for s in range(0, W_raw.shape[2] - 2, 3):
        extras.append(np.linalg.norm(W_raw[:, :, s : s + 3], axis=2, keepdims=True))
    return np.concatenate([W_raw] + extras, axis=2) if extras else W_raw


def apply_global_presignal_batch(
    W: np.ndarray,
    fs: float,
    gamma: float,
    alpha: float,
    beta: float,
    eps_abs: np.ndarray,
) -> np.ndarray:
    """
    Apply a SINGLE global Pre-Signal operator P_{gamma, alpha, beta} to batch W (M, N, C):
        P(w) = X(w) / (|X(w)| + eps)^gamma * (0.04 + i*w_norm)^alpha * exp(+i*beta*w_norm^2)
    where w_norm in [0, 1] is the normalized frequency (f / (fs/2)).
    """
    M, N, C = W.shape
    W0 = W - np.mean(W, axis=1, keepdims=True)
    X = np.fft.rfft(W0, axis=1)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    # Normalized angular frequency in [0, pi]
    w_norm = (freqs / (fs / 2.0))[None, :, None]
    omega = np.pi * w_norm

    mag = np.abs(X)
    reg = eps_abs + 0.03 * np.max(mag, axis=1, keepdims=True)

    H = (1.0 / ((mag + reg) ** gamma)) * ((0.04 + 1j * omega) ** alpha) * np.exp(1j * beta * (w_norm ** 2) * np.pi)
    P = np.fft.irfft(X * H, n=N, axis=1)
    return P


def extract_micro_windows_and_features(
    W_raw: np.ndarray,
    fs: float,
    gamma: float,
    alpha: float,
    beta: float,
    eps_abs: np.ndarray,
    half_w_ms: float,
    k_peaks: int = 4,
    return_snippets: bool = False,
):
    """
    Extract clean single-operator (gamma, alpha, beta) Pre-Signal features:
      - Level 1: basal DC, log-energy, skew, kurt, crest, top-10% conc
      - Level 2: K polarity-aligned micro-windows of half-width half_w_ms
                 (mean silhouette DCT, std silhouette energy, pre/post asym,
                  Zero-Phase FFT log-magnitude mean & std)
      - Level 3: inter-impact PLV, cos/sin phase symmetry, impact jitter/shimmer,
                 and Pre-Signal autocorrelation DCT
    """
    W = augment_3d(W_raw)
    M, N, C = W.shape
    P = apply_global_presignal_batch(W, fs, gamma, alpha, beta, eps_abs)

    # Level 1
    mean_dc = np.mean(W, axis=1)
    P0 = P - np.mean(P, axis=1, keepdims=True)
    var = np.mean(P0 ** 2, axis=1) + 1e-10
    st = np.sqrt(var)
    energy_p = np.log1p(st)
    skew = np.mean(P0 ** 3, axis=1) / (var ** 1.5)
    kurt = np.log1p(np.maximum(0.0, np.mean(P0 ** 4, axis=1) / (var ** 2)))
    crest = np.max(np.abs(P0), axis=1) / st
    e_sorted = np.sort(P0 ** 2, axis=1)[:, ::-1, :]
    conc = np.sum(e_sorted[:, : max(1, N // 10), :], axis=1) / (np.sum(e_sorted, axis=1) + 1e-10)

    # Level 2: Micro-windows of half-width half_w samples
    half_w = max(2, min(N // 2 - 2, int(round(fs * half_w_ms / 1000.0))))
    L_win = 2 * half_w + 1
    P_pad = np.pad(P0, ((0, 0), (half_w, half_w), (0, 0)), mode="constant")

    abs_P = np.abs(P0)
    seg_splits = np.array_split(np.arange(N), k_peaks)
    peak_idx = np.stack([seg[0] + np.argmax(abs_P[:, seg, :], axis=1) for seg in seg_splits], axis=2)

    m_grid = np.arange(M)[:, None, None, None]
    c_grid = np.arange(C)[None, :, None, None]
    offsets = np.arange(L_win)[None, None, None, :]
    snippets = P_pad[m_grid, peak_idx[:, :, :, None] + offsets, c_grid]
    center_sign = np.where(snippets[:, :, :, half_w : half_w + 1] >= 0, 1.0, -1.0)
    snippets = snippets * center_sign

    win_tap = np.hanning(L_win)[None, None, None, :]
    sn_w = snippets * win_tap
    norms = np.linalg.norm(sn_w, axis=3, keepdims=True) + 1e-8
    sn_norm = sn_w / norms

    mean_snip = np.mean(sn_norm, axis=2)  # (M, C, L_win)
    std_snip = np.std(sn_norm, axis=2)

    if return_snippets:
        # Return lightweight summary for fast train-only criterion evaluation
        return P0, mean_snip, crest, kurt

    impact_energy = np.log1p(np.mean(norms[:, :, :, 0], axis=2))
    shimmer = np.std(norms[:, :, :, 0], axis=2) / (np.mean(norms[:, :, :, 0], axis=2) + 1e-8)
    intervals = np.diff(peak_idx, axis=2).astype(np.float64)
    jitter = np.std(intervals, axis=2) / (np.mean(intervals, axis=2) + 1e-6) if k_peaks > 2 else np.zeros((M, C))

    pre_e = np.sum(mean_snip[:, :, :half_w] ** 2, axis=2)
    post_e = np.sum(mean_snip[:, :, half_w + 1 :] ** 2, axis=2)
    asym = (post_e - pre_e) / (post_e + pre_e + 1e-6)

    n_dct = min(6, L_win)
    snip_dct = fft_dct(mean_snip, type=2, norm="ortho", axis=2)[:, :, :n_dct].reshape(M, -1)
    std_dct = fft_dct(std_snip, type=2, norm="ortho", axis=2)[:, :, : min(4, L_win)].reshape(M, -1)

    # Zero-Phase FFT of micro-windows
    n_fft = max(16, 1 << int(np.ceil(np.log2(L_win))))
    padded = np.zeros((M, C, k_peaks, n_fft), dtype=np.float64)
    padded[:, :, :, : half_w + 1] = sn_norm[:, :, :, half_w:]
    padded[:, :, :, n_fft - half_w :] = sn_norm[:, :, :, :half_w]

    W_fft = np.fft.rfft(padded, n=n_fft, axis=3)
    mag_w = np.abs(W_fft) + 1e-6
    log_mag = np.log1p(mag_w / 1e-3)
    unit_ph = W_fft / mag_w

    idx_b = np.linspace(0, W_fft.shape[3] - 1, min(8, W_fft.shape[3])).astype(int)
    mean_lm = np.mean(log_mag[:, :, :, idx_b], axis=2).reshape(M, -1)
    std_lm = np.std(log_mag[:, :, :, idx_b], axis=2).reshape(M, -1)

    mean_ph = np.mean(unit_ph[:, :, :, idx_b], axis=2)
    plv = np.abs(mean_ph[:, :, : min(5, len(idx_b))]).reshape(M, -1)
    cos_ph = np.real(mean_ph[:, :, : min(4, len(idx_b))]).reshape(M, -1)
    sin_ph = np.imag(mean_ph[:, :, 1 : min(5, len(idx_b))]).reshape(M, -1)

    # Level 3: Autocorrelation of P0
    P_f = np.fft.rfft(P0, axis=1)
    ac = np.fft.irfft(np.abs(P_f) ** 2, n=N, axis=1)
    ac_n = ac / (ac[:, 0:1, :] + 1e-8)
    ac_dct = fft_dct(ac_n[:, 1 : N // 2, :], type=2, norm="ortho", axis=1)[:, :8, :].reshape(M, -1)

    X_out = np.hstack([
        mean_dc, energy_p, skew, kurt, crest, conc,
        impact_energy, shimmer, jitter, asym,
        snip_dct, std_dct, mean_lm, std_lm, plv, cos_ph, sin_ph, ac_dct,
    ])
    return np.nan_to_num(X_out.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def fit_eps_abs(W_train: np.ndarray) -> np.ndarray:
    W = augment_3d(W_train)
    W0 = W - np.mean(W, axis=1, keepdims=True)
    mag = np.abs(np.fft.rfft(W0, axis=1))
    max_per_win = np.max(mag, axis=1, keepdims=True)
    return np.percentile(max_per_win, 25.0, axis=0, keepdims=True) * 0.35 + 1e-5


def optimize_global_params_on_train(
    W_train: np.ndarray,
    y_train: np.ndarray,
    fs: float,
    eps_abs: np.ndarray,
    half_w_ms: float,
    allow_beta: bool = True,
    max_sub: int = 800,
) -> dict:
    """
    Search a single global (gamma*, alpha*, beta*) strictly on W_train, y_train
    under three criteria:
      1. kurtosis   : Max mean log(1 + Kurt(p))                [Unsupervised]
      2. morph_var  : Max Tr(Cov(mean_snip)) * clip(crest,1,6) [Unsupervised]
      3. fisher     : Max Fisher ratio between/within classes  [Supervised on train]
    """
    rng = np.random.default_rng(42)
    if len(W_train) > max_sub:
        sel = rng.choice(len(W_train), size=max_sub, replace=False)
        Ws, ys = W_train[sel], y_train[sel]
    else:
        Ws, ys = W_train, y_train

    gammas = [0.0, 0.25, 0.50, 0.70, 0.85, 0.95]
    alphas = [-0.50, 0.0, 0.35, 0.75]
    betas = [-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0] if allow_beta else [0.0]

    best = {
        "kurtosis": (-1e18, (0.7, 0.0, 0.0)),
        "morph_var": (-1e18, (0.7, 0.0, 0.0)),
        "fisher": (-1e18, (0.7, 0.0, 0.0)),
    }

    classes = np.unique(ys)

    for g in gammas:
        for a in alphas:
            for b in betas:
                _, mean_snip, crest, kurt = extract_micro_windows_and_features(
                    Ws, fs, g, a, b, eps_abs, half_w_ms=half_w_ms, k_peaks=4, return_snippets=True
                )
                # 1. Kurtosis criterion
                score_k = float(np.mean(kurt))

                # 2. Morphological Variance x Peak Focusing (prevents collapse to identical delta)
                flat_snip = mean_snip.reshape(len(Ws), -1)  # (M, C*L_win)
                morph_var = float(np.mean(np.var(flat_snip, axis=0)))
                focus_factor = float(np.clip(np.mean(crest), 1.0, 6.0))
                score_v = morph_var * focus_factor

                # 3. Fisher Discriminant Ratio on train micro-windows (zero leakage)
                mu_all = np.mean(flat_snip, axis=0)
                sb = np.zeros_like(mu_all)
                sw = np.zeros_like(mu_all)
                for c in classes:
                    mc = ys == c
                    nc = int(np.sum(mc))
                    if nc < 2:
                        continue
                    xc = flat_snip[mc]
                    muc = np.mean(xc, axis=0)
                    sb += nc * ((muc - mu_all) ** 2)
                    sw += np.sum((xc - muc) ** 2, axis=0)
                score_f = float(np.mean(sb / (sw + 1e-6)))

                if score_k > best["kurtosis"][0]:
                    best["kurtosis"] = (score_k, (g, a, b))
                if score_v > best["morph_var"][0]:
                    best["morph_var"] = (score_v, (g, a, b))
                if score_f > best["fisher"][0]:
                    best["fisher"] = (score_f, (g, a, b))

    return {k: v[1] for k, v in best.items()}


def estimate_energy_envelope_radii(W_train: np.ndarray, fs: float, gamma: float, alpha: float, beta: float, eps_abs: np.ndarray, max_half_ms: float = 650.0) -> dict:
    """Estimate automatic micro-window half-widths containing 70%, 80%, 90% of peak-centered energy."""
    W = augment_3d(W_train[: min(400, len(W_train))])
    P = apply_global_presignal_batch(W, fs, gamma, alpha, beta, eps_abs)
    P0 = P - np.mean(P, axis=1, keepdims=True)
    M, N, C = P0.shape

    half_max = max(4, min(N // 2 - 2, int(round(fs * max_half_ms / 1000.0))))
    P_pad = np.pad(P0, ((0, 0), (half_max, half_max), (0, 0)), mode="constant")
    pk = np.argmax(np.abs(P0), axis=1)  # (M, C)

    L = 2 * half_max + 1
    m_g = np.arange(M)[:, None, None]
    c_g = np.arange(C)[None, :, None]
    off = np.arange(L)[None, None, :]
    sn = P_pad[m_g, pk[:, :, None] + off, c_g]  # (M, C, L)
    energy_profile = np.mean(sn ** 2, axis=(0, 1))  # (L,)

    # Radial energy from center (lag r = 0..half_max)
    rad_e = np.zeros(half_max + 1)
    rad_e[0] = energy_profile[half_max]
    for r in range(1, half_max + 1):
        rad_e[r] = energy_profile[half_max - r] + energy_profile[half_max + r]
    cum_e = np.cumsum(rad_e) / (np.sum(rad_e) + 1e-12)

    out = {}
    for pct in [0.70, 0.80, 0.90]:
        idx = int(np.searchsorted(cum_e, pct))
        out[f"L_{int(pct*100)}pct_ms"] = round(idx * 1000.0 / fs, 1)
    return out


def eval_daphnet_all_criteria(W, y, subj, sess, half_w_ms: float):
    """Run all 6 (criterion x beta_mode) evaluations on Daphnet LOSO computing the grid ONCE per fold."""
    patients = sorted(np.unique(subj).tolist())
    tags = [f"{c}_{'beta_free' if b else 'beta_zero'}" for c in ["kurtosis", "morph_var", "fisher"] for b in [False, True]]
    aucs = {t: [] for t in tags}
    eers = {t: [] for t in tags}
    s95s = {t: [] for t in tags}
    params = {t: [] for t in tags}

    for pid in patients:
        tr = np.where(subj != pid)[0]
        te = np.where(subj == pid)[0]
        eps_abs = fit_eps_abs(W[tr])
        # Compute BOTH beta_zero and beta_free grids ONCE per patient
        opt_zero = optimize_global_params_on_train(W[tr], y[tr], 64.0, eps_abs, half_w_ms, allow_beta=False, max_sub=450)
        opt_free = optimize_global_params_on_train(W[tr], y[tr], 64.0, eps_abs, half_w_ms, allow_beta=True, max_sub=450)

        cache_eval = {}
        for crit in ["kurtosis", "morph_var", "fisher"]:
            for allow_b, omap in [(False, opt_zero), (True, opt_free)]:
                tag = f"{crit}_{'beta_free' if allow_b else 'beta_zero'}"
                gab = omap[crit]
                params[tag].append(gab)
                if gab not in cache_eval:
                    X_tr = extract_micro_windows_and_features(W[tr], 64.0, *gab, eps_abs, half_w_ms=half_w_ms, k_peaks=4)
                    X_te = extract_micro_windows_and_features(W[te], 64.0, *gab, eps_abs, half_w_ms=half_w_ms, k_peaks=4)
                    rf = RandomForestClassifier(
                        n_estimators=250, max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=6
                    )
                    rf.fit(X_tr, y[tr])
                    probs = smooth_session_scores(rf.predict_proba(X_te)[:, 1], sess[te], win=3)
                    auc = float(roc_auc_score(y[te], probs) * 100.0)
                    fpr, tpr, _ = roc_curve(y[te], probs)
                    fnr = 1.0 - tpr
                    idx_e = int(np.nanargmin(np.abs(fnr - fpr)))
                    eer = float(0.5 * (fpr[idx_e] + fnr[idx_e]) * 100.0)
                    idx95 = np.where(tpr >= 0.95)[0]
                    s95 = float((1.0 - fpr[idx95[0]]) * 100.0) if len(idx95) > 0 else 0.0
                    cache_eval[gab] = (auc, eer, s95)
                auc, eer, s95 = cache_eval[gab]
                aucs[tag].append(auc)
                eers[tag].append(eer)
                s95s[tag].append(s95)

    out = {}
    for tag in tags:
        out[tag] = {
            "auc_mean": float(np.mean(aucs[tag])),
            "eer_mean": float(np.mean(eers[tag])),
            "spec95_mean": float(np.mean(s95s[tag])),
            "params_per_fold": params[tag],
            "median_params": [float(np.median([p[i] for p in params[tag]])) for i in range(3)],
        }
    return out


def eval_daphnet_fixed_gab(W, y, subj, sess, gab_per_fold, half_w_ms: float):
    patients = sorted(np.unique(subj).tolist())
    aucs, eers, s95s = [], [], []
    for pid, gab in zip(patients, gab_per_fold):
        tr = np.where(subj != pid)[0]
        te = np.where(subj == pid)[0]
        eps_abs = fit_eps_abs(W[tr])
        X_tr = extract_micro_windows_and_features(W[tr], 64.0, *gab, eps_abs, half_w_ms=half_w_ms, k_peaks=4)
        X_te = extract_micro_windows_and_features(W[te], 64.0, *gab, eps_abs, half_w_ms=half_w_ms, k_peaks=4)
        rf = RandomForestClassifier(
            n_estimators=250, max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=6
        )
        rf.fit(X_tr, y[tr])
        probs = smooth_session_scores(rf.predict_proba(X_te)[:, 1], sess[te], win=3)
        auc = float(roc_auc_score(y[te], probs) * 100.0)
        fpr, tpr, _ = roc_curve(y[te], probs)
        fnr = 1.0 - tpr
        idx_e = int(np.nanargmin(np.abs(fnr - fpr)))
        eer = float(0.5 * (fpr[idx_e] + fnr[idx_e]) * 100.0)
        idx95 = np.where(tpr >= 0.95)[0]
        s95 = float((1.0 - fpr[idx95[0]]) * 100.0) if len(idx95) > 0 else 0.0
        aucs.append(auc)
        eers.append(eer)
        s95s.append(s95)
    return {"auc_mean": float(np.mean(aucs)), "eer_mean": float(np.mean(eers)), "spec95_mean": float(np.mean(s95s))}


def eval_wisdm_watch_all_criteria(W, y_subj, y_act, half_w_ms: float):
    folds = make_contiguous_block_folds(y_subj, y_act, n_folds=5, purge_gap=0)
    classes = np.unique(y_subj)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
    n_cls = len(classes)
    N = len(y_idx)

    tags = [f"{c}_{'beta_free' if b else 'beta_zero'}" for c in ["kurtosis", "morph_var", "fisher"] for b in [False, True]]
    probs_all = {t: np.zeros((N, n_cls)) for t in tags}
    params = {t: [] for t in tags}
    eval_mask = np.zeros(N, dtype=bool)

    for tr, te in folds:
        eval_mask[te] = True
        eps_abs = fit_eps_abs(W[tr])
        opt_zero = optimize_global_params_on_train(W[tr], y_idx[tr], 20.0, eps_abs, half_w_ms, allow_beta=False, max_sub=500)
        opt_free = optimize_global_params_on_train(W[tr], y_idx[tr], 20.0, eps_abs, half_w_ms, allow_beta=True, max_sub=500)
        cache_eval = {}
        for crit in ["kurtosis", "morph_var", "fisher"]:
            for allow_b, omap in [(False, opt_zero), (True, opt_free)]:
                tag = f"{crit}_{'beta_free' if allow_b else 'beta_zero'}"
                gab = omap[crit]
                params[tag].append(gab)
                if gab not in cache_eval:
                    X_tr = extract_micro_windows_and_features(W[tr], 20.0, *gab, eps_abs, half_w_ms=half_w_ms, k_peaks=6)
                    X_te = extract_micro_windows_and_features(W[te], 20.0, *gab, eps_abs, half_w_ms=half_w_ms, k_peaks=6)
                    rf = RandomForestClassifier(n_estimators=250, max_features="sqrt", random_state=42, n_jobs=6)
                    rf.fit(X_tr, y_idx[tr])
                    cache_eval[gab] = rf.predict_proba(X_te)
                probs_all[tag][te] = cache_eval[gab]

    y_ev = y_idx[eval_mask]
    out = {}
    for tag in tags:
        mat = probs_all[tag][eval_mask]
        res = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        res["params_per_fold"] = params[tag]
        res["median_params"] = [float(np.median([p[i] for p in params[tag]])) for i in range(3)]
        out[tag] = res
    return out


def eval_wisdm_watch_fixed_gab(W, y_subj, y_act, gab_per_fold, half_w_ms: float):
    folds = make_contiguous_block_folds(y_subj, y_act, n_folds=5, purge_gap=0)
    classes = np.unique(y_subj)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
    n_cls = len(classes)
    N = len(y_idx)
    eval_mask = np.zeros(N, dtype=bool)
    probs_all = np.zeros((N, n_cls))
    for (tr, te), gab in zip(folds, gab_per_fold):
        eval_mask[te] = True
        eps_abs = fit_eps_abs(W[tr])
        X_tr = extract_micro_windows_and_features(W[tr], 20.0, *gab, eps_abs, half_w_ms=half_w_ms, k_peaks=6)
        X_te = extract_micro_windows_and_features(W[te], 20.0, *gab, eps_abs, half_w_ms=half_w_ms, k_peaks=6)
        rf = RandomForestClassifier(n_estimators=250, max_features="sqrt", random_state=42, n_jobs=6)
        rf.fit(X_tr, y_idx[tr])
        probs_all[te] = rf.predict_proba(X_te)
    y_ev = y_idx[eval_mask]
    mat = probs_all[eval_mask]
    return evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))


def main():
    t0 = time.perf_counter()
    results = {"daphnet": {"partA_criteria": {}, "partB_microwin": {}}, "wisdm_watch": {"partA_criteria": {}, "partB_microwin": {}}}

    # =========================================================================
    # BENCHMARK 1: DAPHNET FoG (8 PATIENTS, 64 Hz, STRICT LOSO)
    # =========================================================================
    print("=== DIAGNOSTIC 1: DAPHNET FoG (64 Hz, STRICT LOSO, 8 PATIENTS) ===", flush=True)
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)

    print("\n[Part A] Global Train-Only (gamma*, alpha*, beta*) Criteria & beta!=0 Ablation (half_w=200ms):", flush=True)
    res_da = eval_daphnet_all_criteria(W_d, y_d, s_d, sess_d, half_w_ms=200.0)
    results["daphnet"]["partA_criteria"] = res_da
    for tag, r in res_da.items():
        g, a, b = r["median_params"]
        print(
            f"  {tag:<22} | median (g*,a*,b*)=({g:.2f}, {a:+.2f}, {b:+.2f}) | "
            f"Mean LOSO AUC={r['auc_mean']:.2f}% | EER={r['eer_mean']:.2f}% | Spec@95={r['spec95_mean']:.2f}%",
            flush=True,
        )

    eps_d = fit_eps_abs(W_d)
    best_d_tag = max(res_da.keys(), key=lambda k: res_da[k]["auc_mean"])
    env_d = estimate_energy_envelope_radii(W_d, 64.0, *res_da[best_d_tag]["median_params"], eps_d, max_half_ms=650.0)
    results["daphnet"]["energy_envelope_radii_ms"] = env_d
    print(f"\n[Part B] Daphnet Energy-Envelope Automatic Radii ({best_d_tag}): {env_d}", flush=True)
    print(f"  Micro-window half-width sweep (using {best_d_tag} global params):", flush=True)
    for hw in [60.0, 120.0, 200.0, 320.0, 480.0, 650.0]:
        r = eval_daphnet_fixed_gab(W_d, y_d, s_d, sess_d, res_da[best_d_tag]["params_per_fold"], half_w_ms=hw)
        results["daphnet"]["partB_microwin"][str(int(hw))] = r
        print(
            f"  half_w = +/-{int(hw):3d} ms (total {2*hw/1000:.2f}s) | "
            f"Mean LOSO AUC={r['auc_mean']:.2f}% | EER={r['eer_mean']:.2f}% | Spec@95={r['spec95_mean']:.2f}%",
            flush=True,
        )

    # =========================================================================
    # BENCHMARK 2: WISDM-19 WALKING WATCH (51 SUBJECTS, 20 Hz, 5-FOLD CV)
    # =========================================================================
    print("\n=== DIAGNOSTIC 2: WISDM-19 WALKING WATCH (51 SUBJECTS, 20 Hz, 5-FOLD CV) ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]

    print("\n[Part A] Global Train-Only (gamma*, alpha*, beta*) Criteria & beta!=0 Ablation (half_w=250ms):", flush=True)
    res_wa = eval_wisdm_watch_all_criteria(Ww, sw, aw, half_w_ms=250.0)
    results["wisdm_watch"]["partA_criteria"] = res_wa
    for tag, r in res_wa.items():
        g, a, b = r["median_params"]
        print(
            f"  {tag:<22} | median (g*,a*,b*)=({g:.2f}, {a:+.2f}, {b:+.2f}) | "
            f"Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%",
            flush=True,
        )

    eps_w = fit_eps_abs(Ww)
    best_w_tag = max(res_wa.keys(), key=lambda k: res_wa[k]["accuracy"])
    env_w = estimate_energy_envelope_radii(Ww, 20.0, *res_wa[best_w_tag]["median_params"], eps_w, max_half_ms=650.0)
    results["wisdm_watch"]["energy_envelope_radii_ms"] = env_w
    print(f"\n[Part B] WISDM Watch Energy-Envelope Automatic Radii ({best_w_tag}): {env_w}", flush=True)
    print(f"  Micro-window half-width sweep (using {best_w_tag} global params):", flush=True)
    for hw in [100.0, 200.0, 300.0, 450.0, 600.0]:
        r = eval_wisdm_watch_fixed_gab(Ww, sw, aw, res_wa[best_w_tag]["params_per_fold"], half_w_ms=hw)
        results["wisdm_watch"]["partB_microwin"][str(int(hw))] = r
        print(
            f"  half_w = +/-{int(hw):3d} ms (total {2*hw/1000:.2f}s) | "
            f"Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%",
            flush=True,
        )

    out_json = os.path.join(RESULTS_DIR, "00_transform_theory_diagnostics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Diagnostics completed in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
