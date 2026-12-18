"""
Unified Multi-Origin Gated Pre-Signal Decomposition — Controlled Ablation Across All 3 Domains:
  1. Speech Deepfake (FoR-norm official, 16 kHz, 4000 train -> 1000 val / 2000 test)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold contiguous CV)

Tests Prof. San Segundo's unified physical-origin hypothesis on top of the winning Global Pre-Signal
Operator T_{gamma,alpha,beta}:
  - Step 1 (Origin Gating):       Separates genuine impulsive origins from noise/fricatives/FoG via
                                  local crest & energy gating -> Pulse Fraction, Inter-Pulse Coherence,
                                  Non-Impulsive Residual Ratio, and Clean Gated Prototype.
  - Step 2A (Multi-Origin SVD):   Within-signal weighted SVD of micro-windows -> Dominant Mode 1,
                                  Secondary Origin Mode 2 (e.g. voluntary vs involuntary / bilateral),
                                  and Effective Origin Rank r_eff.
  - Step 2B (Origin Codebook):    Zero-leakage K-Means clustering (C=6 archetypes, fit ONLY on train)
                                  of micro-windows -> Soft cluster occupancy, per-cluster crest/energy,
                                  and origin-regime entropy.

Compares each addition separately and combined against PreSignal_orig and MFCC + Delta + Delta-Delta.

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
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))

from presignal import evaluate_multiclass, wald_ci_95
from run_ablation_vs_raw import bin_metrics, load_fornorm_subset
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_presignal_vs_mfcc import extract_mfcc_delta_inertial, extract_mfcc_delta_speech
from run_transform_diagnostics import augment_3d, fit_eps_abs
from run_wide_parameter_sweeps import extract_clean_features
from run_wide_range_discovery import apply_wide_presignal_batch

RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def extract_multiorigin_components(
    W_raw: np.ndarray,
    fs: float,
    gamma: float,
    alpha: float,
    beta: float,
    eps_abs: np.ndarray,
    half_w_ms: float,
    k_cand: int,
) -> dict[str, np.ndarray]:
    """
    Extract dense candidate micro-windows from the Global Pre-Signal P = T_{g,a,b}(W),
    then compute:
      - step1_gating: (M, D1) Origin Gating & Coherence features + clean gated prototype DCT/PLV
      - step2a_svd:   (M, D2) Within-signal Multi-Origin SVD modes & Effective Rank r_eff
      - mw_desc:      (M, C, k_cand, 10) compact per-micro-window descriptors for Step 2B Codebook
    """
    W = augment_3d(W_raw) if W_raw.shape[2] >= 3 else W_raw
    M, N, C = W.shape
    P = apply_wide_presignal_batch(W, fs, gamma, alpha, beta, eps_abs)
    P0 = P - np.mean(P, axis=1, keepdims=True)
    abs_P = np.abs(P0)

    # Dense candidate peaks across k_cand segments
    seg_splits = np.array_split(np.arange(N), k_cand)
    peak_idx = np.stack([seg[0] + np.argmax(abs_P[:, seg, :], axis=1) for seg in seg_splits], axis=2)  # (M, C, K)

    half_w = max(2, min(N // 2 - 2, int(round(fs * half_w_ms / 1000.0))))
    L_win = 2 * half_w + 1
    P_pad = np.pad(P0, ((0, 0), (half_w, half_w), (0, 0)), mode="constant")

    m_grid = np.arange(M)[:, None, None, None]
    c_grid = np.arange(C)[None, :, None, None]
    offsets = np.arange(L_win)[None, None, None, :]
    snippets = P_pad[m_grid, peak_idx[:, :, :, None] + offsets, c_grid]  # (M, C, K, L_win)
    # Sign-align to positive center peak
    snippets = snippets * np.where(snippets[:, :, :, half_w : half_w + 1] >= 0, 1.0, -1.0)

    # Local origin quality: local crest & relative energy BEFORE windowing
    sn_rms = np.sqrt(np.mean(snippets ** 2, axis=3)) + 1e-9          # (M, C, K)
    sn_pk = np.abs(snippets[:, :, :, half_w])                         # (M, C, K)
    local_crest = sn_pk / sn_rms                                      # (M, C, K)
    med_rms = np.median(sn_rms, axis=2, keepdims=True) + 1e-9
    rel_energy = sn_rms / med_rms                                     # (M, C, K)

    # Taper & unit-normalize micro-windows
    win_tap = np.hanning(L_win)[None, None, None, :]
    sn_w = snippets * win_tap
    norms = np.linalg.norm(sn_w, axis=3, keepdims=True) + 1e-8
    sn_norm = sn_w / norms                                            # (M, C, K, L_win)

    # =========================================================================
    # STEP 1: ORIGIN GATING (Impulsive Origin vs. Noise/Fricative/FoG Regime)
    # =========================================================================
    # Soft origin quality score q_k
    q_raw = np.log1p(rel_energy) * np.maximum(0.0, local_crest - 1.3)  # (M, C, K)
    # Softmax weights over K candidates (temperature scaled by std)
    q_scaled = 2.0 * (q_raw - np.max(q_raw, axis=2, keepdims=True))
    w_soft = np.exp(q_scaled)
    w_soft = w_soft / (np.sum(w_soft, axis=2, keepdims=True) + 1e-12)  # (M, C, K)

    # Hard impulsive gate: genuine pulse vs non-impulsive/noise
    is_pulse = (local_crest > 2.0) & (rel_energy > 0.35)               # (M, C, K)
    pulse_frac = np.mean(is_pulse, axis=2)                             # (M, C)

    # Weighted clean prototype & EXACT Inter-Pulse Coherence rho_coh = ||sum w_k s_k||_2 in [0, 1]
    gated_proto = np.sum(sn_norm * w_soft[:, :, :, None], axis=2)      # (M, C, L_win)
    inter_pulse_coh = np.linalg.norm(gated_proto, axis=2)              # (M, C)

    # Energy ratio: impulsive segments vs non-impulsive residual
    e_sq = sn_rms ** 2
    e_imp = np.sum(e_sq * is_pulse, axis=2)
    e_tot = np.sum(e_sq, axis=2) + 1e-12
    imp_energy_ratio = e_imp / e_tot                                   # (M, C)
    res_energy_ratio = 1.0 - imp_energy_ratio

    # Asymmetry of clean gated prototype
    gp_n = gated_proto / (inter_pulse_coh[:, :, None] + 1e-9)
    pre_e = np.sum(gp_n[:, :, :half_w] ** 2, axis=2)
    post_e = np.sum(gp_n[:, :, half_w + 1 :] ** 2, axis=2)
    gated_asym = (post_e - pre_e) / (post_e + pre_e + 1e-6)

    # DCT of clean gated prototype + gated weighted std
    gp_dct = fft_dct(gp_n, type=2, norm="ortho", axis=2)[:, :, : min(6, L_win)]  # (M, C, 6)
    gated_var = np.sum(w_soft[:, :, :, None] * ((sn_norm - gated_proto[:, :, None, :]) ** 2), axis=2)
    gated_std_mean = np.mean(np.sqrt(gated_var + 1e-12), axis=2)

    # Quality distribution stats
    c_mean = np.mean(local_crest, axis=2)
    c_std = np.std(local_crest, axis=2)
    c_p90 = np.percentile(local_crest, 90, axis=2)
    c_p10 = np.percentile(local_crest, 10, axis=2)
    w_ent = -np.sum(w_soft * np.log(w_soft + 1e-12), axis=2) / np.log(k_cand)

    # Gated phase coherence (PLV weighted by w_soft!)
    n_fft = max(16, 1 << int(np.ceil(np.log2(L_win))))
    padded = np.zeros((M, C, k_cand, n_fft), dtype=np.float64)
    padded[:, :, :, : half_w + 1] = sn_norm[:, :, :, half_w:]
    padded[:, :, :, n_fft - half_w :] = sn_norm[:, :, :, :half_w]
    W_fft = np.fft.rfft(padded, n=n_fft, axis=3)
    unit_ph = W_fft / (np.abs(W_fft) + 1e-6)
    idx_b = np.linspace(0, W_fft.shape[3] - 1, min(6, W_fft.shape[3])).astype(int)
    gated_ph = np.sum(unit_ph[:, :, :, idx_b] * w_soft[:, :, :, None], axis=2)
    gated_plv = np.abs(gated_ph)  # (M, C, <=6)

    step1_blocks = [
        pulse_frac[:, :, None],
        inter_pulse_coh[:, :, None],
        imp_energy_ratio[:, :, None],
        res_energy_ratio[:, :, None],
        gated_asym[:, :, None],
        gated_std_mean[:, :, None],
        c_mean[:, :, None],
        c_std[:, :, None],
        c_p90[:, :, None],
        c_p10[:, :, None],
        w_ent[:, :, None],
        gp_dct,
        gated_plv,
    ]
    step1_gating = np.concatenate(step1_blocks, axis=2).reshape(M, -1)

    # =========================================================================
    # STEP 2A: WITHIN-SIGNAL MULTI-ORIGIN SVD (Mode 1, Mode 2, Effective Rank)
    # =========================================================================
    # Weighted micro-window matrix S_w = sqrt(w_soft) * sn_norm: shape (M, C, K, L_win)
    S_w = np.sqrt(w_soft)[:, :, :, None] * sn_norm
    # Batched SVD over last 2 dims (K, L_win) -> super fast!
    _, s_vals, vt = np.linalg.svd(S_w, full_matrices=False)  # s_vals: (M, C, R), vt: (M, C, R, L_win)
    s2 = s_vals ** 2
    s2_sum = np.sum(s2, axis=2, keepdims=True) + 1e-12
    p_s = s2 / s2_sum  # (M, C, R)
    R = p_s.shape[2]
    r1 = p_s[:, :, 0]
    r2 = p_s[:, :, 1] if R > 1 else np.zeros((M, C))
    r3 = p_s[:, :, 2] if R > 2 else np.zeros((M, C))
    # Effective origin rank r_eff = exp(entropy(p_s)) in [1, R]
    r_eff = np.exp(-np.sum(p_s * np.log(p_s + 1e-12), axis=2)) / float(R)
    r2_to_r1 = r2 / (r1 + 1e-9)

    # Mode 2 (secondary physical origin) shape features (sign-canonicalized by max abs)
    if R > 1:
        u2 = vt[:, :, 1, :]
        # Canonicalize sign of u2 via its peak
        u2_pk_idx = np.argmax(np.abs(u2), axis=2, keepdims=True)
        u2_pk_val = np.take_along_axis(u2, u2_pk_idx, axis=2)
        u2 = u2 * np.where(u2_pk_val >= 0, 1.0, -1.0)
        u2_dct = fft_dct(u2, type=2, norm="ortho", axis=2)[:, :, : min(5, L_win)]
        u2_pre = np.sum(u2[:, :, :half_w] ** 2, axis=2)
        u2_post = np.sum(u2[:, :, half_w + 1 :] ** 2, axis=2)
        u2_asym = (u2_post - u2_pre) / (u2_post + u2_pre + 1e-6)
    else:
        u2_dct = np.zeros((M, C, min(5, L_win)))
        u2_asym = np.zeros((M, C))

    step2a_svd = np.concatenate([
        r1[:, :, None],
        r2[:, :, None],
        r3[:, :, None],
        r_eff[:, :, None],
        r2_to_r1[:, :, None],
        u2_asym[:, :, None],
        u2_dct,
    ], axis=2).reshape(M, -1)

    # =========================================================================
    # COMPACT MICRO-WINDOW DESCRIPTORS FOR STEP 2B (TRAIN CODEBOOK CLUSTERING)
    # =========================================================================
    sn_dct8 = fft_dct(sn_norm, type=2, norm="ortho", axis=3)[:, :, :, : min(8, L_win)]
    if sn_dct8.shape[3] < 8:
        sn_dct8 = np.pad(sn_dct8, ((0, 0), (0, 0), (0, 0), (0, 8 - sn_dct8.shape[3])))
    mw_desc = np.concatenate([
        sn_dct8,
        np.log1p(rel_energy)[:, :, :, None],
        np.clip(local_crest, 0.0, 10.0)[:, :, :, None] / 5.0,
    ], axis=3)  # (M, C, K, 10)

    return {
        "step1_gating": np.nan_to_num(step1_gating, nan=0.0, posinf=0.0, neginf=0.0),
        "step2a_svd": np.nan_to_num(step2a_svd, nan=0.0, posinf=0.0, neginf=0.0),
        "mw_desc": np.nan_to_num(mw_desc, nan=0.0, posinf=0.0, neginf=0.0),
    }


def fit_and_encode_codebook(
    mw_tr: np.ndarray,
    mw_eval_list: list[np.ndarray],
    n_clusters: int = 6,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Zero-leakage Step 2B: Fit MiniBatchKMeans (C archetypes) STRICTLY on train micro-windows
    (per channel), then encode each signal by soft cluster occupancy + per-cluster crest/energy + entropy.
    """
    M_tr, C, K, D = mw_tr.shape
    tr_ch_feats = []
    ev_ch_feats = [[] for _ in mw_eval_list]

    for c in range(C):
        X_fit = mw_tr[:, c, :, :].reshape(-1, D)
        # Subsample if huge (> 25k micro-windows) for fast deterministic clustering
        if len(X_fit) > 25000:
            rng = np.random.default_rng(seed + c)
            idx = rng.choice(len(X_fit), size=25000, replace=False)
            X_fit_sub = X_fit[idx]
        else:
            X_fit_sub = X_fit

        km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed + c, batch_size=1024, n_init=3)
        km.fit(X_fit_sub)
        centers = km.cluster_centers_  # (n_clusters, D)

        def _encode(mw_arr):
            M_cur = mw_arr.shape[0]
            pts = mw_arr[:, c, :, :]  # (M_cur, K, D)
            # Squared Euclidean distances to centers: (M_cur, K, n_clusters)
            dists = np.sum((pts[:, :, None, :] - centers[None, None, :, :]) ** 2, axis=3)
            # Soft assignment via negative distance softmax
            scale = np.median(dists) + 1e-6
            logits = -dists / (0.5 * scale)
            logits -= np.max(logits, axis=2, keepdims=True)
            soft = np.exp(logits)
            soft /= np.sum(soft, axis=2, keepdims=True) + 1e-12  # (M_cur, K, n_clusters)

            occ = np.mean(soft, axis=1)  # (M_cur, n_clusters)
            # Mean energy (dim 8) & crest (dim 9) per cluster
            e_cl = np.sum(soft * pts[:, :, 8:9], axis=1) / (np.sum(soft, axis=1) + 1e-6)
            cr_cl = np.sum(soft * pts[:, :, 9:10], axis=1) / (np.sum(soft, axis=1) + 1e-6)
            ent = -np.sum(occ * np.log(occ + 1e-12), axis=1, keepdims=True) / np.log(n_clusters)
            return np.hstack([occ, e_cl, cr_cl, ent])

        tr_ch_feats.append(_encode(mw_tr))
        for ei, mw_ev in enumerate(mw_eval_list):
            ev_ch_feats[ei].append(_encode(mw_ev))

    F_tr = np.nan_to_num(np.hstack(tr_ch_feats), nan=0.0, posinf=0.0, neginf=0.0)
    F_evs = [np.nan_to_num(np.hstack(el), nan=0.0, posinf=0.0, neginf=0.0) for el in ev_ch_feats]
    return F_tr, F_evs


def main():
    t0 = time.perf_counter()
    results = {}

    # =========================================================================
    # 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, 4000 train -> 1000 val / 2000 test)
    # =========================================================================
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, 4000 train -> 2000 test) ===", flush=True)
    ts = time.perf_counter()
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 1000)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5

    Xm_tr, Xm_va, Xm_te = extract_mfcc_delta_speech(W_tr, 16000.0), extract_mfcc_delta_speech(W_va, 16000.0), extract_mfcc_delta_speech(W_te, 16000.0)
    Xp_tr = extract_clean_features(W_tr, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_va = extract_clean_features(W_va, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_te = extract_clean_features(W_te, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)

    mo_tr = extract_multiorigin_components(W_tr, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, k_cand=24)
    mo_va = extract_multiorigin_components(W_va, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, k_cand=24)
    mo_te = extract_multiorigin_components(W_te, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, k_cand=24)
    cb_tr, [cb_va, cb_te] = fit_and_encode_codebook(mo_tr["mw_desc"], [mo_va["mw_desc"], mo_te["mw_desc"]], n_clusters=6)

    configs_s = [
        ("MFCC_d_dd",           Xm_tr, Xm_va, Xm_te),
        ("PreSignal_orig",      Xp_tr, Xp_va, Xp_te),
        ("Orig + Step1_Gate",   np.hstack([Xp_tr, mo_tr["step1_gating"]]), np.hstack([Xp_va, mo_va["step1_gating"]]), np.hstack([Xp_te, mo_te["step1_gating"]])),
        ("Orig + Step2A_SVD",   np.hstack([Xp_tr, mo_tr["step2a_svd"]]),   np.hstack([Xp_va, mo_va["step2a_svd"]]),   np.hstack([Xp_te, mo_te["step2a_svd"]])),
        ("Orig + Step2B_Clust", np.hstack([Xp_tr, cb_tr]),                 np.hstack([Xp_va, cb_va]),                 np.hstack([Xp_te, cb_te])),
        ("MultiOrigin_ALL",     np.hstack([Xp_tr, mo_tr["step1_gating"], mo_tr["step2a_svd"], cb_tr]),
                                np.hstack([Xp_va, mo_va["step1_gating"], mo_va["step2a_svd"], cb_va]),
                                np.hstack([Xp_te, mo_te["step1_gating"], mo_te["step2a_svd"], cb_te])),
    ]
    probs_s, res_s = {}, {}
    for name, Xtr, Xva, Xte in configs_s:
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(Xtr, y_tr)
        pv, pt = rf.predict_proba(Xva)[:, 1], rf.predict_proba(Xte)[:, 1]
        probs_s[name] = (pv, pt)
        mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[name] = {"dims": int(Xtr.shape[1]), "val": mv, "test": mt}
        print(
            f"  {name:<21} ({Xtr.shape[1]:3d}d) | Val EER={mv['eer']:5.2f}% | "
            f"Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%",
            flush=True,
        )

    for fname, a, b in [
        ("Fusion Orig+MFCC",    "PreSignal_orig",  "MFCC_d_dd"),
        ("Fusion MultiO+MFCC",  "MultiOrigin_ALL", "MFCC_d_dd"),
    ]:
        pv = 0.5 * probs_s[a][0] + 0.5 * probs_s[b][0]
        pt = 0.5 * probs_s[a][1] + 0.5 * probs_s[b][1]
        mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[fname] = {"val": mv, "test": mt}
        print(
            f"  {fname:<21}        | Val EER={mv['eer']:5.2f}% | "
            f"Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%",
            flush=True,
        )
    results["speech_fornorm"] = res_s
    print(f"  [Speech done in {time.perf_counter() - ts:.1f}s]", flush=True)

    # =========================================================================
    # 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS)
    # =========================================================================
    print("\n=== 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS) ===", flush=True)
    td = time.perf_counter()
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    Xm_d = extract_mfcc_delta_inertial(W_d, fs=64.0, frame_s=1.0, n_ceps=10)

    all_keys = [
        "MFCC_d_dd", "PreSignal_orig", "Orig + Step1_Gate", "Orig + Step2A_SVD",
        "Orig + Step2B_Clust", "MultiOrigin_ALL", "Fusion Orig+MFCC", "Fusion MultiO+MFCC",
    ]
    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in all_keys}
    dims_d = {}

    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        eps_d = fit_eps_abs(W_d[tr])
        Xp_tr = extract_clean_features(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        Xp_te = extract_clean_features(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        mo_tr = extract_multiorigin_components(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, k_cand=8)
        mo_te = extract_multiorigin_components(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, k_cand=8)
        cb_tr, [cb_te] = fit_and_encode_codebook(mo_tr["mw_desc"], [mo_te["mw_desc"]], n_clusters=6)

        fold_mats = {
            "MFCC_d_dd":           (Xm_d[tr], Xm_d[te]),
            "PreSignal_orig":      (Xp_tr, Xp_te),
            "Orig + Step1_Gate":   (np.hstack([Xp_tr, mo_tr["step1_gating"]]), np.hstack([Xp_te, mo_te["step1_gating"]])),
            "Orig + Step2A_SVD":   (np.hstack([Xp_tr, mo_tr["step2a_svd"]]),   np.hstack([Xp_te, mo_te["step2a_svd"]])),
            "Orig + Step2B_Clust": (np.hstack([Xp_tr, cb_tr]),                 np.hstack([Xp_te, cb_te])),
            "MultiOrigin_ALL":     (np.hstack([Xp_tr, mo_tr["step1_gating"], mo_tr["step2a_svd"], cb_tr]),
                                    np.hstack([Xp_te, mo_te["step1_gating"], mo_te["step2a_svd"], cb_te])),
        }
        p_fold = {}
        for k, (Xtr, Xte) in fold_mats.items():
            dims_d[k] = int(Xtr.shape[1])
            rf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xtr, y_d[tr])
            p_fold[k] = smooth_session_scores(rf.predict_proba(Xte)[:, 1], sess_d[te], win=3)

        p_fold["Fusion Orig+MFCC"] = 0.5 * p_fold["PreSignal_orig"] + 0.5 * p_fold["MFCC_d_dd"]
        p_fold["Fusion MultiO+MFCC"] = 0.5 * p_fold["MultiOrigin_ALL"] + 0.5 * p_fold["MFCC_d_dd"]
        for k, pr in p_fold.items():
            m = bin_metrics(y_d[te], pr)
            for mk in m:
                d_m[k][mk].append(m[mk])

    res_d = {}
    for k in all_keys:
        r = {mk: float(np.mean(d_m[k][mk])) for mk in ["auc", "eer", "spec95"]}
        if k in dims_d:
            r["dims"] = dims_d[k]
        res_d[k] = r
        dstr = f"({r['dims']:4d}d)" if "dims" in r else "       "
        print(f"  {k:<21} {dstr} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = res_d
    print(f"  [Daphnet done in {time.perf_counter() - td:.1f}s]", flush=True)

    # =========================================================================
    # 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 20 Hz, 5-fold CV)
    # =========================================================================
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 20 Hz, 5-fold CV) ===", flush=True)
    tw = time.perf_counter()
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)

    Xm_w = extract_mfcc_delta_inertial(Ww, fs=20.0, frame_s=2.0, n_ceps=10)
    probs_w = {k: np.zeros((len(y_idx), n_cls)) for k in all_keys}
    emask = np.zeros(len(y_idx), dtype=bool)
    dims_w = {}

    for tr, te in folds:
        emask[te] = True
        eps_w = fit_eps_abs(Ww[tr])
        Xp_tr = extract_clean_features(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        Xp_te = extract_clean_features(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        mo_tr = extract_multiorigin_components(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, k_cand=10)
        mo_te = extract_multiorigin_components(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, k_cand=10)
        cb_tr, [cb_te] = fit_and_encode_codebook(mo_tr["mw_desc"], [mo_te["mw_desc"]], n_clusters=6)

        fold_mats = {
            "MFCC_d_dd":           (Xm_w[tr], Xm_w[te]),
            "PreSignal_orig":      (Xp_tr, Xp_te),
            "Orig + Step1_Gate":   (np.hstack([Xp_tr, mo_tr["step1_gating"]]), np.hstack([Xp_te, mo_te["step1_gating"]])),
            "Orig + Step2A_SVD":   (np.hstack([Xp_tr, mo_tr["step2a_svd"]]),   np.hstack([Xp_te, mo_te["step2a_svd"]])),
            "Orig + Step2B_Clust": (np.hstack([Xp_tr, cb_tr]),                 np.hstack([Xp_te, cb_te])),
            "MultiOrigin_ALL":     (np.hstack([Xp_tr, mo_tr["step1_gating"], mo_tr["step2a_svd"], cb_tr]),
                                    np.hstack([Xp_te, mo_te["step1_gating"], mo_te["step2a_svd"], cb_te])),
        }
        for k, (Xtr, Xte) in fold_mats.items():
            dims_w[k] = int(Xtr.shape[1])
            rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xtr, y_idx[tr])
            probs_w[k][te] = rf.predict_proba(Xte)

        probs_w["Fusion Orig+MFCC"][te] = 0.5 * probs_w["PreSignal_orig"][te] + 0.5 * probs_w["MFCC_d_dd"][te]
        probs_w["Fusion MultiO+MFCC"][te] = 0.5 * probs_w["MultiOrigin_ALL"][te] + 0.5 * probs_w["MFCC_d_dd"][te]

    res_w = {}
    y_ev = y_idx[emask]
    for k in all_keys:
        mat = probs_w[k][emask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        if k in dims_w:
            r["dims"] = dims_w[k]
        res_w[k] = r
        dstr = f"({r['dims']:4d}d)" if "dims" in r else "       "
        print(f"  {k:<21} {dstr} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w
    print(f"  [WISDM done in {time.perf_counter() - tw:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "00_multiorigin_presignal_3domains.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Multi-Origin Pre-Signal results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
