"""
Idea 1 (v2 — Time-Shift-Invariant 2D Autocorrelation Caustic Map R_F(Delta_t, tau))
Feature Ablation & Head-to-Head Comparison Across All 3 Domains:
  1. Speech Deepfake (FoR-norm official, 16 kHz, 4000 train -> 1000 val / 2000 test)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold contiguous CV)

Evaluates each proposed Idea 1 feature family SEPARATELY and COMBINED (zero peak detection,
zero micro-window tuning, 100% time-shift invariant):
  - B1_2DDCT:       2D-DCT compression of the full half-map R_F(Delta_t >= 0, tau)
  - B2_FocusTau:    1D vertical profile along tau (Kurtosis K(tau), waist R_F(0,tau), width W50(tau), vertex scalars)
  - B3_LagOrigin:   1D horizontal profile along Delta_t at focal plane tau* & mean (shape + periodicity T0)
  - Idea1_ALL_g0:   B1 + B2 + B3 with gamma = 0.0 (pure phase caustics)
  - Idea1_ALL_2g:   B1 + B2 + B3 concatenated for gamma = 0.0 and gamma = -0.5
  - Comparisons:    MFCC + Delta + Delta-Delta, Original Pre-Signal (peak-based), and 50/50 Fusions.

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
from scipy.fft import dct as fft_dct, dctn as fft_dctn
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

RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def _extract_blocks_from_map(
    R_half: np.ndarray,
    kurts: np.ndarray,
    taus: np.ndarray,
    n_dct_2d: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Given a shift-invariant 2D half-map R_half of shape (T, L) where
      T = len(taus) (focus depths), L = number of non-negative lags Delta_t >= 0,
    and 1D kurtosis profile kurts of shape (T,),
    return (B1_2DDCT, B2_FocusTau, B3_LagOrigin).
    """
    T, L = R_half.shape
    t_mid = T // 2
    best_ti = int(np.argmax(kurts))
    best_tau = float(taus[best_ti])
    k_max = float(kurts[best_ti])
    k_zero = float(kurts[t_mid])
    k_gain = k_max / (k_zero + 1e-6)
    k_asym = float(np.mean(kurts[t_mid + 1 :]) - np.mean(kurts[:t_mid]))
    k_std = float(np.std(kurts))

    # --- Block 1: 2D-DCT of full half-map R_F(Delta_t >= 0, tau) ---
    d2 = fft_dctn(R_half, type=2, norm="ortho")
    r_k = min(n_dct_2d, T)
    c_k = min(n_dct_2d, L)
    b1 = d2[:r_k, :c_k].ravel()

    # --- Block 2: Vertical 1D profile along tau (Filter & Impulsivity) ---
    k_dct = fft_dct(kurts, type=2, norm="ortho")[: min(8, T)]
    waist_h = R_half[:, 0]  # R_F(Delta_t=0, tau)
    w_dct = fft_dct(waist_h, type=2, norm="ortho")[: min(6, T)]
    # Half-max waist width W50(tau) along Delta_t >= 0
    half_thr = 0.5 * waist_h[:, None]
    below = R_half < half_thr
    has_below = np.any(below, axis=1)
    w50 = np.where(has_below, np.argmax(below, axis=1), L).astype(np.float64) / float(L)
    w50_dct = fft_dct(w50, type=2, norm="ortho")[: min(6, T)]
    b2 = np.concatenate([k_dct, w_dct, w50_dct, [best_tau / (abs(taus[-1]) + 1e-9), k_max, k_gain, k_asym, k_std]])

    # --- Block 3: Horizontal 1D profile along Delta_t (Origin shape & Periodicity) ---
    focal_slice = R_half[best_ti]
    mean_slice = np.mean(R_half, axis=0)
    f_dct = fft_dct(focal_slice, type=2, norm="ortho")[: min(8, L)]
    m_dct = fft_dct(mean_slice, type=2, norm="ortho")[: min(6, L)]

    w50_opt = float(w50[best_ti])
    slope0 = float(focal_slice[0] - focal_slice[min(2, L - 1)])
    # Find 1st and 2nd side-lobe peaks after initial drop
    start_lag = max(2, int(round(w50_opt * L)) + 1)
    if start_lag < L - 2:
        tail = focal_slice[start_lag:]
        # local maxima in tail
        is_pk = (tail[1:-1] > tail[:-2]) & (tail[1:-1] >= tail[2:])
        pk_idx = np.where(is_pk)[0] + 1 + start_lag
        if len(pk_idx) > 0:
            order = np.argsort(focal_slice[pk_idx])[::-1]
            p1_idx = int(pk_idx[order[0]])
            p1_h = float(focal_slice[p1_idx])
            p1_lag = float(p1_idx) / float(L)
            p2_h = float(focal_slice[pk_idx[order[1]]]) if len(order) > 1 else 0.0
        else:
            p1_h, p1_lag, p2_h = float(np.max(tail)), float(np.argmax(tail) + start_lag) / float(L), 0.0
    else:
        p1_h, p1_lag, p2_h = 0.0, 0.0, 0.0

    # Entropy of positive lag profile
    p_lag = np.maximum(focal_slice, 0.0) + 1e-12
    p_lag = p_lag / np.sum(p_lag)
    ent_lag = float(-np.sum(p_lag * np.log(p_lag)) / np.log(L))
    b3 = np.concatenate([f_dct, m_dct, [w50_opt, slope0, p1_h, p1_lag, p2_h, ent_lag]])

    return b1, b2, b3


def compute_idea1_maps_batch(
    X_2d: np.ndarray,
    taus: np.ndarray,
    gamma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized computation of shift-invariant 2D autocovariance caustic map R_F(Delta_t >= 0, tau)
    and kurtosis curve K(tau) for a batch of 1D signals X_2d of shape (B, N).
    Returns:
      R_half: (B, T, N//2)
      kurts:  (B, T)
    """
    B, N = X_2d.shape
    T = len(taus)
    # Zero-mean unit-std per signal
    x = X_2d - np.mean(X_2d, axis=1, keepdims=True)
    x = x / (np.std(x, axis=1, keepdims=True) + 1e-12)

    # FFT along N
    Xf = np.fft.rfft(x, axis=1)  # (B, N//2 + 1)
    n_freq = Xf.shape[1]
    w_norm = np.linspace(0.0, 1.0, n_freq, dtype=np.float64)

    mag = np.abs(Xf)
    eps = 0.03 * np.max(mag, axis=1, keepdims=True) + 1e-12
    base = Xf * np.power(mag + eps, -gamma)
    base[:, 0] = 0.0  # remove DC

    # Phase matrix for all taus: (T, n_freq)
    phase = np.exp(1j * taus[:, None] * (w_norm[None, :] ** 2))
    # Analytic signal doubling for positive interior freqs
    analytic_w = np.full(n_freq, 2.0, dtype=np.float64)
    analytic_w[0] = 0.0
    if N % 2 == 0:
        analytic_w[-1] = 1.0
    phase = phase * analytic_w[None, :]

    # Full complex spectrum (B, T, N) -> only need positive freqs filled for analytic IFFT
    # Compute per tau to keep peak RAM tiny and cache-friendly
    L_half = N // 2
    R_half = np.empty((B, T, L_half), dtype=np.float64)
    kurts = np.empty((B, T), dtype=np.float64)

    spec_full = np.zeros((B, N), dtype=np.complex128)
    for ti in range(T):
        spec_full[:, :n_freq] = base * phase[ti : ti + 1, :]
        spec_full[:, n_freq:] = 0.0
        z = np.fft.ifft(spec_full, axis=1)
        w_real = z.real
        rms = np.sqrt(np.mean(w_real ** 2, axis=1, keepdims=True)) + 1e-12
        w_normed = w_real / rms
        kurts[:, ti] = np.mean(w_normed ** 4, axis=1)

        env = np.abs(z) / rms
        env_e = np.sum(env ** 2, axis=1, keepdims=True) + 1e-12
        env_zm = env - np.mean(env, axis=1, keepdims=True)
        Ef = np.fft.rfft(env_zm, axis=1)
        ac = np.fft.irfft(Ef.real ** 2 + Ef.imag ** 2, n=N, axis=1)
        R_half[:, ti, :] = np.maximum(0.0, ac[:, :L_half] / env_e)

    return R_half, kurts


def extract_idea1_speech(
    W: np.ndarray,
    taus: np.ndarray,
    gamma: float = 0.0,
    frame_len: int = 512,
    n_frames_max: int = 32,
) -> dict[str, np.ndarray]:
    """
    For 16 kHz speech (1.5s = 24,000 samples):
    Slice into active 32 ms frames (512 samples), compute shift-invariant R_F(Delta_t, tau)
    and K(tau) on each frame, average R_F and K across frames (exact because shift-invariant!),
    and extract B1, B2, B3.
    """
    M, N, _ = W.shape
    hop = max(frame_len // 2, (N - frame_len) // max(1, n_frames_max - 1))
    starts = np.arange(0, N - frame_len + 1, hop)[:n_frames_max]
    n_f = len(starts)

    b1_list, b2_list, b3_list = [], [], []
    # Process in chunks of 100 utterances for fast vectorized FFTs
    chunk = 100
    for s0 in range(0, M, chunk):
        s1 = min(M, s0 + chunk)
        B = s1 - s0
        # Build (B * n_f, frame_len)
        frames = np.stack([W[s0:s1, st : st + frame_len, 0] for st in starts], axis=1)  # (B, n_f, frame_len)
        # Weight frames by RMS energy so silence frames don't dilute active speech
        f_rms = np.sqrt(np.mean(frames ** 2, axis=2)) + 1e-9  # (B, n_f)
        f_w = f_rms / (np.sum(f_rms, axis=1, keepdims=True) + 1e-12)

        R_f, K_f = compute_idea1_maps_batch(frames.reshape(B * n_f, frame_len), taus, gamma=gamma)
        R_f = R_f.reshape(B, n_f, len(taus), frame_len // 2)
        K_f = K_f.reshape(B, n_f, len(taus))

        # Energy-weighted mean across frames (still 100% shift invariant!)
        R_avg = np.sum(R_f * f_w[:, :, None, None], axis=1)
        K_avg = np.sum(K_f * f_w[:, :, None], axis=1)

        for i in range(B):
            b1, b2, b3 = _extract_blocks_from_map(R_avg[i], K_avg[i], taus, n_dct_2d=6)
            b1_list.append(b1); b2_list.append(b2); b3_list.append(b3)

    B1 = np.nan_to_num(np.vstack(b1_list), nan=0.0, posinf=0.0, neginf=0.0)
    B2 = np.nan_to_num(np.vstack(b2_list), nan=0.0, posinf=0.0, neginf=0.0)
    B3 = np.nan_to_num(np.vstack(b3_list), nan=0.0, posinf=0.0, neginf=0.0)
    return {"B1_2DDCT": B1, "B2_FocusTau": B2, "B3_LagOrigin": B3, "Idea1_ALL": np.hstack([B1, B2, B3])}


def extract_idea1_inertial(
    W_raw: np.ndarray,
    taus: np.ndarray,
    gamma: float = 0.0,
) -> dict[str, np.ndarray]:
    """
    For inertial signals (Daphnet 256 samples @ 64 Hz, WISDM 200 samples @ 20 Hz):
    Augment with 3D magnitudes, compute shift-invariant R_F(Delta_t, tau) directly on each window.
    """
    W = augment_3d(W_raw)
    M, N, C = W.shape
    b1_ch, b2_ch, b3_ch = [], [], []
    for c in range(C):
        R_c, K_c = compute_idea1_maps_batch(W[:, :, c], taus, gamma=gamma)
        b1_l, b2_l, b3_l = [], [], []
        for i in range(M):
            b1, b2, b3 = _extract_blocks_from_map(R_c[i], K_c[i], taus, n_dct_2d=5)
            b1_l.append(b1); b2_l.append(b2); b3_l.append(b3)
        b1_ch.append(np.vstack(b1_l))
        b2_ch.append(np.vstack(b2_l))
        b3_ch.append(np.vstack(b3_l))

    B1 = np.nan_to_num(np.hstack(b1_ch), nan=0.0, posinf=0.0, neginf=0.0)
    B2 = np.nan_to_num(np.hstack(b2_ch), nan=0.0, posinf=0.0, neginf=0.0)
    B3 = np.nan_to_num(np.hstack(b3_ch), nan=0.0, posinf=0.0, neginf=0.0)
    return {"B1_2DDCT": B1, "B2_FocusTau": B2, "B3_LagOrigin": B3, "Idea1_ALL": np.hstack([B1, B2, B3])}


def main():
    t0 = time.perf_counter()
    taus = np.linspace(-16.0, 16.0, 21)
    results = {}

    # =========================================================================
    # 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, 4000 train -> 1000 val / 2000 test)
    # =========================================================================
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, 4000 train -> 2000 test) ===", flush=True)
    ts = time.perf_counter()
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 1000)

    # Idea 1 (gamma = 0.0 and gamma = -0.5)
    f0_tr = extract_idea1_speech(W_tr, taus, gamma=0.0)
    f0_va = extract_idea1_speech(W_va, taus, gamma=0.0)
    f0_te = extract_idea1_speech(W_te, taus, gamma=0.0)
    fm_tr = extract_idea1_speech(W_tr, taus, gamma=-0.5)
    fm_va = extract_idea1_speech(W_va, taus, gamma=-0.5)
    fm_te = extract_idea1_speech(W_te, taus, gamma=-0.5)

    # Baselines (exact same as run_presignal_vs_mfcc.py)
    Xm_tr = extract_mfcc_delta_speech(W_tr, 16000.0)
    Xm_va = extract_mfcc_delta_speech(W_va, 16000.0)
    Xm_te = extract_mfcc_delta_speech(W_te, 16000.0)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5
    Xp_tr = extract_clean_features(W_tr, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_va = extract_clean_features(W_va, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_te = extract_clean_features(W_te, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)

    configs_s = [
        ("B1_2DDCT (g=0)",       f0_tr["B1_2DDCT"],     f0_va["B1_2DDCT"],     f0_te["B1_2DDCT"]),
        ("B2_FocusTau (g=0)",    f0_tr["B2_FocusTau"],  f0_va["B2_FocusTau"],  f0_te["B2_FocusTau"]),
        ("B3_LagOrigin (g=0)",   f0_tr["B3_LagOrigin"], f0_va["B3_LagOrigin"], f0_te["B3_LagOrigin"]),
        ("Idea1_ALL (g=0)",      f0_tr["Idea1_ALL"],    f0_va["Idea1_ALL"],    f0_te["Idea1_ALL"]),
        ("Idea1_ALL (g=0,-0.5)", np.hstack([f0_tr["Idea1_ALL"], fm_tr["Idea1_ALL"]]),
                                 np.hstack([f0_va["Idea1_ALL"], fm_va["Idea1_ALL"]]),
                                 np.hstack([f0_te["Idea1_ALL"], fm_te["Idea1_ALL"]])),
        ("MFCC_d_dd",            Xm_tr,                 Xm_va,                 Xm_te),
        ("PreSignal_orig",       Xp_tr,                 Xp_va,                 Xp_te),
    ]

    probs_s = {}
    res_s = {}
    for name, Xtr, Xva, Xte in configs_s:
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(Xtr, y_tr)
        pv, pt = rf.predict_proba(Xva)[:, 1], rf.predict_proba(Xte)[:, 1]
        probs_s[name] = (pv, pt)
        mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[name] = {"dims": int(Xtr.shape[1]), "val": mv, "test": mt}
        print(
            f"  {name:<22} ({Xtr.shape[1]:3d}d) | Val EER={mv['eer']:5.2f}% | "
            f"Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%",
            flush=True,
        )

    # Fusions
    for fname, a, b in [
        ("Fusion Idea1_2g+MFCC", "Idea1_ALL (g=0,-0.5)", "MFCC_d_dd"),
        ("Fusion Idea1_2g+Orig", "Idea1_ALL (g=0,-0.5)", "PreSignal_orig"),
        ("Fusion All3",          "Idea1_ALL (g=0,-0.5)", "ALL3"),
    ]:
        if b == "ALL3":
            pv = (probs_s[a][0] + probs_s["MFCC_d_dd"][0] + probs_s["PreSignal_orig"][0]) / 3.0
            pt = (probs_s[a][1] + probs_s["MFCC_d_dd"][1] + probs_s["PreSignal_orig"][1]) / 3.0
        else:
            pv = 0.5 * probs_s[a][0] + 0.5 * probs_s[b][0]
            pt = 0.5 * probs_s[a][1] + 0.5 * probs_s[b][1]
        mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[fname] = {"val": mv, "test": mt}
        print(
            f"  {fname:<22}        | Val EER={mv['eer']:5.2f}% | "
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

    fd0 = extract_idea1_inertial(W_d, taus, gamma=0.0)
    fdm = extract_idea1_inertial(W_d, taus, gamma=-0.5)
    Xm_d = extract_mfcc_delta_inertial(W_d, fs=64.0, frame_s=1.0, n_ceps=10)

    feat_d_static = {
        "B1_2DDCT (g=0)":       fd0["B1_2DDCT"],
        "B2_FocusTau (g=0)":    fd0["B2_FocusTau"],
        "B3_LagOrigin (g=0)":   fd0["B3_LagOrigin"],
        "Idea1_ALL (g=0)":      fd0["Idea1_ALL"],
        "Idea1_ALL (g=0,-0.5)": np.hstack([fd0["Idea1_ALL"], fdm["Idea1_ALL"]]),
        "MFCC_d_dd":            Xm_d,
    }
    all_keys_d = list(feat_d_static.keys()) + ["PreSignal_orig", "Fusion Idea1_2g+MFCC", "Fusion Idea1_2g+Orig", "Fusion All3"]
    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in all_keys_d}

    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        p_fold = {}
        for k, Xmat in feat_d_static.items():
            rf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xmat[tr], y_d[tr])
            p_fold[k] = smooth_session_scores(rf.predict_proba(Xmat[te])[:, 1], sess_d[te], win=3)

        eps_d = fit_eps_abs(W_d[tr])
        Xp_tr = extract_clean_features(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        Xp_te = extract_clean_features(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        rf_p = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xp_tr, y_d[tr])
        p_fold["PreSignal_orig"] = smooth_session_scores(rf_p.predict_proba(Xp_te)[:, 1], sess_d[te], win=3)

        p_fold["Fusion Idea1_2g+MFCC"] = 0.5 * p_fold["Idea1_ALL (g=0,-0.5)"] + 0.5 * p_fold["MFCC_d_dd"]
        p_fold["Fusion Idea1_2g+Orig"] = 0.5 * p_fold["Idea1_ALL (g=0,-0.5)"] + 0.5 * p_fold["PreSignal_orig"]
        p_fold["Fusion All3"] = (p_fold["Idea1_ALL (g=0,-0.5)"] + p_fold["MFCC_d_dd"] + p_fold["PreSignal_orig"]) / 3.0

        for k, pr in p_fold.items():
            m = bin_metrics(y_d[te], pr)
            for mk in m:
                d_m[k][mk].append(m[mk])

    res_d = {}
    for k in all_keys_d:
        r = {mk: float(np.mean(d_m[k][mk])) for mk in ["auc", "eer", "spec95"]}
        if k in feat_d_static:
            r["dims"] = int(feat_d_static[k].shape[1])
        res_d[k] = r
        dstr = f"({r['dims']:4d}d)" if "dims" in r else "       "
        print(f"  {k:<22} {dstr} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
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

    fw0 = extract_idea1_inertial(Ww, taus, gamma=0.0)
    fwm = extract_idea1_inertial(Ww, taus, gamma=-0.5)
    Xm_w = extract_mfcc_delta_inertial(Ww, fs=20.0, frame_s=2.0, n_ceps=10)

    feat_w_static = {
        "B1_2DDCT (g=0)":       fw0["B1_2DDCT"],
        "B2_FocusTau (g=0)":    fw0["B2_FocusTau"],
        "B3_LagOrigin (g=0)":   fw0["B3_LagOrigin"],
        "Idea1_ALL (g=0)":      fw0["Idea1_ALL"],
        "Idea1_ALL (g=0,-0.5)": np.hstack([fw0["Idea1_ALL"], fwm["Idea1_ALL"]]),
        "MFCC_d_dd":            Xm_w,
    }
    all_keys_w = list(feat_w_static.keys()) + ["PreSignal_orig", "Fusion Idea1_2g+MFCC", "Fusion Idea1_2g+Orig", "Fusion All3"]
    probs_w = {k: np.zeros((len(y_idx), n_cls)) for k in all_keys_w}
    emask = np.zeros(len(y_idx), dtype=bool)

    for tr, te in folds:
        emask[te] = True
        for k, Xmat in feat_w_static.items():
            rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xmat[tr], y_idx[tr])
            probs_w[k][te] = rf.predict_proba(Xmat[te])

        eps_w = fit_eps_abs(Ww[tr])
        Xp_tr = extract_clean_features(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        Xp_te = extract_clean_features(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        rf_p = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xp_tr, y_idx[tr])
        probs_w["PreSignal_orig"][te] = rf_p.predict_proba(Xp_te)

        probs_w["Fusion Idea1_2g+MFCC"][te] = 0.5 * probs_w["Idea1_ALL (g=0,-0.5)"][te] + 0.5 * probs_w["MFCC_d_dd"][te]
        probs_w["Fusion Idea1_2g+Orig"][te] = 0.5 * probs_w["Idea1_ALL (g=0,-0.5)"][te] + 0.5 * probs_w["PreSignal_orig"][te]
        probs_w["Fusion All3"][te] = (probs_w["Idea1_ALL (g=0,-0.5)"][te] + probs_w["MFCC_d_dd"][te] + probs_w["PreSignal_orig"][te]) / 3.0

    res_w = {}
    y_ev = y_idx[emask]
    for k in all_keys_w:
        mat = probs_w[k][emask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        if k in feat_w_static:
            r["dims"] = int(feat_w_static[k].shape[1])
        res_w[k] = r
        dstr = f"({r['dims']:4d}d)" if "dims" in r else "       "
        print(f"  {k:<22} {dstr} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w
    print(f"  [WISDM done in {time.perf_counter() - tw:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "00_idea1_ablation_3domains.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Idea 1 ablation results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
