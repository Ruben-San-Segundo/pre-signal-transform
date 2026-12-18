"""
Head-to-Head Evaluation of Idea 2 (Normalized Differential Harmonic Coherence H_k)
and Idea 3 (Non-Parametric Group-Delay Realignment: Filter tau_tilde(f) + Re-aligned Origin p(t))
Across All 3 Domains:
  1. Speech Deepfake (FoR-norm official, 16 kHz, 4000 train -> 1000 val / 2000 test)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold contiguous CV)

Compares directly against MFCC + Delta + Delta-Delta and PreSignal_orig using the
exact same splits, Random Forest hyperparameters, and zero-leakage protocol.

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
from scipy.ndimage import gaussian_filter1d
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


# =============================================================================
# IDEA 2: NORMALIZED DIFFERENTIAL HARMONIC COHERENCE H_k(f) = max(0, PLV - Ctrl)
# =============================================================================
def _idea2_batch_1d(X_2d: np.ndarray, L: int = 64, n_sub: int = 10, compact: bool = False) -> np.ndarray:
    """
    Vectorized Idea 2 extractor for a batch of 1D signals X_2d (B, N).
    Computes unit-frame PLV_k(f), shift-invariant non-harmonic control Ctrl_k(f),
    and Net Harmonic Coherence H_k(f) = max(0, PLV_k(f) - Ctrl_k(f)) for k in {2, 3, 4}.
    """
    B, N = X_2d.shape
    x = X_2d - np.mean(X_2d, axis=1, keepdims=True)
    x = x / (np.std(x, axis=1, keepdims=True) + 1e-12)

    L = min(L, N)
    hop = max(1, (N - L) // max(1, n_sub - 1))
    starts = np.arange(0, max(1, N - L + 1), hop)[:n_sub]
    M = len(starts)
    win = np.hanning(L)[None, None, :]

    # Shape (B, M, L)
    frames = np.stack([x[:, s : s + L] for s in starts], axis=1) * win
    Xf = np.fft.rfft(frames, axis=2)  # (B, M, half+1)
    phases = np.angle(Xf)             # (B, M, F)
    F = phases.shape[2]

    feats = []
    offsets = (-3, -2, 2, 3)
    n_dct = 4 if compact else 6

    for k in (2, 3, 4):
        max_f = max(4, (F - 4) // k)
        f_idx = np.arange(1, max_f)
        kf_idx = k * f_idx

        # Harmonic PLV: (B, M, len(f_idx))
        dphi = phases[:, :, kf_idx] - k * phases[:, :, f_idx]
        c_re = np.mean(np.cos(dphi), axis=1)
        c_im = np.mean(np.sin(dphi), axis=1)
        plv = np.hypot(c_re, c_im)  # (B, len(f_idx))

        # Shift-invariant non-harmonic control
        ctrl_acc = np.zeros_like(plv)
        ctrl_cnt = np.zeros(len(f_idx), dtype=np.float64)
        for df in offsets:
            f2 = f_idx + df
            fk = kf_idx + df
            valid = (f2 >= 1) & (f2 < F) & (fk >= 1) & (fk < F) & (f2 != f_idx)
            if np.any(valid):
                d_c = (
                    phases[:, :, fk[valid]]
                    - (k - 1) * phases[:, :, f_idx[valid]]
                    - phases[:, :, f2[valid]]
                )
                ctrl_acc[:, valid] += np.hypot(np.mean(np.cos(d_c), axis=1), np.mean(np.sin(d_c), axis=1))
                ctrl_cnt[valid] += 1.0
        ctrl = ctrl_acc / np.maximum(ctrl_cnt[None, :], 1.0)
        net = np.maximum(0.0, plv - ctrl)

        # Compact summaries
        nd = min(n_dct, net.shape[1])
        net_dct = fft_dct(net, type=2, norm="ortho", axis=1)[:, :nd]
        plv_dct = fft_dct(plv, type=2, norm="ortho", axis=1)[:, :nd]

        pk_idx = np.argmax(net, axis=1)
        pk_val = net[np.arange(B), pk_idx]
        pk_freq = pk_idx.astype(np.float64) / max(1.0, float(net.shape[1]))
        pk_cos = c_re[np.arange(B), pk_idx]
        pk_sin = c_im[np.arange(B), pk_idx]

        scalars = np.column_stack([
            np.mean(net, axis=1),
            np.std(net, axis=1),
            pk_val,
            pk_freq,
            np.mean(plv, axis=1),
            np.mean(ctrl, axis=1),
            pk_cos,
            pk_sin,
        ])
        feats.append(np.hstack([net_dct, plv_dct, scalars]))

    return np.nan_to_num(np.hstack(feats), nan=0.0, posinf=0.0, neginf=0.0)


def extract_idea2_speech(W: np.ndarray) -> np.ndarray:
    return _idea2_batch_1d(W[:, :, 0], L=512, n_sub=24, compact=False)


def extract_idea2_inertial(W_raw: np.ndarray, L: int = 64, n_sub: int = 10) -> np.ndarray:
    W = augment_3d(W_raw)
    M, N, C = W.shape
    return np.hstack([_idea2_batch_1d(W[:, :, c], L=L, n_sub=n_sub, compact=True) for c in range(C)])


# =============================================================================
# IDEA 3: NON-PARAMETRIC GROUP-DELAY REALIGNMENT (FILTER tau_tilde + ORIGIN p(t))
# =============================================================================
def _group_delay_realign_batch(
    X_2d: np.ndarray,
    fs: float,
    gamma: float,
    alpha: float,
    eps_scalar: float,
    eta: float = 1.0,
    smooth_sigma: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized Idea 3 transform for batch X_2d (B, N):
      1. Exact phase-unwrapping-free group delay: tau_g(w) = Re(X*conj(Y)) / (|X|^2 + eps_gd^2)
      2. Energy-weighted Gaussian smoothing -> shift-invariant filter curve tau_tilde(f) - tau_0
      3. Integrate Phi_inv(w) = eta * int (tau_tilde - tau_0) dw
      4. Re-align: P(w) = X(w) / (|X|+eps)^gamma * |w|^alpha * exp(+i * Phi_inv(w))
    Returns:
      p_t:        (B, N) re-aligned signed Pre-Signal in time domain
      tau_tilde:  (B, n_freq) shift-invariant smoothed group-delay dispersion curve (in samples)
    """
    B, N = X_2d.shape
    x = X_2d - np.mean(X_2d, axis=1, keepdims=True)
    n_idx = np.arange(N, dtype=np.float64)[None, :]

    Xf = np.fft.rfft(x, axis=1)              # (B, n_freq)
    Yf = np.fft.rfft(n_idx * x, axis=1)      # (B, n_freq)
    n_freq = Xf.shape[1]

    mag = np.abs(Xf)
    mag2 = mag * mag
    eps_gd = 0.05 * np.max(mag, axis=1, keepdims=True) + 1e-12
    # Exact group delay in samples
    tau_raw = (Xf.real * Yf.real + Xf.imag * Yf.imag) / (mag2 + eps_gd * eps_gd)
    # Clip extreme spikes at spectral nulls
    tau_raw = np.clip(tau_raw, -N * 0.5, N * 1.5)

    # Energy-weighted Gaussian smoothing along frequency axis
    w_e = mag2 + 1e-12
    num_s = gaussian_filter1d(tau_raw * w_e, sigma=smooth_sigma, axis=1, mode="nearest")
    den_s = gaussian_filter1d(w_e, sigma=smooth_sigma, axis=1, mode="nearest") + 1e-12
    tau_sm = num_s / den_s

    # Subtract energy-weighted mean arrival time tau_0 -> 100% time-shift invariant filter curve!
    tau_0 = np.sum(tau_sm * w_e, axis=1, keepdims=True) / (np.sum(w_e, axis=1, keepdims=True) + 1e-12)
    tau_rel = tau_sm - tau_0  # (B, n_freq) in samples

    # Integrate Phi_inv(w) = eta * cumsum(tau_rel) * dw (dw = 2*pi / N)
    dw = 2.0 * np.pi / float(N)
    phi_inv = eta * np.cumsum(tau_rel, axis=1) * dw

    # Apply optional spectral whitening gamma & fractional derivative alpha + non-parametric phase realignment
    w_norm = np.linspace(0.0, 1.0, n_freq, dtype=np.float64)[None, :]
    gain = np.power(mag + eps_scalar, -gamma) * np.power(w_norm + 0.01, alpha)
    gain[:, 0] = 0.0
    Pf = Xf * gain * np.exp(1j * phi_inv)
    p_t = np.fft.irfft(Pf, n=N, axis=1)

    return p_t, tau_rel


def _summarize_tau_curve(tau_rel: np.ndarray, compact: bool = False) -> np.ndarray:
    """Extract compact shift-invariant features from the filter dispersion curve tau_tilde(f)."""
    B, F = tau_rel.shape
    # Normalize by window length proxy (or keep raw samples — raw samples = physical dispersion!)
    n_dct = 10 if compact else 16
    nd = min(n_dct, F)
    t_dct = fft_dct(tau_rel, type=2, norm="ortho", axis=1)[:, :nd]

    # Split into 4 frequency quartiles (low, low-mid, high-mid, high)
    q = F // 4
    q_feats = []
    for qi in range(4):
        sl = tau_rel[:, qi * q : (qi + 1) * q if qi < 3 else F]
        q_feats.append(np.mean(sl, axis=1))
        q_feats.append(np.std(sl, axis=1))

    # Global dispersion stats: std, IQR, min, max, linear slope (quadratic phase proxy!)
    f_ax = np.linspace(-1.0, 1.0, F)
    slope = np.sum(tau_rel * f_ax[None, :], axis=1) / (np.sum(f_ax ** 2) + 1e-12)
    curv = np.sum(tau_rel * ((f_ax ** 2 - np.mean(f_ax ** 2))[None, :]), axis=1) / (np.sum((f_ax ** 2 - np.mean(f_ax ** 2)) ** 2) + 1e-12)
    scalars = np.column_stack([
        np.std(tau_rel, axis=1),
        np.percentile(tau_rel, 90, axis=1) - np.percentile(tau_rel, 10, axis=1),
        np.max(tau_rel, axis=1),
        np.min(tau_rel, axis=1),
        slope,
        curv,
    ])
    return np.nan_to_num(np.hstack([t_dct, np.column_stack(q_feats), scalars]), nan=0.0, posinf=0.0, neginf=0.0)


def _extract_signed_origin_features(p_t: np.ndarray, fs: float, micro_ms: float, k_peaks: int) -> np.ndarray:
    """
    Extract signed waveform morphology & global statistics from re-aligned Pre-Signal p(t) (B, N),
    matching the exact clean feature representation of PreSignal_orig (no beta*w^2 — uses Idea 3's p(t)!).
    """
    B, N = p_t.shape
    L = max(3, min(N // 4, int(round(micro_ms * fs / 1000.0))))
    win_len = 2 * L + 1
    out = np.zeros((B, 57), dtype=np.float64)

    for i in range(B):
        p = p_t[i]
        # Global stats of re-aligned pre-signal (7 dims)
        std_p = float(np.std(p)) + 1e-12
        pn = (p - np.mean(p)) / std_p
        kurt = float(np.mean(pn ** 4))
        skew = float(np.mean(pn ** 3))
        crest = float(np.max(np.abs(p)) / (np.sqrt(np.mean(p ** 2)) + 1e-12))
        zcr = float(np.mean(np.diff(np.signbit(p)) != 0))
        rms = float(np.sqrt(np.mean(p ** 2)))
        mad = float(np.mean(np.abs(p - np.mean(p))))
        p95 = float(np.percentile(np.abs(p), 95))

        # Segment-based peak micro-windows (same clean logic as PreSignal_orig)
        seg_edges = np.linspace(L, N - L, k_peaks + 1, dtype=int)
        mws = []
        amps = []
        for s in range(k_peaks):
            a, b = seg_edges[s], seg_edges[s + 1]
            if b <= a:
                continue
            loc = a + int(np.argmax(np.abs(p[a:b])))
            mw = p[loc - L : loc + L + 1]
            # Sign-align to positive peak while preserving asymmetry!
            sgn = 1.0 if p[loc] >= 0 else -1.0
            mw = mw * sgn
            amp = float(np.max(np.abs(mw))) + 1e-12
            amps.append(amp)
            mws.append(mw / amp)

        if len(mws) == 0:
            mw_mean = np.zeros(win_len)
            mw_std = np.zeros(win_len)
            amp_stats = np.zeros(4)
        else:
            M = np.vstack(mws)
            mw_mean = np.mean(M, axis=0)
            mw_std = np.std(M, axis=0)
            amps_a = np.array(amps)
            amp_stats = np.array([
                float(np.mean(amps_a)),
                float(np.std(amps_a)),
                float(np.max(amps_a)),
                float(np.min(amps_a)) / (float(np.max(amps_a)) + 1e-12),
            ])

        # Resample mean/std micro-window to fixed 20+16 dims via DCT + key points -> 46 dims + 7 + 4 = 57 dims
        d_m = fft_dct(mw_mean, type=2, norm="ortho")
        d_s = fft_dct(mw_std, type=2, norm="ortho")
        # Pad or trim to 26 + 20 = 46 dims
        dm26 = np.pad(d_m, (0, max(0, 26 - len(d_m))))[:26]
        ds20 = np.pad(d_s, (0, max(0, 20 - len(d_s))))[:20]

        out[i] = np.concatenate([[rms, std_p, kurt, skew, crest, zcr, mad / (rms + 1e-12)], amp_stats, dm26, ds20])

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_idea3_speech(W: np.ndarray, eps_s: float, gamma: float = -0.50, alpha: float = 0.75) -> dict[str, np.ndarray]:
    """
    For 16 kHz speech:
      - Filter tau_tilde(f): computed on active 512-sample frames (32 ms) and energy-weighted averaged -> clean vocal-tract dispersion!
      - Re-aligned Origin p(t): computed on full utterance with smooth_sigma=40 bins (~25 Hz resolution) -> preserves full signed waveform!
    """
    M, N, _ = W.shape
    # 1. Filter tau_tilde(f) over 24 frames of 512 samples
    L_f = 512
    n_f = 24
    hop = max(L_f // 2, (N - L_f) // max(1, n_f - 1))
    starts = np.arange(0, N - L_f + 1, hop)[:n_f]
    tau_avg = np.zeros((M, L_f // 2 + 1), dtype=np.float64)
    chunk = 200
    for s0 in range(0, M, chunk):
        s1 = min(M, s0 + chunk)
        B = s1 - s0
        frames = np.stack([W[s0:s1, st : st + L_f, 0] for st in starts], axis=1)
        f_rms = np.sqrt(np.mean(frames ** 2, axis=2)) + 1e-9
        f_w = f_rms / (np.sum(f_rms, axis=1, keepdims=True) + 1e-12)
        _, tau_f = _group_delay_realign_batch(frames.reshape(B * n_f, L_f), 16000.0, 0.0, 0.0, float(eps_s), eta=1.0, smooth_sigma=4.0)
        tau_f = tau_f.reshape(B, n_f, -1)
        tau_avg[s0:s1] = np.sum(tau_f * f_w[:, :, None], axis=1)
    F_tau = _summarize_tau_curve(tau_avg, compact=False)

    # 2. Re-aligned Origin p(t) on full signal (1.5s)
    orig_list = []
    for s0 in range(0, M, chunk):
        s1 = min(M, s0 + chunk)
        p_t, _ = _group_delay_realign_batch(W[s0:s1, :, 0], 16000.0, gamma, alpha, float(eps_s), eta=1.0, smooth_sigma=40.0)
        orig_list.append(_extract_signed_origin_features(p_t, 16000.0, micro_ms=2.5, k_peaks=12))
    F_orig = np.vstack(orig_list)

    return {"Idea3_Filter_Tau": F_tau, "Idea3_Origin_Realign": F_orig, "Idea3_Combined": np.hstack([F_tau, F_orig])}


def extract_idea3_inertial(
    W_raw: np.ndarray,
    fs: float,
    eps_vec: np.ndarray,
    gamma: float,
    alpha: float,
    micro_ms: float,
    k_peaks: int,
    smooth_sigma: float = 5.0,
) -> dict[str, np.ndarray]:
    W = augment_3d(W_raw)
    M, N, C = W.shape
    f_tau_ch, f_orig_ch = [], []
    eps_flat = np.asarray(eps_vec).ravel()
    for c in range(C):
        ec = float(eps_flat[c]) if c < len(eps_flat) else float(eps_flat[-1])
        p_t, tau_rel = _group_delay_realign_batch(W[:, :, c], fs, gamma, alpha, ec, eta=1.0, smooth_sigma=smooth_sigma)
        f_tau_ch.append(_summarize_tau_curve(tau_rel, compact=True))
        f_orig_ch.append(_extract_signed_origin_features(p_t, fs, micro_ms=micro_ms, k_peaks=k_peaks))
    F_tau = np.hstack(f_tau_ch)
    F_orig = np.hstack(f_orig_ch)
    return {"Idea3_Filter_Tau": F_tau, "Idea3_Origin_Realign": F_orig, "Idea3_Combined": np.hstack([F_tau, F_orig])}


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
    eps_s_f = float(np.ravel(eps_s)[0])

    X2_tr, X2_va, X2_te = extract_idea2_speech(W_tr), extract_idea2_speech(W_va), extract_idea2_speech(W_te)
    i3_tr = extract_idea3_speech(W_tr, eps_s_f, gamma=-0.50, alpha=0.75)
    i3_va = extract_idea3_speech(W_va, eps_s_f, gamma=-0.50, alpha=0.75)
    i3_te = extract_idea3_speech(W_te, eps_s_f, gamma=-0.50, alpha=0.75)

    Xm_tr, Xm_va, Xm_te = extract_mfcc_delta_speech(W_tr, 16000.0), extract_mfcc_delta_speech(W_va, 16000.0), extract_mfcc_delta_speech(W_te, 16000.0)
    Xp_tr = extract_clean_features(W_tr, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_va = extract_clean_features(W_va, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_te = extract_clean_features(W_te, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)

    configs_s = [
        ("Idea2_Harmonics",      X2_tr,                       X2_va,                       X2_te),
        ("Idea3_Filter_Tau",     i3_tr["Idea3_Filter_Tau"],   i3_va["Idea3_Filter_Tau"],   i3_te["Idea3_Filter_Tau"]),
        ("Idea3_Origin_Realign", i3_tr["Idea3_Origin_Realign"], i3_va["Idea3_Origin_Realign"], i3_te["Idea3_Origin_Realign"]),
        ("Idea3_Combined",       i3_tr["Idea3_Combined"],     i3_va["Idea3_Combined"],     i3_te["Idea3_Combined"]),
        ("MFCC_d_dd",            Xm_tr,                       Xm_va,                       Xm_te),
        ("PreSignal_orig",       Xp_tr,                       Xp_va,                       Xp_te),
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
            f"  {name:<22} ({Xtr.shape[1]:3d}d) | Val EER={mv['eer']:5.2f}% | "
            f"Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%",
            flush=True,
        )

    for fname, a, b in [
        ("Fusion Idea2+MFCC",    "Idea2_Harmonics", "MFCC_d_dd"),
        ("Fusion Idea3+MFCC",    "Idea3_Combined",  "MFCC_d_dd"),
        ("Fusion Idea3+Orig",    "Idea3_Combined",  "PreSignal_orig"),
        ("Fusion Orig+MFCC",     "PreSignal_orig",  "MFCC_d_dd"),
        ("Fusion Idea3+Orig+MF", "Idea3_Combined",  "ALL3"),
    ]:
        if b == "ALL3":
            pv = (probs_s[a][0] + probs_s["PreSignal_orig"][0] + probs_s["MFCC_d_dd"][0]) / 3.0
            pt = (probs_s[a][1] + probs_s["PreSignal_orig"][1] + probs_s["MFCC_d_dd"][1]) / 3.0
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

    X2_d = extract_idea2_inertial(W_d, L=64, n_sub=10)
    Xm_d = extract_mfcc_delta_inertial(W_d, fs=64.0, frame_s=1.0, n_ceps=10)

    all_keys_d = [
        "Idea2_Harmonics", "Idea3_Filter_Tau", "Idea3_Origin_Realign", "Idea3_Combined",
        "MFCC_d_dd", "PreSignal_orig",
        "Fusion Idea2+MFCC", "Fusion Idea3+MFCC", "Fusion Idea3+Orig", "Fusion Orig+MFCC", "Fusion Idea3+Orig+MF",
    ]
    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in all_keys_d}
    dims_d = {"Idea2_Harmonics": int(X2_d.shape[1]), "MFCC_d_dd": int(Xm_d.shape[1])}

    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        eps_d = fit_eps_abs(W_d[tr])
        i3_tr = extract_idea3_inertial(W_d[tr], 64.0, eps_d, 0.50, 0.35, 320.0, 4, smooth_sigma=5.0)
        i3_te = extract_idea3_inertial(W_d[te], 64.0, eps_d, 0.50, 0.35, 320.0, 4, smooth_sigma=5.0)
        Xp_tr = extract_clean_features(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        Xp_te = extract_clean_features(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)

        fold_mats = {
            "Idea2_Harmonics":      (X2_d[tr], X2_d[te]),
            "Idea3_Filter_Tau":     (i3_tr["Idea3_Filter_Tau"], i3_te["Idea3_Filter_Tau"]),
            "Idea3_Origin_Realign": (i3_tr["Idea3_Origin_Realign"], i3_te["Idea3_Origin_Realign"]),
            "Idea3_Combined":       (i3_tr["Idea3_Combined"], i3_te["Idea3_Combined"]),
            "MFCC_d_dd":            (Xm_d[tr], Xm_d[te]),
            "PreSignal_orig":       (Xp_tr, Xp_te),
        }
        p_fold = {}
        for k, (Xtr, Xte) in fold_mats.items():
            dims_d[k] = int(Xtr.shape[1])
            rf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xtr, y_d[tr])
            p_fold[k] = smooth_session_scores(rf.predict_proba(Xte)[:, 1], sess_d[te], win=3)

        p_fold["Fusion Idea2+MFCC"] = 0.5 * p_fold["Idea2_Harmonics"] + 0.5 * p_fold["MFCC_d_dd"]
        p_fold["Fusion Idea3+MFCC"] = 0.5 * p_fold["Idea3_Combined"] + 0.5 * p_fold["MFCC_d_dd"]
        p_fold["Fusion Idea3+Orig"] = 0.5 * p_fold["Idea3_Combined"] + 0.5 * p_fold["PreSignal_orig"]
        p_fold["Fusion Orig+MFCC"] = 0.5 * p_fold["PreSignal_orig"] + 0.5 * p_fold["MFCC_d_dd"]
        p_fold["Fusion Idea3+Orig+MF"] = (p_fold["Idea3_Combined"] + p_fold["PreSignal_orig"] + p_fold["MFCC_d_dd"]) / 3.0

        for k, pr in p_fold.items():
            m = bin_metrics(y_d[te], pr)
            for mk in m:
                d_m[k][mk].append(m[mk])

    res_d = {}
    for k in all_keys_d:
        r = {mk: float(np.mean(d_m[k][mk])) for mk in ["auc", "eer", "spec95"]}
        if k in dims_d:
            r["dims"] = dims_d[k]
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

    X2_w = extract_idea2_inertial(Ww, L=64, n_sub=10)
    Xm_w = extract_mfcc_delta_inertial(Ww, fs=20.0, frame_s=2.0, n_ceps=10)

    all_keys_w = all_keys_d
    probs_w = {k: np.zeros((len(y_idx), n_cls)) for k in all_keys_w}
    emask = np.zeros(len(y_idx), dtype=bool)
    dims_w = {}

    for tr, te in folds:
        emask[te] = True
        eps_w = fit_eps_abs(Ww[tr])
        i3_tr = extract_idea3_inertial(Ww[tr], 20.0, eps_w, -0.50, 0.35, 450.0, 6, smooth_sigma=4.0)
        i3_te = extract_idea3_inertial(Ww[te], 20.0, eps_w, -0.50, 0.35, 450.0, 6, smooth_sigma=4.0)
        Xp_tr = extract_clean_features(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        Xp_te = extract_clean_features(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)

        fold_mats = {
            "Idea2_Harmonics":      (X2_w[tr], X2_w[te]),
            "Idea3_Filter_Tau":     (i3_tr["Idea3_Filter_Tau"], i3_te["Idea3_Filter_Tau"]),
            "Idea3_Origin_Realign": (i3_tr["Idea3_Origin_Realign"], i3_te["Idea3_Origin_Realign"]),
            "Idea3_Combined":       (i3_tr["Idea3_Combined"], i3_te["Idea3_Combined"]),
            "MFCC_d_dd":            (Xm_w[tr], Xm_w[te]),
            "PreSignal_orig":       (Xp_tr, Xp_te),
        }
        for k, (Xtr, Xte) in fold_mats.items():
            dims_w[k] = int(Xtr.shape[1])
            rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xtr, y_idx[tr])
            probs_w[k][te] = rf.predict_proba(Xte)

        probs_w["Fusion Idea2+MFCC"][te] = 0.5 * probs_w["Idea2_Harmonics"][te] + 0.5 * probs_w["MFCC_d_dd"][te]
        probs_w["Fusion Idea3+MFCC"][te] = 0.5 * probs_w["Idea3_Combined"][te] + 0.5 * probs_w["MFCC_d_dd"][te]
        probs_w["Fusion Idea3+Orig"][te] = 0.5 * probs_w["Idea3_Combined"][te] + 0.5 * probs_w["PreSignal_orig"][te]
        probs_w["Fusion Orig+MFCC"][te] = 0.5 * probs_w["PreSignal_orig"][te] + 0.5 * probs_w["MFCC_d_dd"][te]
        probs_w["Fusion Idea3+Orig+MF"][te] = (probs_w["Idea3_Combined"][te] + probs_w["PreSignal_orig"][te] + probs_w["MFCC_d_dd"][te]) / 3.0

    res_w = {}
    y_ev = y_idx[emask]
    for k in all_keys_w:
        mat = probs_w[k][emask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        if k in dims_w:
            r["dims"] = dims_w[k]
        res_w[k] = r
        dstr = f"({r['dims']:4d}d)" if "dims" in r else "       "
        print(f"  {k:<22} {dstr} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w
    print(f"  [WISDM done in {time.perf_counter() - tw:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "00_idea2_idea3_3domains.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Idea 2 & Idea 3 results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
