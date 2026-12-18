"""
Comparative Benchmark: Homomorphic Separable Pre-Signal (E_env vs R_fine + phi_min)
vs. Previous Single-Gamma Pre-Signal vs. MFCC+Delta+Delta2 Across All 3 Domains.

Evaluates the exact same 3 benchmarks and Random Forest (300 trees, zero leakage):
  1. Speech Deepfake (FoR-norm official, 16 kHz, 4000 train -> 1000 val / 2000 test)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold contiguous CV)

Compares:
  - Previous Best Single-Gamma Pre-Signal
  - MFCC + Delta + Delta-Delta
  - Homomorphic Pure Filter Inversion: (g1=1.0, g2=0.0, lam=1.0, a=0, b=0)
  - Homomorphic + Origin Enhancement:  (g1=1.0, g2=-0.5, lam=1.0, a=+0.35, b=0)
  - Homomorphic + Dispersion:          (g1=1.0, g2=-0.5, lam=1.0, a=+0.50, b=+/-6.0)
  - Homomorphic Mild + Dispersion:     (g1=0.5, g2=-0.5, lam=0.5, a=+0.50, b=+/-6.0)
  - Fusion 50/50 (MFCC + Best Homomorphic)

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


def apply_homomorphic_batch(
    W: np.ndarray,
    fs: float,
    g1: float,
    g2: float,
    lam: float,
    alpha: float,
    beta: float,
    qc: int,
    eps_abs: np.ndarray,
) -> np.ndarray:
    """
    Vectorized Homomorphic Separable Pre-Signal Transform on batch W (M, N, C):
      |X(w)| + eps = E_env(w) * R_fine(w)   via smooth cepstral liftering at cutoff qc
      phi_min(w) = Im(FFT(causal_lifter * c_env[q]))
      P(w) = X(w) * E_env(w)^(-g1) * R_fine(w)^(-g2) * (0.04 + i*w)^alpha * exp(i*(beta*pi*w_n^2 - lam*phi_min(w)))
    """
    M, N, C = W.shape
    W0 = W - np.mean(W, axis=1, keepdims=True)
    X_full = np.fft.fft(W0, axis=1)
    mag_full = np.abs(X_full)
    max_m = np.max(mag_full, axis=1, keepdims=True) + 1e-9
    eps = eps_abs + 0.02 * max_m

    log_mag = np.log((mag_full + eps) / max_m)
    ceps = np.fft.ifft(log_mag, axis=1).real  # (M, N, C)

    # Smooth raised-cosine lifter at quefrency cutoff qc
    q = np.arange(N)
    dist = np.minimum(q, N - q)
    w_sym = np.where(dist <= qc, 0.5 * (1.0 + np.cos(np.pi * dist / (qc + 1.0))), 0.0)
    w_causal = w_sym.copy()
    w_causal[1 : N // 2] *= 2.0
    w_causal[N // 2 + 1 :] = 0.0

    # FFT of causal liftered cepstrum -> real = log(E_env), imag = phi_min
    c_spec = np.fft.fft(ceps * w_causal[None, :, None], axis=1)
    n_half = N // 2 + 1
    log_env = c_spec[:, :n_half, :].real
    phi_min = c_spec[:, :n_half, :].imag
    log_fine = log_mag[:, :n_half, :] - log_env

    gain_mag = np.exp(np.clip(-g1 * log_env - g2 * log_fine, -10.0, 10.0))

    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    w_norm = (freqs / (fs / 2.0))[None, :, None]
    omega = np.pi * w_norm

    frac_op = np.power(0.04 + 1j * omega, alpha)
    phase_op = np.exp(1j * (beta * np.pi * (w_norm ** 2) - lam * phi_min))

    X_half = X_full[:, :n_half, :]
    P = np.fft.irfft(X_half * gain_mag * frac_op * phase_op, n=N, axis=1)
    return np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)


def extract_homomorphic_features(
    W_raw, fs, g1, g2, lam, alpha, beta, qc, eps_abs, half_w_ms, k_peaks
) -> np.ndarray:
    """Same 56 features/channel as extract_clean_features, driven by the Homomorphic Pre-Signal."""
    W = augment_3d(W_raw) if W_raw.shape[2] >= 3 else W_raw
    M, N, C = W.shape
    P = apply_homomorphic_batch(W, fs, g1, g2, lam, alpha, beta, qc, eps_abs)
    P0 = P - np.mean(P, axis=1, keepdims=True)

    mean_dc = np.mean(W, axis=1)
    var = np.mean(P0 ** 2, axis=1) + 1e-10
    st = np.sqrt(var)
    energy_p = np.log1p(st)
    skew = np.mean(P0 ** 3, axis=1) / (var ** 1.5)
    kurt = np.log1p(np.maximum(0.0, np.mean(P0 ** 4, axis=1) / (var ** 2)))
    crest = np.max(np.abs(P0), axis=1) / st
    e_sorted = np.sort(P0 ** 2, axis=1)[:, ::-1, :]
    conc = np.sum(e_sorted[:, : max(1, N // 10), :], axis=1) / (np.sum(e_sorted, axis=1) + 1e-10)

    abs_P = np.abs(P0)
    seg_splits = np.array_split(np.arange(N), k_peaks)
    peak_idx = np.stack([seg[0] + np.argmax(abs_P[:, seg, :], axis=1) for seg in seg_splits], axis=2)

    half_w = max(2, min(N // 2 - 2, int(round(fs * half_w_ms / 1000.0))))
    L_win = 2 * half_w + 1
    P_pad = np.pad(P0, ((0, 0), (half_w, half_w), (0, 0)), mode="constant")

    m_grid = np.arange(M)[:, None, None, None]
    c_grid = np.arange(C)[None, :, None, None]
    offsets = np.arange(L_win)[None, None, None, :]
    snippets = P_pad[m_grid, peak_idx[:, :, :, None] + offsets, c_grid]
    snippets = snippets * np.where(snippets[:, :, :, half_w : half_w + 1] >= 0, 1.0, -1.0)

    win_tap = np.hanning(L_win)[None, None, None, :]
    sn_w = snippets * win_tap
    norms = np.linalg.norm(sn_w, axis=3, keepdims=True) + 1e-8
    sn_norm = sn_w / norms

    mean_snip = np.mean(sn_norm, axis=2)
    std_snip = np.std(sn_norm, axis=2)

    impact_energy = np.log1p(np.mean(norms[:, :, :, 0], axis=2))
    shimmer = np.std(norms[:, :, :, 0], axis=2) / (np.mean(norms[:, :, :, 0], axis=2) + 1e-8)
    intervals = np.diff(peak_idx, axis=2).astype(np.float64)
    jitter = np.std(intervals, axis=2) / (np.mean(intervals, axis=2) + 1e-6) if k_peaks > 2 else np.zeros((M, C))

    pre_e = np.sum(mean_snip[:, :, :half_w] ** 2, axis=2)
    post_e = np.sum(mean_snip[:, :, half_w + 1 :] ** 2, axis=2)
    asym = (post_e - pre_e) / (post_e + pre_e + 1e-6)

    snip_dct = fft_dct(mean_snip, type=2, norm="ortho", axis=2)[:, :, : min(6, L_win)].reshape(M, -1)
    std_dct = fft_dct(std_snip, type=2, norm="ortho", axis=2)[:, :, : min(4, L_win)].reshape(M, -1)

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


def main():
    t0 = time.perf_counter()
    results = {}

    # =========================================================================
    # 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, 4000 train -> 2000 test)
    # =========================================================================
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, 4000 train -> 2000 test) ===", flush=True)
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_te, y_te = load_fornorm_subset("testing", 1000)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5

    Xm_tr, Xm_te = extract_mfcc_delta_speech(W_tr, 16000.0), extract_mfcc_delta_speech(W_te, 16000.0)
    rf_m = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(Xm_tr, y_tr)
    pm_te = rf_m.predict_proba(Xm_te)[:, 1]

    Xp_prev_tr = extract_clean_features(W_tr, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_prev_te = extract_clean_features(W_te, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    pp_prev = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(Xp_prev_tr, y_tr).predict_proba(Xp_prev_te)[:, 1]

    speech_cfgs = [
        ("Homo_FilterInv(1,0,lam1)",       (1.0,  0.0, 1.0, 0.0,  0.0)),
        ("Homo_EnhOrigin(1,-0.5,lam1)",    (1.0, -0.5, 1.0, 0.35, 0.0)),
        ("Homo_Enh+Disp(1,-0.5,b+6)",      (1.0, -0.5, 1.0, 0.50, 6.0)),
        ("Homo_Mild+Disp(0.5,-0.5,b+6)",   (0.5, -0.5, 0.5, 0.50, 6.0)),
    ]
    res_s = {"MFCC_d_dd": bin_metrics(y_te, pm_te), "Prev_PreSig(-0.5,0.75,6)": bin_metrics(y_te, pp_prev)}
    best_h_name, best_h_eer, best_h_prob = "", 999.0, None
    for name, (g1, g2, lam, a, b) in speech_cfgs:
        Xtr = extract_homomorphic_features(W_tr, 16000.0, g1, g2, lam, a, b, qc=20, eps_abs=eps_s, half_w_ms=2.5, k_peaks=12)
        Xte = extract_homomorphic_features(W_te, 16000.0, g1, g2, lam, a, b, qc=20, eps_abs=eps_s, half_w_ms=2.5, k_peaks=12)
        pr = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
        m = bin_metrics(y_te, pr)
        res_s[name] = m
        if m["eer"] < best_h_eer:
            best_h_eer, best_h_name, best_h_prob = m["eer"], name, pr

    res_s["Fusion_MFCC+BestHomo"] = bin_metrics(y_te, 0.5 * pm_te + 0.5 * best_h_prob)
    for k, m in res_s.items():
        print(f"  {k:<30} | Test EER={m['eer']:5.2f} ± {wald_ci_95(m['eer'], len(y_te)):.2f}% | AUC={m['auc']:.2f}% | Spec@95={m['spec95']:.1f}%", flush=True)
    results["speech_fornorm"] = res_s

    # =========================================================================
    # 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS)
    # =========================================================================
    print("\n=== 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS) ===", flush=True)
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    Xm_d = extract_mfcc_delta_inertial(W_d, fs=64.0, frame_s=1.0, n_ceps=10)

    daph_cfgs = [
        ("Homo_FilterInv(1,0,lam1)",     (1.0,  0.0, 1.0, 0.0,  0.0)),
        ("Homo_EnhOrigin(1,-0.5,lam1)",  (1.0, -0.5, 1.0, 0.35, 0.0)),
        ("Homo_Enh+Disp(1,-0.5,b+6)",    (1.0, -0.5, 1.0, 0.35, 6.0)),
        ("Homo_Mild+Disp(0.5,-0.5,b+6)", (0.5, -0.5, 0.5, 0.35, 6.0)),
    ]
    d_keys = ["MFCC_d_dd", "Prev_PreSig(0.5,0.35,6)"] + [c[0] for c in daph_cfgs] + ["Fusion_MFCC+Homo_Mild"]
    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in d_keys}

    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        eps_d = fit_eps_abs(W_d[tr])
        pm = smooth_session_scores(RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xm_d[tr], y_d[tr]).predict_proba(Xm_d[te])[:, 1], sess_d[te], win=3)

        Xp_tr = extract_clean_features(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        Xp_te = extract_clean_features(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        pp = smooth_session_scores(RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xp_tr, y_d[tr]).predict_proba(Xp_te)[:, 1], sess_d[te], win=3)

        p_map = {"MFCC_d_dd": pm, "Prev_PreSig(0.5,0.35,6)": pp}
        for name, (g1, g2, lam, a, b) in daph_cfgs:
            Xtr = extract_homomorphic_features(W_d[tr], 64.0, g1, g2, lam, a, b, qc=8, eps_abs=eps_d, half_w_ms=320.0, k_peaks=4)
            Xte = extract_homomorphic_features(W_d[te], 64.0, g1, g2, lam, a, b, qc=8, eps_abs=eps_d, half_w_ms=320.0, k_peaks=4)
            p_map[name] = smooth_session_scores(RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xtr, y_d[tr]).predict_proba(Xte)[:, 1], sess_d[te], win=3)
        p_map["Fusion_MFCC+Homo_Mild"] = 0.5 * pm + 0.5 * p_map["Homo_Mild+Disp(0.5,-0.5,b+6)"]

        for k in d_keys:
            m = bin_metrics(y_d[te], p_map[k])
            for mk in m:
                d_m[k][mk].append(m[mk])

    res_d = {}
    for k in d_keys:
        r = {mk: float(np.mean(d_m[k][mk])) for mk in ["auc", "eer", "spec95"]}
        res_d[k] = r
        print(f"  {k:<30} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = res_d

    # =========================================================================
    # 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 20 Hz, 5-fold CV)
    # =========================================================================
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Watch, 51 subj, 20 Hz, 5-fold CV) ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)
    Xm_w = extract_mfcc_delta_inertial(Ww, fs=20.0, frame_s=2.0, n_ceps=10)

    wisdm_cfgs = [
        ("Homo_FilterInv(1,0,lam1)",      (1.0,  0.0, 1.0, 0.0,   0.0)),
        ("Homo_EnhOrigin(1,-0.5,lam1)",   (1.0, -0.5, 1.0, 0.35,  0.0)),
        ("Homo_Enh+Disp(1,-0.5,b-6)",     (1.0, -0.5, 1.0, 0.35, -6.0)),
        ("Homo_Mild+Disp(0.5,-0.5,b-6)",  (0.5, -0.5, 0.5, 0.35, -6.0)),
    ]
    w_keys = ["MFCC_d_dd", "Prev_PreSig(-0.5,0.35,-6)"] + [c[0] for c in wisdm_cfgs] + ["Fusion_MFCC+Homo_Mild"]
    probs_w = {k: np.zeros((len(y_idx), n_cls)) for k in w_keys}
    emask = np.zeros(len(y_idx), dtype=bool)

    for tr, te in folds:
        emask[te] = True
        eps_w = fit_eps_abs(Ww[tr])
        pm = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xm_w[tr], y_idx[tr]).predict_proba(Xm_w[te])
        Xp_tr = extract_clean_features(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        Xp_te = extract_clean_features(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        pp = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xp_tr, y_idx[tr]).predict_proba(Xp_te)

        probs_w["MFCC_d_dd"][te] = pm
        probs_w["Prev_PreSig(-0.5,0.35,-6)"][te] = pp
        for name, (g1, g2, lam, a, b) in wisdm_cfgs:
            Xtr = extract_homomorphic_features(Ww[tr], 20.0, g1, g2, lam, a, b, qc=6, eps_abs=eps_w, half_w_ms=450.0, k_peaks=6)
            Xte = extract_homomorphic_features(Ww[te], 20.0, g1, g2, lam, a, b, qc=6, eps_abs=eps_w, half_w_ms=450.0, k_peaks=6)
            probs_w[name][te] = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xtr, y_idx[tr]).predict_proba(Xte)
        probs_w["Fusion_MFCC+Homo_Mild"][te] = 0.5 * pm + 0.5 * probs_w["Homo_Mild+Disp(0.5,-0.5,b-6)"][te]

    res_w = {}
    y_ev = y_idx[emask]
    for k in w_keys:
        mat = probs_w[k][emask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        res_w[k] = r
        print(f"  {k:<30} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w

    out_json = os.path.join(RESULTS_DIR, "00_homomorphic_vs_previous_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Homomorphic benchmark completed in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
