"""
Head-to-Head Evaluation: Best Pre-Signal System vs. MFCC + Delta + Delta-Delta
Across All 3 Domains (Speech Deepfake, Parkinson FoG, Gait Biometrics).

Directly answers two fundamental scientific questions with strict zero leakage:
  1. Does Pure Pre-Signal match or outperform standard MFCC + Delta + Delta-Delta
     using the exact same Random Forest classifier?
  2. Does fusing Pre-Signal with MFCC + Delta + Delta-Delta (unbiased 50/50 late
     probability average, zero test tuning) yield genuine complementary gains?

Domains:
  1. Speech Deepfake (FoR-norm official, 16 kHz, 4000 train -> 1000 val / 2000 test)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold contiguous CV)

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
from run_transform_diagnostics import augment_3d, fit_eps_abs
from run_wide_parameter_sweeps import extract_clean_features

RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def _mel_filterbank(n_fft: int, fs: float, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    m_pts = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    h_pts = mel2hz(m_pts)
    bins = np.floor((n_fft + 1) * h_pts / fs).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        if f_c > f_l:
            fb[m - 1, f_l:f_c] = (np.arange(f_l, f_c) - f_l) / (f_c - f_l)
        if f_r > f_c:
            fb[m - 1, f_c:f_r] = (f_r - np.arange(f_c, f_r)) / (f_r - f_c)
        if f_l == f_c == f_r and f_c < fb.shape[1]:
            fb[m - 1, f_c] = 1.0
    return fb


def _delta(mat: np.ndarray) -> np.ndarray:
    """First-order temporal delta along frame axis 0."""
    if mat.shape[0] < 2:
        return np.zeros_like(mat)
    pad = np.pad(mat, ((1, 1), (0, 0)), mode="edge")
    return 0.5 * (pad[2:] - pad[:-2])


def extract_mfcc_delta_speech(W: np.ndarray, fs: float = 16000.0, n_mfcc: int = 20) -> np.ndarray:
    """Standard speech MFCC (20) + Delta (20) + Delta-Delta (20) -> mean & std = 120 features."""
    M, N, _ = W.shape
    frame_len = int(round(0.025 * fs))  # 25 ms = 400
    hop = int(round(0.010 * fs))        # 10 ms = 160
    n_fft = 512
    win = np.hamming(frame_len)
    fb = _mel_filterbank(n_fft, fs, n_mels=26, fmin=80.0, fmax=fs / 2.0)

    out = np.zeros((M, 6 * n_mfcc), dtype=np.float64)
    starts = np.arange(0, N - frame_len + 1, hop)
    for i in range(M):
        x = W[i, :, 0]
        # Pre-emphasis
        xp = np.append(x[0], x[1:] - 0.97 * x[:-1])
        frames = np.stack([xp[s : s + frame_len] * win for s in starts], axis=0)
        pow_spec = (np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2) / n_fft
        mel_e = np.log(pow_spec @ fb.T + 1e-10)
        mfcc = fft_dct(mel_e, type=2, norm="ortho", axis=1)[:, :n_mfcc]
        d1 = _delta(mfcc)
        d2 = _delta(d1)
        feat = np.hstack([mfcc, d1, d2])
        out[i] = np.concatenate([np.mean(feat, axis=0), np.std(feat, axis=0)])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_mfcc_delta_inertial(W_raw: np.ndarray, fs: float, frame_s: float = 1.0, n_ceps: int = 10) -> np.ndarray:
    """
    Standard inertial MFCC + Delta + Delta-Delta across all channels + 3D magnitudes:
    log-spaced triangular filterbank from 0.3 Hz to fs/2 on overlapping short frames,
    followed by DCT -> cepstra, Delta, Delta-Delta -> mean & std per channel.
    """
    W = augment_3d(W_raw)
    M, N, C = W.shape
    frame_len = max(16, min(N, int(round(frame_s * fs))))
    hop = max(8, frame_len // 2)
    n_fft = max(32, 1 << int(np.ceil(np.log2(frame_len))))
    win = np.hamming(frame_len)

    # Log-spaced filterbank tailored to inertial frequencies [0.3 Hz .. fs/2]
    n_banks = 14
    f_pts = np.geomspace(0.3, fs / 2.0, n_banks + 2)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    fb = np.zeros((n_banks, len(freqs)), dtype=np.float64)
    for b in range(n_banks):
        fl, fc, fr = f_pts[b], f_pts[b + 1], f_pts[b + 2]
        left = (freqs >= fl) & (freqs <= fc)
        right = (freqs >= fc) & (freqs <= fr)
        if np.any(left) and fc > fl:
            fb[b, left] = (freqs[left] - fl) / (fc - fl)
        if np.any(right) and fr > fc:
            fb[b, right] = (fr - freqs[right]) / (fr - fc)
        if np.sum(fb[b]) < 1e-9:
            fb[b, int(np.argmin(np.abs(freqs - fc)))] = 1.0

    starts = np.arange(0, N - frame_len + 1, hop)
    if len(starts) == 0:
        starts = np.array([0])

    out = np.zeros((M, C, 6 * n_ceps), dtype=np.float64)
    for i in range(M):
        for c in range(C):
            x = W[i, :, c] - np.mean(W[i, :, c])
            frames = np.stack([x[s : s + frame_len] * win for s in starts], axis=0)
            pow_spec = (np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2) / n_fft
            log_b = np.log(pow_spec @ fb.T + 1e-10)
            ceps = fft_dct(log_b, type=2, norm="ortho", axis=1)[:, :n_ceps]
            d1 = _delta(ceps)
            d2 = _delta(d1)
            feat = np.hstack([ceps, d1, d2])
            out[i, c] = np.concatenate([np.mean(feat, axis=0), np.std(feat, axis=0)])
    return np.nan_to_num(out.reshape(M, -1), nan=0.0, posinf=0.0, neginf=0.0)


def main():
    t0 = time.perf_counter()
    results = {}

    # =========================================================================
    # 1. SPEECH DEEPFAKE (FoR-norm official, 16 kHz, 4000 train -> 1000 val / 2000 test)
    # =========================================================================
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, 4000 train -> 2000 test) ===", flush=True)
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 1000)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5

    Xm_tr = extract_mfcc_delta_speech(W_tr, 16000.0)
    Xm_va = extract_mfcc_delta_speech(W_va, 16000.0)
    Xm_te = extract_mfcc_delta_speech(W_te, 16000.0)

    Xp_tr = extract_clean_features(W_tr, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_va = extract_clean_features(W_va, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_te = extract_clean_features(W_te, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)

    rf_m = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(Xm_tr, y_tr)
    rf_p = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(Xp_tr, y_tr)

    pm_va, pm_te = rf_m.predict_proba(Xm_va)[:, 1], rf_m.predict_proba(Xm_te)[:, 1]
    pp_va, pp_te = rf_p.predict_proba(Xp_va)[:, 1], rf_p.predict_proba(Xp_te)[:, 1]
    pf_va, pf_te = 0.5 * pm_va + 0.5 * pp_va, 0.5 * pm_te + 0.5 * pp_te

    res_s = {}
    for name, pv, pt in [("MFCC_d_dd", pm_va, pm_te), ("PreSignal_best", pp_va, pp_te), ("Fusion_50_50", pf_va, pf_te)]:
        mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[name] = {"val": mv, "test": mt}
        print(
            f"  {name:<16} | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | "
            f"Test AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%",
            flush=True,
        )
    results["speech_fornorm"] = res_s

    # =========================================================================
    # 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS)
    # =========================================================================
    print("\n=== 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS) ===", flush=True)
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    Xm_d = extract_mfcc_delta_inertial(W_d, fs=64.0, frame_s=1.0, n_ceps=10)

    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in ["MFCC_d_dd", "PreSignal_best", "Fusion_50_50"]}
    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        eps_d = fit_eps_abs(W_d[tr])
        Xp_tr = extract_clean_features(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        Xp_te = extract_clean_features(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)

        rf_m = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xm_d[tr], y_d[tr])
        rf_p = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xp_tr, y_d[tr])

        pm = smooth_session_scores(rf_m.predict_proba(Xm_d[te])[:, 1], sess_d[te], win=3)
        pp = smooth_session_scores(rf_p.predict_proba(Xp_te)[:, 1], sess_d[te], win=3)
        pf = 0.5 * pm + 0.5 * pp

        for k, pr in [("MFCC_d_dd", pm), ("PreSignal_best", pp), ("Fusion_50_50", pf)]:
            m = bin_metrics(y_d[te], pr)
            for mk in m:
                d_m[k][mk].append(m[mk])

    res_d = {}
    for k in ["MFCC_d_dd", "PreSignal_best", "Fusion_50_50"]:
        r = {mk: float(np.mean(d_m[k][mk])) for mk in ["auc", "eer", "spec95"]}
        res_d[k] = r
        print(f"  {k:<16} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = res_d

    # =========================================================================
    # 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 20 Hz, 5-fold CV)
    # =========================================================================
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 20 Hz, 5-fold CV) ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)

    Xm_w = extract_mfcc_delta_inertial(Ww, fs=20.0, frame_s=2.0, n_ceps=10)
    probs = {k: np.zeros((len(y_idx), n_cls)) for k in ["MFCC_d_dd", "PreSignal_best", "Fusion_50_50"]}
    emask = np.zeros(len(y_idx), dtype=bool)

    for tr, te in folds:
        emask[te] = True
        eps_w = fit_eps_abs(Ww[tr])
        Xp_tr = extract_clean_features(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        Xp_te = extract_clean_features(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)

        rf_m = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xm_w[tr], y_idx[tr])
        rf_p = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xp_tr, y_idx[tr])

        pm = rf_m.predict_proba(Xm_w[te])
        pp = rf_p.predict_proba(Xp_te)
        probs["MFCC_d_dd"][te] = pm
        probs["PreSignal_best"][te] = pp
        probs["Fusion_50_50"][te] = 0.5 * pm + 0.5 * pp

    res_w = {}
    y_ev = y_idx[emask]
    for k in ["MFCC_d_dd", "PreSignal_best", "Fusion_50_50"]:
        mat = probs[k][emask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        res_w[k] = r
        print(f"  {k:<16} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w

    out_json = os.path.join(RESULTS_DIR, "00_presignal_vs_mfcc_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Head-to-head MFCC vs Pre-Signal in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
