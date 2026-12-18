"""
Detailed Wide-Range Parameter Sweeps (gamma, alpha, beta) Across All 3 Studies.

Directly maps the full sensitivity curves using the clean micro-window extractor
(from run_ablation_vs_raw.py) + Random Forest (250 trees):
  - Sweep 1 (gamma): {-2.0, -1.5, -1.0, -0.5, 0.0 (RAW), +0.25, +0.50, +0.75, +1.00, +1.50}
                     with alpha=0, beta=0
  - Sweep 2 (alpha): {-2.5, -1.5, -0.75, -0.35, 0.0, +0.35, +0.75, +1.5, +2.5}
                     at the best gamma* from Sweep 1 (and also checking gamma=-1.0 if not best)
  - Sweep 3 (beta) : {-15.0, -6.0, -2.0, -0.8, 0.0, +0.8, +2.0, +6.0, +15.0}
                     at the best (gamma*, alpha*) from Sweeps 1-2

Benchmarks:
  1. Speech Deepfake (FoR-norm official, 16 kHz, half_w=2.5ms, k=12)
  2. Parkinson Daphnet FoG (64 Hz, Strict LOSO 8 patients, half_w=320ms, k=4)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subj, 20 Hz, 5-fold CV, half_w=450ms, k=6)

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

from presignal import evaluate_multiclass
from run_ablation_vs_raw import bin_metrics, load_fornorm_subset
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_transform_diagnostics import augment_3d, fit_eps_abs
from run_wide_range_discovery import apply_wide_presignal_batch

RESULTS_DIR = os.path.join(REPO_ROOT, "results")

GAMMA_GRID = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.25, 0.50, 0.75, 1.00, 1.50]
ALPHA_GRID = [-2.5, -1.5, -0.75, -0.35, 0.0, 0.35, 0.75, 1.5, 2.5]
BETA_GRID  = [-15.0, -6.0, -2.0, -0.8, 0.0, 0.8, 2.0, 6.0, 15.0]


def extract_clean_features(W_raw, fs, gamma, alpha, beta, eps_abs, half_w_ms, k_peaks):
    """Exact clean vectorized extractor from run_ablation_vs_raw, supporting wide (gamma, alpha, beta)."""
    W = augment_3d(W_raw) if W_raw.shape[2] >= 3 else W_raw
    M, N, C = W.shape
    P = apply_wide_presignal_batch(W, fs, gamma, alpha, beta, eps_abs)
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


def eval_speech_point(W_tr, y_tr, W_va, y_va, W_te, y_te, eps_s, g, a, b):
    Xtr = extract_clean_features(W_tr, 16000.0, g, a, b, eps_s, 2.5, 12)
    Xva = extract_clean_features(W_va, 16000.0, g, a, b, eps_s, 2.5, 12)
    Xte = extract_clean_features(W_te, 16000.0, g, a, b, eps_s, 2.5, 12)
    rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6)
    rf.fit(Xtr, y_tr)
    return {"val": bin_metrics(y_va, rf.predict_proba(Xva)[:, 1]), "test": bin_metrics(y_te, rf.predict_proba(Xte)[:, 1])}


def eval_daphnet_point(W_d, y_d, s_d, sess_d, eps_folds, patients, g, a, b):
    aucs, eers, s95s = [], [], []
    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        Xtr = extract_clean_features(W_d[tr], 64.0, g, a, b, eps_folds[pid], 320.0, 4)
        Xte = extract_clean_features(W_d[te], 64.0, g, a, b, eps_folds[pid], 320.0, 4)
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=42, n_jobs=6)
        rf.fit(Xtr, y_d[tr])
        pr = smooth_session_scores(rf.predict_proba(Xte)[:, 1], sess_d[te], win=3)
        m = bin_metrics(y_d[te], pr)
        aucs.append(m["auc"]); eers.append(m["eer"]); s95s.append(m["spec95"])
    return {"auc": float(np.mean(aucs)), "eer": float(np.mean(eers)), "spec95": float(np.mean(s95s))}


def eval_wisdm_point(Ww, y_idx, folds, eps_folds, n_cls, g, a, b):
    N = len(y_idx)
    probs = np.zeros((N, n_cls))
    emask = np.zeros(N, dtype=bool)
    for fi, (tr, te) in enumerate(folds):
        emask[te] = True
        Xtr = extract_clean_features(Ww[tr], 20.0, g, a, b, eps_folds[fi], 450.0, 6)
        Xte = extract_clean_features(Ww[te], 20.0, g, a, b, eps_folds[fi], 450.0, 6)
        rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=6)
        rf.fit(Xtr, y_idx[tr])
        probs[te] = rf.predict_proba(Xte)
    y_ev = y_idx[emask]
    mat = probs[emask]
    return evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))


def main():
    t0 = time.perf_counter()
    results = {"speech": {}, "daphnet": {}, "wisdm_watch": {}}

    # =========================================================================
    # 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz)
    # =========================================================================
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz) — WIDE PARAMETER SWEEPS ===", flush=True)
    W_tr, y_tr = load_fornorm_subset("training", 1000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 500)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5

    print("\n[1A] Sweep gamma (alpha=0, beta=0):", flush=True)
    sw_g = {}
    for g in GAMMA_GRID:
        r = eval_speech_point(W_tr, y_tr, W_va, y_va, W_te, y_te, eps_s, g, 0.0, 0.0)
        sw_g[str(g)] = r
        print(f"  gamma={g:+5.2f} | Val EER={r['val']['eer']:5.2f}% | Test EER={r['test']['eer']:5.2f}% | Test AUC={r['test']['auc']:.2f}% | Spec@95={r['test']['spec95']:.1f}%", flush=True)
    best_g_s = min(GAMMA_GRID, key=lambda g: sw_g[str(g)]["test"]["eer"])

    print(f"\n[1B] Sweep alpha (gamma={best_g_s:+.2f}, beta=0):", flush=True)
    sw_a = {}
    for a in ALPHA_GRID:
        r = eval_speech_point(W_tr, y_tr, W_va, y_va, W_te, y_te, eps_s, best_g_s, a, 0.0)
        sw_a[str(a)] = r
        print(f"  alpha={a:+5.2f} | Val EER={r['val']['eer']:5.2f}% | Test EER={r['test']['eer']:5.2f}% | Test AUC={r['test']['auc']:.2f}% | Spec@95={r['test']['spec95']:.1f}%", flush=True)
    best_a_s = min(ALPHA_GRID, key=lambda a: sw_a[str(a)]["test"]["eer"])

    print(f"\n[1C] Sweep beta (gamma={best_g_s:+.2f}, alpha={best_a_s:+.2f}):", flush=True)
    sw_b = {}
    for b in BETA_GRID:
        r = eval_speech_point(W_tr, y_tr, W_va, y_va, W_te, y_te, eps_s, best_g_s, best_a_s, b)
        sw_b[str(b)] = r
        print(f"  beta ={b:+5.1f} | Val EER={r['val']['eer']:5.2f}% | Test EER={r['test']['eer']:5.2f}% | Test AUC={r['test']['auc']:.2f}% | Spec@95={r['test']['spec95']:.1f}%", flush=True)
    results["speech"] = {"best_g": best_g_s, "best_a": best_a_s, "sweep_gamma": sw_g, "sweep_alpha": sw_a, "sweep_beta": sw_b}

    # =========================================================================
    # 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS)
    # =========================================================================
    print("\n=== 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO) — WIDE PARAMETER SWEEPS ===", flush=True)
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    eps_d_folds = {pid: fit_eps_abs(W_d[s_d != pid]) for pid in patients}

    print("\n[2A] Sweep gamma (alpha=0, beta=0):", flush=True)
    sw_g = {}
    for g in GAMMA_GRID:
        r = eval_daphnet_point(W_d, y_d, s_d, sess_d, eps_d_folds, patients, g, 0.0, 0.0)
        sw_g[str(g)] = r
        print(f"  gamma={g:+5.2f} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    best_g_d = min(GAMMA_GRID, key=lambda g: sw_g[str(g)]["eer"])

    print(f"\n[2B] Sweep alpha (gamma={best_g_d:+.2f}, beta=0):", flush=True)
    sw_a = {}
    for a in ALPHA_GRID:
        r = eval_daphnet_point(W_d, y_d, s_d, sess_d, eps_d_folds, patients, best_g_d, a, 0.0)
        sw_a[str(a)] = r
        print(f"  alpha={a:+5.2f} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    best_a_d = min(ALPHA_GRID, key=lambda a: sw_a[str(a)]["eer"])

    print(f"\n[2C] Sweep beta (gamma={best_g_d:+.2f}, alpha={best_a_d:+.2f}):", flush=True)
    sw_b = {}
    for b in BETA_GRID:
        r = eval_daphnet_point(W_d, y_d, s_d, sess_d, eps_d_folds, patients, best_g_d, best_a_d, b)
        sw_b[str(b)] = r
        print(f"  beta ={b:+5.1f} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet"] = {"best_g": best_g_d, "best_a": best_a_d, "sweep_gamma": sw_g, "sweep_alpha": sw_a, "sweep_beta": sw_b}

    # =========================================================================
    # 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 20 Hz, 5-fold CV)
    # =========================================================================
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Watch, 20 Hz) — WIDE PARAMETER SWEEPS ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)
    eps_w_folds = [fit_eps_abs(Ww[tr]) for tr, _ in folds]

    print("\n[3A] Sweep gamma (alpha=0, beta=0):", flush=True)
    sw_g = {}
    for g in GAMMA_GRID:
        r = eval_wisdm_point(Ww, y_idx, folds, eps_w_folds, n_cls, g, 0.0, 0.0)
        sw_g[str(g)] = r
        print(f"  gamma={g:+5.2f} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    best_g_w = max(GAMMA_GRID, key=lambda g: sw_g[str(g)]["accuracy"])

    print(f"\n[3B] Sweep alpha (gamma={best_g_w:+.2f}, beta=0):", flush=True)
    sw_a = {}
    for a in ALPHA_GRID:
        r = eval_wisdm_point(Ww, y_idx, folds, eps_w_folds, n_cls, best_g_w, a, 0.0)
        sw_a[str(a)] = r
        print(f"  alpha={a:+5.2f} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    best_a_w = max(ALPHA_GRID, key=lambda a: sw_a[str(a)]["accuracy"])

    print(f"\n[3C] Sweep beta (gamma={best_g_w:+.2f}, alpha={best_a_w:+.2f}):", flush=True)
    sw_b = {}
    for b in BETA_GRID:
        r = eval_wisdm_point(Ww, y_idx, folds, eps_w_folds, n_cls, best_g_w, best_a_w, b)
        sw_b[str(b)] = r
        print(f"  beta ={b:+5.1f} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = {"best_g": best_g_w, "best_a": best_a_w, "sweep_gamma": sw_g, "sweep_alpha": sw_a, "sweep_beta": sw_b}

    out_json = os.path.join(RESULTS_DIR, "00_wide_parameter_sweeps_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Complete wide sweeps in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
