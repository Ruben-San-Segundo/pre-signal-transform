"""
Controlled Ablation: Adding 4 Odd-vs-Even Pulse Symmetry / Balance Features (57 -> 61 dims/ch)
Across All 3 Domains:
  1. Speech Deepfake (FoR-norm, 4000 train -> 1000 val / 2000 test, Q1_crest 50%, beta=-15.0)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients, Q4_cons 50%, beta=-20.0)
  3. Gait Biometrics:
       - WISDM-19 Walking Watch (51 subj, 20 Hz, 5-fold CV, Q4_cons 50%, beta=-6.0)
       - UCI HAR70+ (18 older adults, 50 Hz, 5-fold CV, Q4_cons 50%, beta=-15.0)
       - UCI HARTH  (21 free-living adults, 50 Hz, 5-fold CV, Q4_cons 50%, beta=-15.0)

The 4 physical alternation/symmetry features per channel:
  1. sym_energy:   |E_odd - E_even| / (E_odd + E_even + eps)
  2. sym_morph:    cosine similarity <mean(m_odd), mean(m_even)>
  3. sym_timing:   |dt_odd - dt_even| / (dt_odd + dt_even + eps)
  4. sym_ac_ratio: autocorrelation ratio R(T_step) / R(2*T_step) around dominant lag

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
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))

from presignal import (
    augment_3d_magnitudes,
    evaluate_multiclass,
    extract_linear_presignal_features,
    linear_presignal_transform,
    wald_ci_95,
)
from run_ablation_vs_raw import bin_metrics, load_fornorm_subset
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import (
    load_har70_gait,
    load_harth_gait,
    load_wisdm19_10s,
    make_contiguous_block_folds,
)

RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def extract_4_symmetry_features(
    W_raw: np.ndarray,
    fs: float,
    beta: float,
    half_w_ms: float,
    k_pool: int,
    augment_3d_mag: bool = True,
) -> np.ndarray:
    """Compute the 4 odd-vs-even pulse alternation & autocorrelation step/stride symmetry features per channel."""
    arr = np.asarray(W_raw, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    W = augment_3d_magnitudes(arr) if augment_3d_mag else arr
    M, N, C = W.shape
    P = linear_presignal_transform(W, fs=fs, alpha=0.35, beta=beta, gamma=0.0)
    P0 = P - np.mean(P, axis=1, keepdims=True)
    abs_P = np.abs(P0)

    seg_splits = np.array_split(np.arange(N), k_pool)
    peak_idx = np.stack([seg[0] + np.argmax(abs_P[:, seg, :], axis=1) for seg in seg_splits], axis=2)  # (M, C, K)

    half_w = max(2, min(N // 2 - 2, int(round(fs * half_w_ms / 1000.0))))
    L_win = 2 * half_w + 1
    P_pad = np.pad(P0, ((0, 0), (half_w, half_w), (0, 0)), mode="constant")
    m_grid = np.arange(M)[:, None, None, None]
    c_grid = np.arange(C)[None, :, None, None]
    offsets = np.arange(L_win)[None, None, None, :]
    snippets = P_pad[m_grid, peak_idx[:, :, :, None] + offsets, c_grid]
    snippets = snippets * np.where(snippets[:, :, :, half_w : half_w + 1] >= 0, 1.0, -1.0)

    sn_w = snippets * np.hanning(L_win)[None, None, None, :]
    norms = np.linalg.norm(sn_w, axis=3, keepdims=True) + 1e-8
    sn_norm = sn_w / norms  # (M, C, K, L_win)

    # 1. Odd vs Even energy asymmetry
    e_odd = np.mean(norms[:, :, 0::2, 0], axis=2)
    e_even = np.mean(norms[:, :, 1::2, 0], axis=2)
    sym_energy = np.abs(e_odd - e_even) / (e_odd + e_even + 1e-8)

    # 2. Odd vs Even morphological cosine similarity
    m_odd = np.mean(sn_norm[:, :, 0::2, :], axis=2)
    m_even = np.mean(sn_norm[:, :, 1::2, :], axis=2)
    sym_morph = np.sum(m_odd * m_even, axis=2) / (
        np.linalg.norm(m_odd, axis=2) * np.linalg.norm(m_even, axis=2) + 1e-8
    )

    # 3. Odd vs Even inter-peak timing asymmetry
    dts = np.diff(peak_idx, axis=2).astype(np.float64)  # (M, C, K-1)
    if dts.shape[2] >= 2:
        dt_odd = np.mean(dts[:, :, 0::2], axis=2)
        dt_even = np.mean(dts[:, :, 1::2], axis=2)
        sym_timing = np.abs(dt_odd - dt_even) / (dt_odd + dt_even + 1e-8)
    else:
        sym_timing = np.zeros((M, C), dtype=np.float64)

    # 4. Autocorrelation Step-to-Stride ratio R(T_1) / R(2*T_1)
    P_f = np.fft.rfft(P0, axis=1)
    ac = np.fft.irfft(np.abs(P_f) ** 2, n=N, axis=1)
    ac_n = ac / (ac[:, 0:1, :] + 1e-8)
    # Search dominant lag in physical range: inertial [0.25s..0.9s], speech [2ms..15ms]
    if fs >= 1000.0:
        l_min = max(2, int(round(0.002 * fs)))
        l_max = min(N // 4, int(round(0.015 * fs)))
    else:
        l_min = max(2, int(round(0.25 * fs)))
        l_max = min(N // 4, int(round(0.90 * fs)))
    sym_ac = np.zeros((M, C), dtype=np.float64)
    if l_max > l_min + 1:
        sub = ac_n[:, l_min:l_max, :]
        t1 = l_min + np.argmax(sub, axis=1)  # (M, C)
        t2 = np.minimum(N // 2 - 1, 2 * t1)
        mi = np.arange(M)[:, None]
        ci = np.arange(C)[None, :]
        r1 = ac_n[mi, t1, ci]
        r2 = ac_n[mi, t2, ci]
        sym_ac = r1 / (np.abs(r2) + 0.15)

    out = np.hstack([sym_energy, sym_morph, sym_timing, sym_ac])
    return np.nan_to_num(out.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def main():
    t0 = time.perf_counter()
    results = {}

    # 1. SPEECH (FoR-norm, 4000 -> 1000 val / 2000 test)
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, beta=-15.0, Q1_crest 50%, RF-300) ===", flush=True)
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 1000)

    X57_tr = extract_linear_presignal_features(W_tr, 16000.0, -15.0, half_w_ms=2.5, k_pool=24, quality_mode="Q1_crest", keep_frac=0.5)
    X57_va = extract_linear_presignal_features(W_va, 16000.0, -15.0, half_w_ms=2.5, k_pool=24, quality_mode="Q1_crest", keep_frac=0.5)
    X57_te = extract_linear_presignal_features(W_te, 16000.0, -15.0, half_w_ms=2.5, k_pool=24, quality_mode="Q1_crest", keep_frac=0.5)

    S4_tr = extract_4_symmetry_features(W_tr, 16000.0, -15.0, 2.5, 24)
    S4_va = extract_4_symmetry_features(W_va, 16000.0, -15.0, 2.5, 24)
    S4_te = extract_4_symmetry_features(W_te, 16000.0, -15.0, 2.5, 24)

    res_s = {}
    for name, Xtr, Xva, Xte in [
        ("Base_57d", X57_tr, X57_va, X57_te),
        ("Plus_4Sym_61d", np.hstack([X57_tr, S4_tr]), np.hstack([X57_va, S4_va]), np.hstack([X57_te, S4_te])),
    ]:
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=8).fit(Xtr, y_tr)
        mv, mt = bin_metrics(y_va, rf.predict_proba(Xva)[:, 1]), bin_metrics(y_te, rf.predict_proba(Xte)[:, 1])
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[name] = {"dims": int(Xtr.shape[1]), "val": mv, "test": mt}
        print(f"  {name:<16} ({Xtr.shape[1]:3d}d) | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:5.1f}%", flush=True)
    results["speech_fornorm"] = res_s

    # 2. DAPHNET FoG (LOSO 8 pat, beta=-20.0, Q4_cons 50%, RF-300)
    print("\n=== 2. PARKINSON DAPHNET FoG (LOSO 8 pat, beta=-20.0, Q4_cons 50%, RF-300) ===", flush=True)
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    splits_d = [(np.where(s_d != pid)[0], np.where(s_d == pid)[0]) for pid in patients]
    Xd57 = extract_linear_presignal_features(W_d, 64.0, -20.0, half_w_ms=320.0, k_pool=8, quality_mode="Q4_cons", keep_frac=0.5)
    Xd61 = np.hstack([Xd57, extract_4_symmetry_features(W_d, 64.0, -20.0, 320.0, 8)])
    res_d = {}
    for name, Xmat in [("Base_57d", Xd57), ("Plus_4Sym_61d", Xd61)]:
        aucs, eers, s95s = [], [], []
        for tr, te in splits_d:
            rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=42, n_jobs=8).fit(Xmat[tr], y_d[tr])
            pr = smooth_session_scores(rf.predict_proba(Xmat[te])[:, 1], sess_d[te], win=3)
            m = bin_metrics(y_d[te], pr)
            aucs.append(m["auc"]); eers.append(m["eer"]); s95s.append(m["spec95"])
        r = {"dims": int(Xmat.shape[1]), "auc": float(np.mean(aucs)), "eer": float(np.mean(eers)), "spec95": float(np.mean(s95s))}
        res_d[name] = r
        print(f"  {name:<16} ({r['dims']:3d}d) | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = res_d

    # 3. GAIT: WISDM-19 Watch (20 Hz), HAR70+ (50 Hz), HARTH (50 Hz)
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Watch, HAR70+, HARTH — Q4_cons 50%, RF-300) ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    W_70, a_70, s_70 = load_har70_gait()
    W_ht, a_ht, s_ht = load_harth_gait()

    gait_sets = [
        ("wisdm19_watch", Ww[aw == 1], aw[aw == 1], sw[aw == 1], 20.0, -6.0, 450.0, 12),
        ("har70_older",   W_70,        a_70,        s_70,        50.0, -15.0, 350.0, 8),
        ("harth_free",    W_ht,        a_ht,        s_ht,        50.0, -15.0, 350.0, 8),
    ]
    res_g = {}
    for gname, W_s, a_s, s_s, fs_g, beta_g, hw_g, kp_g in gait_sets:
        folds = make_contiguous_block_folds(s_s, a_s, n_folds=5, purge_gap=0)
        classes = np.unique(s_s)
        c_map = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([c_map[c] for c in s_s], dtype=int)
        n_cls = len(classes)
        emask = np.zeros(len(y_idx), dtype=bool)
        for _, te in folds:
            emask[te] = True

        X57 = extract_linear_presignal_features(W_s, fs_g, beta_g, half_w_ms=hw_g, k_pool=kp_g, quality_mode="Q4_cons", keep_frac=0.5)
        X61 = np.hstack([X57, extract_4_symmetry_features(W_s, fs_g, beta_g, hw_g, kp_g)])

        res_g[gname] = {}
        for mname, Xmat in [("Base_57d", X57), ("Plus_4Sym_61d", X61)]:
            prob = np.zeros((len(y_idx), n_cls))
            for tr, te in folds:
                rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=8).fit(Xmat[tr], y_idx[tr])
                prob[te] = rf.predict_proba(Xmat[te])
            r = evaluate_multiclass(y_idx[emask], np.argmax(prob[emask], axis=1), y_proba=prob[emask], classes=np.arange(n_cls))
            r["dims"] = int(Xmat.shape[1])
            res_g[gname][mname] = r
            print(f"  {gname:<14} {mname:<14} ({r['dims']:3d}d) | Acc={r['accuracy_str']}% | MicEER={r['eer']:4.2f}% | MacEER={r['eer_macro']:4.2f}% | AUC={r['auc']:.2f}%", flush=True)
    results["gait"] = res_g

    out_json = os.path.join(RESULTS_DIR, "00_symmetry_4feat_ablation_all3.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Symmetry ablation in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
