"""
Pure Bag-of-Pre-Signal-Micro-Windows (BoMW) Clustering Benchmark (K = 64, 128, 256)
Across All 3 Domains:
  1. Speech Deepfake (FoR-norm official, 16 kHz, 4000 train -> 1000 val / 2000 test)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold contiguous CV)

Evaluates Prof. San Segundo's pure clustering hypothesis:
  1. Apply the Global Pre-Signal Operator P = T_{gamma,alpha,beta}(x).
  2. Extract dense micro-windows (normalized shape DCT + log-energy + local crest).
  3. Cluster micro-windows STRICTLY on train via MiniBatchKMeans (K in {64, 128, 256}).
  4. Represent each signal SOLELY by its L1-normalized cluster usage histogram (Hard & Soft-top5).
  5. Classify histograms using:
       - Random Forest (exact apples-to-apples vs MFCC & PreSignal_orig)
       - Hellinger-Kernel SVM (sqrt(hist) + RBF/Linear SVM, standard for normalized histograms)
  6. Also test 50/50 fusion of Pure Clustering Histograms with MFCC and PreSignal_orig.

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
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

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


def extract_dense_microwindows(
    W_raw: np.ndarray,
    fs: float,
    gamma: float,
    alpha: float,
    beta: float,
    eps_abs: np.ndarray,
    half_w_ms: float,
    k_dense: int,
    n_dct: int = 12,
) -> np.ndarray:
    """
    Apply Global Pre-Signal Operator and extract k_dense local-peak micro-windows per channel.
    Returns compact descriptors of shape (M, C, k_dense, n_dct + 2):
      [unit-norm shape DCT (n_dct), log1p(rel_energy), clipped_local_crest / 5.0]
    """
    W = augment_3d(W_raw) if W_raw.shape[2] >= 3 else W_raw
    M, N, C = W.shape
    P = apply_wide_presignal_batch(W, fs, gamma, alpha, beta, eps_abs)
    P0 = P - np.mean(P, axis=1, keepdims=True)
    abs_P = np.abs(P0)

    seg_splits = np.array_split(np.arange(N), k_dense)
    peak_idx = np.stack([seg[0] + np.argmax(abs_P[:, seg, :], axis=1) for seg in seg_splits], axis=2)  # (M, C, K)

    half_w = max(2, min(N // 2 - 2, int(round(fs * half_w_ms / 1000.0))))
    L_win = 2 * half_w + 1
    P_pad = np.pad(P0, ((0, 0), (half_w, half_w), (0, 0)), mode="constant")

    m_grid = np.arange(M)[:, None, None, None]
    c_grid = np.arange(C)[None, :, None, None]
    offsets = np.arange(L_win)[None, None, None, :]
    snippets = P_pad[m_grid, peak_idx[:, :, :, None] + offsets, c_grid]  # (M, C, K, L_win)
    snippets = snippets * np.where(snippets[:, :, :, half_w : half_w + 1] >= 0, 1.0, -1.0)

    sn_rms = np.sqrt(np.mean(snippets ** 2, axis=3)) + 1e-9
    sn_pk = np.abs(snippets[:, :, :, half_w])
    local_crest = np.clip(sn_pk / sn_rms, 0.0, 10.0) / 5.0
    med_rms = np.median(sn_rms, axis=2, keepdims=True) + 1e-9
    log_rel_e = np.log1p(sn_rms / med_rms)

    win_tap = np.hanning(L_win)[None, None, None, :]
    sn_w = snippets * win_tap
    norms = np.linalg.norm(sn_w, axis=3, keepdims=True) + 1e-8
    sn_norm = sn_w / norms

    d_all = fft_dct(sn_norm, type=2, norm="ortho", axis=3)
    nd = min(n_dct, L_win)
    sn_dct = d_all[:, :, :, :nd]
    if nd < n_dct:
        sn_dct = np.pad(sn_dct, ((0, 0), (0, 0), (0, 0), (0, n_dct - nd)))

    desc = np.concatenate([sn_dct, log_rel_e[:, :, :, None], local_crest[:, :, :, None]], axis=3)
    return np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def fit_codebook_and_histograms(
    desc_tr: np.ndarray,
    desc_eval_list: list[np.ndarray],
    n_clusters: int,
    sensor_groups: list[list[int]],
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """
    Zero-leakage Bag-of-Micro-Windows:
      - Fit ONE MiniBatchKMeans codebook of size n_clusters per sensor_group STRICTLY on train.
      - Standardize descriptors using train mean/std before clustering.
      - Encode each signal as L1-normalized HARD histogram and SOFT (top-5) histogram per sensor_group.
    Returns:
      ((H_hard_tr, H_soft_tr), [(H_hard_ev, H_soft_ev), ...])
    """
    D = desc_tr.shape[3]
    hard_tr_g, soft_tr_g = [], []
    hard_ev_g = [[] for _ in desc_eval_list]
    soft_ev_g = [[] for _ in desc_eval_list]

    for gi, chs in enumerate(sensor_groups):
        # Pool train micro-windows from channels in this sensor group: (M_tr, len(chs)*K, D)
        X_tr_pool = desc_tr[:, chs, :, :].reshape(-1, D)
        mu = np.mean(X_tr_pool, axis=0, keepdims=True)
        sd = np.std(X_tr_pool, axis=0, keepdims=True) + 1e-6

        # Subsample up to 60k points for fast, clean K-Means convergence
        if len(X_tr_pool) > 60000:
            rng = np.random.default_rng(seed + gi * 31 + n_clusters)
            idx = rng.choice(len(X_tr_pool), size=60000, replace=False)
            X_fit = (X_tr_pool[idx] - mu) / sd
        else:
            X_fit = (X_tr_pool - mu) / sd

        km = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=seed + gi * 31 + n_clusters,
            batch_size=2048,
            n_init=3,
            max_iter=100,
        )
        km.fit(X_fit)
        centers = km.cluster_centers_.astype(np.float32)  # (K_c, D)
        # Estimate typical squared distance scale from a subset
        sample_d = cdist(X_fit[: min(2000, len(X_fit))], centers, metric="sqeuclidean")
        sigma2 = float(np.median(np.min(sample_d, axis=1))) + 1e-6

        def _encode_group(desc_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            M_cur = desc_arr.shape[0]
            P_per_sig = len(chs) * desc_arr.shape[2]
            H_hard = np.zeros((M_cur, n_clusters), dtype=np.float32)
            H_soft = np.zeros((M_cur, n_clusters), dtype=np.float32)
            # Chunked distance computation for low RAM & fast BLAS
            chunk = 128
            for s0 in range(0, M_cur, chunk):
                s1 = min(M_cur, s0 + chunk)
                B = s1 - s0
                pts = desc_arr[s0:s1, chs, :, :].reshape(B * P_per_sig, D)
                pts_n = (pts - mu) / sd
                # Squared Euclidean: ||a||^2 + ||b||^2 - 2 a.b
                a2 = np.sum(pts_n * pts_n, axis=1, keepdims=True)
                b2 = np.sum(centers * centers, axis=1, keepdims=True).T
                d2 = np.maximum(0.0, a2 + b2 - 2.0 * (pts_n @ centers.T))  # (B*P, K_c)

                # Hard assignment
                nn = np.argmin(d2, axis=1).reshape(B, P_per_sig)
                # Soft top-5 assignment
                top5 = np.argpartition(d2, kth=min(5, n_clusters - 1), axis=1)[:, :5]
                row_idx = np.arange(B * P_per_sig)[:, None]
                d_top5 = d2[row_idx, top5]
                w_top5 = np.exp(-d_top5 / (2.0 * sigma2))
                w_top5 /= np.sum(w_top5, axis=1, keepdims=True) + 1e-12
                top5 = top5.reshape(B, P_per_sig, 5)
                w_top5 = w_top5.reshape(B, P_per_sig, 5)

                for bi in range(B):
                    h_c = np.bincount(nn[bi], minlength=n_clusters).astype(np.float32)
                    H_hard[s0 + bi] = h_c / float(P_per_sig)
                    np.add.at(H_soft[s0 + bi], top5[bi].ravel(), w_top5[bi].ravel())
                    H_soft[s0 + bi] /= float(P_per_sig)

            return H_hard, H_soft

        hh_tr, hs_tr = _encode_group(desc_tr)
        hard_tr_g.append(hh_tr); soft_tr_g.append(hs_tr)
        for ei, d_ev in enumerate(desc_eval_list):
            hh_e, hs_e = _encode_group(d_ev)
            hard_ev_g[ei].append(hh_e); soft_ev_g[ei].append(hs_e)

    return (
        (np.hstack(hard_tr_g), np.hstack(soft_tr_g)),
        [(np.hstack(hard_ev_g[ei]), np.hstack(soft_ev_g[ei])) for ei in range(len(desc_eval_list))],
    )


def main():
    t0 = time.perf_counter()
    results = {}
    K_LIST = [64, 128, 256]

    # =========================================================================
    # 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, 4000 train -> 1000 val / 2000 test)
    # =========================================================================
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, 4000 train -> 2000 test) ===", flush=True)
    ts = time.perf_counter()
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 1000)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5

    # Dense 120 micro-windows per 1.5s utterance (every 12.5 ms)
    d_tr = extract_dense_microwindows(W_tr, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, k_dense=120, n_dct=12)
    d_va = extract_dense_microwindows(W_va, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, k_dense=120, n_dct=12)
    d_te = extract_dense_microwindows(W_te, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, k_dense=120, n_dct=12)

    Xm_tr, Xm_va, Xm_te = extract_mfcc_delta_speech(W_tr, 16000.0), extract_mfcc_delta_speech(W_va, 16000.0), extract_mfcc_delta_speech(W_te, 16000.0)
    Xp_tr = extract_clean_features(W_tr, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_va = extract_clean_features(W_va, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)
    Xp_te = extract_clean_features(W_te, 16000.0, -0.50, 0.75, 6.0, eps_s, 2.5, 12)

    res_s, probs_s = {}, {}
    for name, Xtr, Xva, Xte in [("MFCC_d_dd", Xm_tr, Xm_va, Xm_te), ("PreSignal_orig", Xp_tr, Xp_va, Xp_te)]:
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(Xtr, y_tr)
        pv, pt = rf.predict_proba(Xva)[:, 1], rf.predict_proba(Xte)[:, 1]
        probs_s[name] = (pv, pt)
        mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[name] = {"dims": int(Xtr.shape[1]), "val": mv, "test": mt}
        print(f"  {name:<24} ({Xtr.shape[1]:3d}d) | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%", flush=True)

    best_bo_s = None
    best_bo_s_val = 999.0
    for K in K_LIST:
        (hh_tr, hs_tr), [(hh_va, hs_va), (hh_te, hs_te)] = fit_codebook_and_histograms(d_tr, [d_va, d_te], K, sensor_groups=[[0]])
        for tag, Htr, Hva, Hte in [
            (f"BoMW_K{K}_Hard_RF",   hh_tr, hh_va, hh_te),
            (f"BoMW_K{K}_Soft_RF",   hs_tr, hs_va, hs_te),
            (f"BoMW_K{K}_Soft_HSVM", np.sqrt(np.maximum(0, hs_tr)), np.sqrt(np.maximum(0, hs_va)), np.sqrt(np.maximum(0, hs_te))),
        ]:
            if tag.endswith("HSVM"):
                clf = SVC(C=3.0, kernel="rbf", probability=True, random_state=42).fit(Htr, y_tr)
            else:
                clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(Htr, y_tr)
            pv, pt = clf.predict_proba(Hva)[:, 1], clf.predict_proba(Hte)[:, 1]
            probs_s[tag] = (pv, pt)
            mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
            mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
            res_s[tag] = {"dims": int(Htr.shape[1]), "val": mv, "test": mt}
            print(f"  {tag:<24} ({Htr.shape[1]:3d}d) | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%", flush=True)
            if mv["eer"] < best_bo_s_val:
                best_bo_s_val = mv["eer"]
                best_bo_s = tag

    for fname, a, b in [
        (f"Fusion {best_bo_s}+Orig", best_bo_s, "PreSignal_orig"),
        (f"Fusion {best_bo_s}+MFCC", best_bo_s, "MFCC_d_dd"),
        ("Fusion Orig+MFCC",         "PreSignal_orig", "MFCC_d_dd"),
    ]:
        pv = 0.5 * probs_s[a][0] + 0.5 * probs_s[b][0]
        pt = 0.5 * probs_s[a][1] + 0.5 * probs_s[b][1]
        mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[fname] = {"val": mv, "test": mt}
        print(f"  {fname:<32} | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%", flush=True)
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

    # 3 sensor groups after augment_3d (9 raw + 3 mags = 12 ch): Ankle [0,1,2,9], Thigh [3,4,5,10], Trunk [6,7,8,11]
    daph_groups = [[0, 1, 2, 9], [3, 4, 5, 10], [6, 7, 8, 11]]
    keys_d = ["MFCC_d_dd", "PreSignal_orig"]
    for K in K_LIST:
        keys_d += [f"BoMW_K{K}_Hard_RF", f"BoMW_K{K}_Soft_RF", f"BoMW_K{K}_Soft_HSVM"]
    keys_d += ["Fusion BoMW256+Orig", "Fusion BoMW256+MFCC", "Fusion Orig+MFCC"]
    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in keys_d}
    dims_d = {}

    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        eps_d = fit_eps_abs(W_d[tr])
        # Dense 32 micro-windows/channel (128 micro-windows per sensor group per 4s window!)
        d_tr_d = extract_dense_microwindows(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, k_dense=32, n_dct=12)
        d_te_d = extract_dense_microwindows(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, k_dense=32, n_dct=12)

        Xp_tr = extract_clean_features(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        Xp_te = extract_clean_features(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)

        p_fold = {}
        for k, Xtr, Xte in [("MFCC_d_dd", Xm_d[tr], Xm_d[te]), ("PreSignal_orig", Xp_tr, Xp_te)]:
            dims_d[k] = int(Xtr.shape[1])
            rf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xtr, y_d[tr])
            p_fold[k] = smooth_session_scores(rf.predict_proba(Xte)[:, 1], sess_d[te], win=3)

        for K in K_LIST:
            (hh_tr, hs_tr), [(hh_te, hs_te)] = fit_codebook_and_histograms(d_tr_d, [d_te_d], K, sensor_groups=daph_groups)
            for tag, Htr, Hte in [
                (f"BoMW_K{K}_Hard_RF",   hh_tr, hh_te),
                (f"BoMW_K{K}_Soft_RF",   hs_tr, hs_te),
                (f"BoMW_K{K}_Soft_HSVM", np.sqrt(np.maximum(0, hs_tr)), np.sqrt(np.maximum(0, hs_te))),
            ]:
                dims_d[tag] = int(Htr.shape[1])
                if tag.endswith("HSVM"):
                    clf = SVC(C=2.0, kernel="rbf", class_weight="balanced", probability=True, random_state=42).fit(Htr, y_d[tr])
                else:
                    clf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Htr, y_d[tr])
                p_fold[tag] = smooth_session_scores(clf.predict_proba(Hte)[:, 1], sess_d[te], win=3)

        p_fold["Fusion BoMW256+Orig"] = 0.5 * p_fold["BoMW_K256_Soft_RF"] + 0.5 * p_fold["PreSignal_orig"]
        p_fold["Fusion BoMW256+MFCC"] = 0.5 * p_fold["BoMW_K256_Soft_RF"] + 0.5 * p_fold["MFCC_d_dd"]
        p_fold["Fusion Orig+MFCC"] = 0.5 * p_fold["PreSignal_orig"] + 0.5 * p_fold["MFCC_d_dd"]

        for k, pr in p_fold.items():
            m = bin_metrics(y_d[te], pr)
            for mk in m:
                d_m[k][mk].append(m[mk])

    res_d = {}
    for k in keys_d:
        r = {mk: float(np.mean(d_m[k][mk])) for mk in ["auc", "eer", "spec95"]}
        if k in dims_d:
            r["dims"] = dims_d[k]
        res_d[k] = r
        dstr = f"({r['dims']:4d}d)" if "dims" in r else "       "
        print(f"  {k:<24} {dstr} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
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
    # 2 groups: 3D axes [0,1,2] + magnitude [3]
    wisdm_groups = [[0, 1, 2], [3]]
    probs_w = {k: np.zeros((len(y_idx), n_cls)) for k in keys_d}
    emask = np.zeros(len(y_idx), dtype=bool)
    dims_w = {}

    for tr, te in folds:
        emask[te] = True
        eps_w = fit_eps_abs(Ww[tr])
        # Dense 32 micro-windows/channel (~96 for XYZ, 32 for Mag per 10s window)
        d_tr_w = extract_dense_microwindows(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, k_dense=32, n_dct=12)
        d_te_w = extract_dense_microwindows(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, k_dense=32, n_dct=12)

        Xp_tr = extract_clean_features(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        Xp_te = extract_clean_features(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)

        for k, Xtr, Xte in [("MFCC_d_dd", Xm_w[tr], Xm_w[te]), ("PreSignal_orig", Xp_tr, Xp_te)]:
            dims_w[k] = int(Xtr.shape[1])
            rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xtr, y_idx[tr])
            probs_w[k][te] = rf.predict_proba(Xte)

        for K in K_LIST:
            (hh_tr, hs_tr), [(hh_te, hs_te)] = fit_codebook_and_histograms(d_tr_w, [d_te_w], K, sensor_groups=wisdm_groups)
            for tag, Htr, Hte in [
                (f"BoMW_K{K}_Hard_RF",   hh_tr, hh_te),
                (f"BoMW_K{K}_Soft_RF",   hs_tr, hs_te),
                (f"BoMW_K{K}_Soft_HSVM", np.sqrt(np.maximum(0, hs_tr)), np.sqrt(np.maximum(0, hs_te))),
            ]:
                dims_w[tag] = int(Htr.shape[1])
                if tag.endswith("HSVM"):
                    clf = SVC(C=5.0, kernel="rbf", probability=True, random_state=42).fit(Htr, y_idx[tr])
                else:
                    clf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Htr, y_idx[tr])
                probs_w[tag][te] = clf.predict_proba(Hte)

        probs_w["Fusion BoMW256+Orig"][te] = 0.5 * probs_w["BoMW_K256_Soft_RF"][te] + 0.5 * probs_w["PreSignal_orig"][te]
        probs_w["Fusion BoMW256+MFCC"][te] = 0.5 * probs_w["BoMW_K256_Soft_RF"][te] + 0.5 * probs_w["MFCC_d_dd"][te]
        probs_w["Fusion Orig+MFCC"][te] = 0.5 * probs_w["PreSignal_orig"][te] + 0.5 * probs_w["MFCC_d_dd"][te]

    res_w = {}
    y_ev = y_idx[emask]
    for k in keys_d:
        mat = probs_w[k][emask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        if k in dims_w:
            r["dims"] = dims_w[k]
        res_w[k] = r
        dstr = f"({r['dims']:4d}d)" if "dims" in r else "       "
        print(f"  {k:<24} {dstr} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w
    print(f"  [WISDM done in {time.perf_counter() - tw:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "00_bomw_clustering_3domains.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Pure BoMW Clustering results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
