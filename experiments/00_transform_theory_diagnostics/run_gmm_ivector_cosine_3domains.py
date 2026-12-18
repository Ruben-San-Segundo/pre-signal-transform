"""
UBM-GMM + i-vector + Cosine Distance Scoring on Pre-Signal Micro-Windows
Across All 3 Domains:
  1. Speech Deepfake (FoR-norm official, 16 kHz, 4000 train -> 1000 val / 2000 test)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold contiguous CV)

Canonical Speech-Technology i-vector pipeline adapted to Pre-Signal micro-windows (zero leakage):
  1. Global Pre-Signal Operator P = T_{gamma,alpha,beta}(x) -> dense micro-window descriptors (14-dim).
  2. Diagonal-covariance UBM-GMM (C in {64, 128} Gaussians) fit STRICTLY on train micro-windows.
  3. Baum-Welch 0th-order (N_c) and centered, sigma-normalized 1st-order (F_c) sufficient statistics
     -> MAP/Fisher Supervector s(u) in R^{C * D}.
  4. Total Variability projection (PCA/SVD on train supervectors -> i-vector w(u) in R^{d_iv})
     + Length Normalization (Garcia-Romero & Espy-Wilson).
  5. Cosine Distance Classification:
       - Raw Cosine Scoring:           cos(w_norm, m_k)
       - WCCN/LDA + Cosine Scoring:    whiten within-class covariance -> Length-Norm -> cos(w', m'_k)
  6. Compares directly against MFCC + Delta + Delta-Delta, PreSignal_orig, and 50/50 Fusions.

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
from sklearn.decomposition import TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))

from presignal import evaluate_multiclass, wald_ci_95
from run_ablation_vs_raw import bin_metrics, load_fornorm_subset
from run_bomw_clustering_3domains import extract_dense_microwindows
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_presignal_vs_mfcc import extract_mfcc_delta_inertial, extract_mfcc_delta_speech
from run_transform_diagnostics import fit_eps_abs
from run_wide_parameter_sweeps import extract_clean_features

RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _softmax(Z: np.ndarray, temp: float = 0.12) -> np.ndarray:
    Zs = Z / temp
    Zs = Zs - np.max(Zs, axis=1, keepdims=True)
    e = np.exp(Zs)
    return e / (np.sum(e, axis=1, keepdims=True) + 1e-12)


def fit_ubm_gmm_supervectors(
    desc_tr: np.ndarray,
    desc_eval_list: list[np.ndarray],
    n_components: int,
    sensor_groups: list[list[int]],
    relevance: float = 4.0,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Fit diagonal UBM-GMM strictly on train per sensor_group and extract
    0th-order (sqrt(N_c/T)) + 1st-order centered MAP-normalized supervectors.
    """
    D = desc_tr.shape[3]
    sv_tr_parts = []
    sv_ev_parts = [[] for _ in desc_eval_list]

    for gi, chs in enumerate(sensor_groups):
        X_pool = desc_tr[:, chs, :, :].reshape(-1, D).astype(np.float64)
        mu_f = np.mean(X_pool, axis=0, keepdims=True)
        sd_f = np.std(X_pool, axis=0, keepdims=True) + 1e-6

        if len(X_pool) > 45000:
            rng = np.random.default_rng(seed + gi * 37 + n_components)
            idx = rng.choice(len(X_pool), size=45000, replace=False)
            X_fit = (X_pool[idx] - mu_f) / sd_f
        else:
            X_fit = (X_pool - mu_f) / sd_f

        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type="diag",
            reg_covar=1e-3,
            max_iter=60,
            n_init=1,
            init_params="k-means++",
            random_state=seed + gi * 37 + n_components,
        )
        gmm.fit(X_fit)
        means = gmm.means_                          # (C, D)
        inv_std = 1.0 / np.sqrt(gmm.covariances_ + 1e-6)  # (C, D)

        def _extract_sv(desc_arr: np.ndarray) -> np.ndarray:
            M_cur = desc_arr.shape[0]
            P_per_sig = len(chs) * desc_arr.shape[2]
            # Output: [0th-order occupancy (C), 1st-order centered stats (C * D)]
            sv = np.zeros((M_cur, n_components * (D + 1)), dtype=np.float32)
            chunk = 128
            for s0 in range(0, M_cur, chunk):
                s1 = min(M_cur, s0 + chunk)
                B = s1 - s0
                pts = desc_arr[s0:s1, chs, :, :].reshape(B * P_per_sig, D).astype(np.float64)
                pts_n = (pts - mu_f) / sd_f
                post = gmm.predict_proba(pts_n).reshape(B, P_per_sig, n_components)  # (B, P, C)
                pts_3 = pts_n.reshape(B, P_per_sig, D)

                # 0th-order: N_c (B, C)
                N_c = np.sum(post, axis=1)  # (B, C)
                # 1st-order raw sum: sum_t gamma_c(t) * o_t -> (B, C, D) via einsum
                S_c = np.einsum("bpc,bpd->bcd", post, pts_3)
                # Centered & MAP-damped & sigma-normalized
                F_c = (S_c - N_c[:, :, None] * means[None, :, :]) * inv_std[None, :, :]
                F_c = F_c / np.sqrt(N_c[:, :, None] + relevance)
                occ = np.sqrt(np.maximum(0.0, N_c / float(P_per_sig)))
                sv[s0:s1] = np.hstack([occ, F_c.reshape(B, -1)]).astype(np.float32)
            return sv

        sv_tr_parts.append(_extract_sv(desc_tr))
        for ei, d_ev in enumerate(desc_eval_list):
            sv_ev_parts[ei].append(_extract_sv(d_ev))

    return np.hstack(sv_tr_parts), [np.hstack(p) for p in sv_ev_parts]


def fit_ivector_cosine_binary(
    sv_tr: np.ndarray,
    y_tr: np.ndarray,
    sv_eval_list: list[np.ndarray],
    iv_dim: int = 100,
    seed: int = 42,
) -> dict[str, list[np.ndarray]]:
    """
    Extract Length-Normalized i-vectors (Total Variability SVD on train supervectors) and score via:
      1. Raw Cosine Distance to class prototypes: cos(w, m_1) - cos(w, m_0)
      2. WCCN-Whitened Cosine Scoring:            whiten within-class cov -> L2-norm -> cos(w', m'_1) - cos(w', m'_0)
    Returns calibrated probability-like scores in [0, 1] for fusion compatibility.
    """
    mu_sv = np.mean(sv_tr, axis=0, keepdims=True)
    sv_tr_c = sv_tr - mu_sv
    dim = min(iv_dim, sv_tr_c.shape[0] - 2, sv_tr_c.shape[1] - 1)
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    iv_tr = svd.fit_transform(sv_tr_c)
    iv_evs = [svd.transform(sv - mu_sv) for sv in sv_eval_list]

    # Length normalization (mean-center + L2-norm)
    iv_mu = np.mean(iv_tr, axis=0, keepdims=True)
    w_tr = _l2_normalize(iv_tr - iv_mu)
    w_evs = [_l2_normalize(iv - iv_mu) for iv in iv_evs]

    # 1. Raw Cosine Scoring
    m0 = _l2_normalize(np.mean(w_tr[y_tr == 0], axis=0, keepdims=True))[0]
    m1 = _l2_normalize(np.mean(w_tr[y_tr == 1], axis=0, keepdims=True))[0]
    raw_tr = w_tr @ (m1 - m0)
    s_raw_scale = float(np.std(raw_tr)) + 1e-6
    s_raw_mid = 0.5 * (float(np.mean(raw_tr[y_tr == 0])) + float(np.mean(raw_tr[y_tr == 1])))
    out_raw = [_sigmoid((w @ (m1 - m0) - s_raw_mid) / s_raw_scale) for w in w_evs]

    # 2. WCCN + Length-Norm + Cosine Scoring (regularized within-class covariance whitening)
    W_cov = np.zeros((dim, dim), dtype=np.float64)
    for c in (0, 1):
        wc = w_tr[y_tr == c]
        mc = np.mean(wc, axis=0, keepdims=True)
        diff = wc - mc
        W_cov += (diff.T @ diff) / max(1, len(wc))
    W_cov = 0.5 * W_cov + 0.15 * np.eye(dim)  # Ledoit-style shrinkage for OOD stability
    eigvals, eigvecs = np.linalg.eigh(W_cov)
    B_wccn = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-4))) @ eigvecs.T

    ww_tr = _l2_normalize(w_tr @ B_wccn)
    ww_evs = [_l2_normalize(w @ B_wccn) for w in w_evs]
    mw0 = _l2_normalize(np.mean(ww_tr[y_tr == 0], axis=0, keepdims=True))[0]
    mw1 = _l2_normalize(np.mean(ww_tr[y_tr == 1], axis=0, keepdims=True))[0]
    wccn_tr = ww_tr @ (mw1 - mw0)
    s_w_scale = float(np.std(wccn_tr)) + 1e-6
    s_w_mid = 0.5 * (float(np.mean(wccn_tr[y_tr == 0])) + float(np.mean(wccn_tr[y_tr == 1])))
    out_wccn = [_sigmoid((w @ (mw1 - mw0) - s_w_mid) / s_w_scale) for w in ww_evs]

    return {"Cosine_Raw": out_raw, "Cosine_WCCN": out_wccn}


def fit_ivector_cosine_multiclass(
    sv_tr: np.ndarray,
    y_tr: np.ndarray,
    sv_te: np.ndarray,
    n_cls: int,
    iv_dim: int = 120,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """
    Multiclass i-vector + Cosine Scoring (textbook Speaker/Gait Verification back-end):
      1. Raw Cosine to class prototypes
      2. LDA + Length-Norm + Cosine to class prototypes
    """
    mu_sv = np.mean(sv_tr, axis=0, keepdims=True)
    sv_tr_c = sv_tr - mu_sv
    dim = min(iv_dim, sv_tr_c.shape[0] - 2, sv_tr_c.shape[1] - 1)
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    iv_tr = svd.fit_transform(sv_tr_c)
    iv_te = svd.transform(sv_te - mu_sv)

    iv_mu = np.mean(iv_tr, axis=0, keepdims=True)
    w_tr = _l2_normalize(iv_tr - iv_mu)
    w_te = _l2_normalize(iv_te - iv_mu)

    # 1. Raw Cosine
    protos = np.zeros((n_cls, dim), dtype=np.float64)
    for c in range(n_cls):
        protos[c] = np.mean(w_tr[y_tr == c], axis=0)
    protos = _l2_normalize(protos)
    raw_scores = w_te @ protos.T  # (N_te, n_cls)
    out_raw = _softmax(raw_scores, temp=0.10)

    # 2. Regularized LDA + Length-Norm + Cosine
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
    z_tr = _l2_normalize(lda.fit_transform(w_tr, y_tr))
    z_te = _l2_normalize(lda.transform(w_te))
    p_lda = np.zeros((n_cls, z_tr.shape[1]), dtype=np.float64)
    for c in range(n_cls):
        p_lda[c] = np.mean(z_tr[y_tr == c], axis=0)
    p_lda = _l2_normalize(p_lda)
    lda_scores = z_te @ p_lda.T
    out_lda = _softmax(lda_scores, temp=0.12)

    return {"Cosine_Raw": out_raw, "Cosine_LDA": out_lda}


def main():
    t0 = time.perf_counter()
    results = {}
    C_LIST = [64, 128]

    # =========================================================================
    # 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, 4000 train -> 1000 val / 2000 test)
    # =========================================================================
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, 4000 train -> 2000 test) ===", flush=True)
    ts = time.perf_counter()
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 1000)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5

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
        res_s[name] = {"val": mv, "test": mt}
        print(f"  {name:<26} | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%", flush=True)

    best_iv_s, best_iv_s_val = None, 999.0
    for C in C_LIST:
        sv_tr, [sv_va, sv_te] = fit_ubm_gmm_supervectors(d_tr, [d_va, d_te], C, sensor_groups=[[0]])
        out = fit_ivector_cosine_binary(sv_tr, y_tr, [sv_va, sv_te], iv_dim=100)
        for mode, (pv, pt) in out.items():
            tag = f"GMM{C}_iVec_{mode}"
            probs_s[tag] = (pv, pt)
            mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
            mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
            res_s[tag] = {"sv_dims": int(sv_tr.shape[1]), "val": mv, "test": mt}
            print(f"  {tag:<26} | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%", flush=True)
            if mv["eer"] < best_iv_s_val:
                best_iv_s_val = mv["eer"]
                best_iv_s = tag

    for fname, a, b in [
        (f"Fusion {best_iv_s}+Orig", best_iv_s, "PreSignal_orig"),
        (f"Fusion {best_iv_s}+MFCC", best_iv_s, "MFCC_d_dd"),
        ("Fusion Orig+MFCC",         "PreSignal_orig", "MFCC_d_dd"),
        ("Fusion All3",              best_iv_s, "ALL3"),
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
    daph_groups = [[0, 1, 2, 9], [3, 4, 5, 10], [6, 7, 8, 11]]

    keys_d = ["MFCC_d_dd", "PreSignal_orig"]
    for C in C_LIST:
        keys_d += [f"GMM{C}_iVec_Cosine_Raw", f"GMM{C}_iVec_Cosine_WCCN"]
    keys_d += ["Fusion iVec128+Orig", "Fusion iVec128+MFCC", "Fusion Orig+MFCC", "Fusion All3"]
    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in keys_d}

    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        eps_d = fit_eps_abs(W_d[tr])
        d_tr_d = extract_dense_microwindows(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, k_dense=32, n_dct=12)
        d_te_d = extract_dense_microwindows(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, k_dense=32, n_dct=12)
        Xp_tr = extract_clean_features(W_d[tr], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)
        Xp_te = extract_clean_features(W_d[te], 64.0, 0.50, 0.35, 6.0, eps_d, 320.0, 4)

        p_fold = {}
        for k, Xtr, Xte in [("MFCC_d_dd", Xm_d[tr], Xm_d[te]), ("PreSignal_orig", Xp_tr, Xp_te)]:
            rf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(Xtr, y_d[tr])
            p_fold[k] = smooth_session_scores(rf.predict_proba(Xte)[:, 1], sess_d[te], win=3)

        for C in C_LIST:
            sv_tr, [sv_te] = fit_ubm_gmm_supervectors(d_tr_d, [d_te_d], C, sensor_groups=daph_groups)
            out = fit_ivector_cosine_binary(sv_tr, y_d[tr], [sv_te], iv_dim=100)
            for mode, [pt] in out.items():
                p_fold[f"GMM{C}_iVec_{mode}"] = smooth_session_scores(pt, sess_d[te], win=3)

        p_fold["Fusion iVec128+Orig"] = 0.5 * p_fold["GMM128_iVec_Cosine_WCCN"] + 0.5 * p_fold["PreSignal_orig"]
        p_fold["Fusion iVec128+MFCC"] = 0.5 * p_fold["GMM128_iVec_Cosine_WCCN"] + 0.5 * p_fold["MFCC_d_dd"]
        p_fold["Fusion Orig+MFCC"] = 0.5 * p_fold["PreSignal_orig"] + 0.5 * p_fold["MFCC_d_dd"]
        p_fold["Fusion All3"] = (p_fold["GMM128_iVec_Cosine_WCCN"] + p_fold["PreSignal_orig"] + p_fold["MFCC_d_dd"]) / 3.0

        for k, pr in p_fold.items():
            m = bin_metrics(y_d[te], pr)
            for mk in m:
                d_m[k][mk].append(m[mk])

    res_d = {}
    for k in keys_d:
        r = {mk: float(np.mean(d_m[k][mk])) for mk in ["auc", "eer", "spec95"]}
        res_d[k] = r
        print(f"  {k:<26} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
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
    wisdm_groups = [[0, 1, 2], [3]]
    keys_w = ["MFCC_d_dd", "PreSignal_orig"]
    for C in C_LIST:
        keys_w += [f"GMM{C}_iVec_Cosine_Raw", f"GMM{C}_iVec_Cosine_LDA"]
    keys_w += ["Fusion iVec128+Orig", "Fusion iVec128+MFCC", "Fusion Orig+MFCC", "Fusion All3"]
    probs_w = {k: np.zeros((len(y_idx), n_cls)) for k in keys_w}
    emask = np.zeros(len(y_idx), dtype=bool)

    for tr, te in folds:
        emask[te] = True
        eps_w = fit_eps_abs(Ww[tr])
        d_tr_w = extract_dense_microwindows(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, k_dense=32, n_dct=12)
        d_te_w = extract_dense_microwindows(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, k_dense=32, n_dct=12)
        Xp_tr = extract_clean_features(Ww[tr], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)
        Xp_te = extract_clean_features(Ww[te], 20.0, -0.50, 0.35, -6.0, eps_w, 450.0, 6)

        for k, Xtr, Xte in [("MFCC_d_dd", Xm_w[tr], Xm_w[te]), ("PreSignal_orig", Xp_tr, Xp_te)]:
            rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(Xtr, y_idx[tr])
            probs_w[k][te] = rf.predict_proba(Xte)

        for C in C_LIST:
            sv_tr, [sv_te] = fit_ubm_gmm_supervectors(d_tr_w, [d_te_w], C, sensor_groups=wisdm_groups)
            out = fit_ivector_cosine_multiclass(sv_tr, y_idx[tr], sv_te, n_cls=n_cls, iv_dim=120)
            for mode, pr in out.items():
                probs_w[f"GMM{C}_iVec_{mode}"][te] = pr

        probs_w["Fusion iVec128+Orig"][te] = 0.5 * probs_w["GMM128_iVec_Cosine_LDA"][te] + 0.5 * probs_w["PreSignal_orig"][te]
        probs_w["Fusion iVec128+MFCC"][te] = 0.5 * probs_w["GMM128_iVec_Cosine_LDA"][te] + 0.5 * probs_w["MFCC_d_dd"][te]
        probs_w["Fusion Orig+MFCC"][te] = 0.5 * probs_w["PreSignal_orig"][te] + 0.5 * probs_w["MFCC_d_dd"][te]
        probs_w["Fusion All3"][te] = (probs_w["GMM128_iVec_Cosine_LDA"][te] + probs_w["PreSignal_orig"][te] + probs_w["MFCC_d_dd"][te]) / 3.0

    res_w = {}
    y_ev = y_idx[emask]
    for k in keys_w:
        mat = probs_w[k][emask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        res_w[k] = r
        print(f"  {k:<26} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w
    print(f"  [WISDM done in {time.perf_counter() - tw:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "00_gmm_ivector_cosine_3domains.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] UBM-GMM i-vector + Cosine results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
