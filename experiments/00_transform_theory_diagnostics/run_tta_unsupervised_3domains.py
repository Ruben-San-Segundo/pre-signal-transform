"""
Unsupervised Test-Time Adaptation (TTA) of the Global Pre-Signal Parameters (gamma, alpha, beta)
Within Bounded Trust Regions (+-10% and +-20%) Across All 3 Domains:
  1. Speech Deepfake (FoR-norm official, 16 kHz, 4000 train -> 2000 unlabeled test)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients -> entire unlabeled test fold)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold CV -> entire unlabeled test fold)

Strict Zero-Leakage Protocol:
  - Classifier (Random Forest) is trained ONCE on train using anchor parameters theta_tr = (g, a, b).
  - At test time, theta_te is adapted ONLY over the ENTIRE unlabeled test set (no test labels,
    no test subject IDs!) within a bounded 3x3x3 grid of +-10% or +-20% around theta_tr.
  - Compares 3 purely unsupervised adaptation criteria:
      1. C1_Kurtosis:   Maximize mean kurtosis of P_{theta}(X_test)
      2. C2_Coherence:  Maximize mean inter-pulse cosine coherence rho_coh of P_{theta}(X_test)
      3. C3_DistAlign:  Minimize unlabeled W2 moment discrepancy between F_test(theta) and F_train(theta_tr)
  - Also logs the selected theta_te and an explicit [Diagnostic Oracle] inside +-20% to measure
    theoretical headroom within the trust region.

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

from presignal import evaluate_multiclass, wald_ci_95
from run_ablation_vs_raw import bin_metrics, load_fornorm_subset
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_transform_diagnostics import augment_3d, fit_eps_abs
from run_wide_parameter_sweeps import extract_clean_features
from run_wide_range_discovery import apply_wide_presignal_batch

RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def compute_unsupervised_scores(
    W_raw: np.ndarray,
    fs: float,
    theta: tuple[float, float, float],
    eps_abs: np.ndarray,
    half_w_ms: float,
    k_peaks: int,
    mu_tr: np.ndarray,
    sd_tr: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """
    For candidate theta = (gamma, alpha, beta) on the ENTIRE unlabeled test set W_raw:
      Returns:
        F_te:      extracted clean features (M, D)
        j_kurt:    mean kurtosis of P_theta(W_raw) (maximize)
        j_coh:     mean inter-pulse cosine coherence rho_coh (maximize)
        j_w2_neg:  negative W2 moment discrepancy to train marginal distribution (maximize)
    """
    g, a, b = theta
    F_te = extract_clean_features(W_raw, fs, g, a, b, eps_abs, half_w_ms, k_peaks)

    # C3: Unlabeled 1D Gaussian Wasserstein-2 moment discrepancy vs train
    mu_te = np.mean(F_te, axis=0)
    sd_te = np.std(F_te, axis=0)
    w2 = float(np.mean(((mu_te - mu_tr) / sd_tr) ** 2 + ((sd_te - sd_tr) / sd_tr) ** 2))
    j_w2_neg = -w2

    # C1 & C2 directly on P_theta(W_raw)
    W = augment_3d(W_raw) if W_raw.shape[2] >= 3 else W_raw
    M, N, C = W.shape
    P = apply_wide_presignal_batch(W, fs, g, a, b, eps_abs)
    P0 = P - np.mean(P, axis=1, keepdims=True)
    var = np.mean(P0 ** 2, axis=1) + 1e-10
    j_kurt = float(np.mean(np.log1p(np.maximum(0.0, np.mean(P0 ** 4, axis=1) / (var ** 2)))))

    # Inter-pulse cosine coherence rho_coh = ||mean(sn_norm)||_2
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
    sn_w = snippets * np.hanning(L_win)[None, None, None, :]
    sn_norm = sn_w / (np.linalg.norm(sn_w, axis=3, keepdims=True) + 1e-8)
    mean_snip = np.mean(sn_norm, axis=2)
    j_coh = float(np.mean(np.linalg.norm(mean_snip, axis=2)))

    return F_te, j_kurt, j_coh, j_w2_neg


def build_trust_grid(anchor: tuple[float, float, float], delta: float) -> list[tuple[float, float, float]]:
    """3x3x3 grid in [p*(1-delta), p, p*(1+delta)] around anchor (g, a, b)."""
    g0, a0, b0 = anchor
    gs = [g0 * (1.0 - delta), g0, g0 * (1.0 + delta)]
    as_ = [a0 * (1.0 - delta), a0, a0 * (1.0 + delta)]
    bs = [b0 * (1.0 - delta), b0, b0 * (1.0 + delta)]
    return [(float(g), float(a), float(b)) for g in gs for a in as_ for b in bs]


def main():
    t0 = time.perf_counter()
    results = {}

    # =========================================================================
    # 1. SPEECH DEEPFAKE (FoR-norm, 4000 train -> 2000 unlabeled test)
    # =========================================================================
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, Full-Test Unsupervised TTA) ===", flush=True)
    ts = time.perf_counter()
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_te, y_te = load_fornorm_subset("testing", 1000)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5
    anchor_s = (-0.50, 0.75, 6.0)

    X_tr = extract_clean_features(W_tr, 16000.0, *anchor_s, eps_s, 2.5, 12)
    mu_tr, sd_tr = np.mean(X_tr, axis=0), np.std(X_tr, axis=0) + 1e-6
    rf_s = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6).fit(X_tr, y_tr)

    res_s = {}
    X_te_0 = extract_clean_features(W_te, 16000.0, *anchor_s, eps_s, 2.5, 12)
    m0 = bin_metrics(y_te, rf_s.predict_proba(X_te_0)[:, 1])
    m0["eer_ci95"] = wald_ci_95(m0["eer"], len(y_te))
    res_s["Fixed_Anchor"] = {"theta": anchor_s, "test": m0}
    print(f"  {'Fixed_Anchor':<24} theta={anchor_s} | Test EER={m0['eer']:5.2f} ± {m0['eer_ci95']:.2f}% | AUC={m0['auc']:.2f}% | Spec@95={m0['spec95']:.1f}%", flush=True)

    for delta in (0.10, 0.20):
        grid = build_trust_grid(anchor_s, delta)
        best = {c: (-1e18, None, None) for c in ("C1_Kurtosis", "C2_Coherence", "C3_DistAlign")}
        oracle = (999.0, None, None)
        for th in grid:
            F_te, jk, jc, jw = compute_unsupervised_scores(W_te, 16000.0, th, eps_s, 2.5, 12, mu_tr, sd_tr)
            pr = rf_s.predict_proba(F_te)[:, 1]
            mt = bin_metrics(y_te, pr)
            mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
            for cname, sc in [("C1_Kurtosis", jk), ("C2_Coherence", jc), ("C3_DistAlign", jw)]:
                if sc > best[cname][0]:
                    best[cname] = (sc, th, mt)
            if mt["eer"] < oracle[0]:
                oracle = (mt["eer"], th, mt)
        pct = int(delta * 100)
        for cname in ("C1_Kurtosis", "C2_Coherence", "C3_DistAlign"):
            _, th, mt = best[cname]
            tag = f"TTA_{pct}%_{cname}"
            res_s[tag] = {"theta": [round(v, 3) for v in th], "test": mt}
            print(f"  {tag:<24} theta={tuple(round(v,2) for v in th)} | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:.1f}%", flush=True)
        _, th_o, mt_o = oracle
        res_s[f"Oracle_{pct}%_diag"] = {"theta": [round(v, 3) for v in th_o], "test": mt_o}
        print(f"  {'[Oracle_'+str(pct)+'%_diag]':<24} theta={tuple(round(v,2) for v in th_o)} | Test EER={mt_o['eer']:5.2f} ± {mt_o['eer_ci95']:.2f}% | AUC={mt_o['auc']:.2f}% | Spec@95={mt_o['spec95']:.1f}%", flush=True)
    results["speech_fornorm"] = res_s
    print(f"  [Speech done in {time.perf_counter() - ts:.1f}s]", flush=True)

    # =========================================================================
    # 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS -> unlabeled test fold)
    # =========================================================================
    print("\n=== 2. PARKINSON DAPHNET FoG (64 Hz, Full-Test-Fold Unsupervised TTA) ===", flush=True)
    td = time.perf_counter()
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    anchor_d = (0.50, 0.35, 6.0)

    tags_d = ["Fixed_Anchor"]
    for pct in (10, 20):
        tags_d += [f"TTA_{pct}%_C1_Kurtosis", f"TTA_{pct}%_C2_Coherence", f"TTA_{pct}%_C3_DistAlign", f"Oracle_{pct}%_diag"]
    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in tags_d}

    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        eps_d = fit_eps_abs(W_d[tr])
        X_tr = extract_clean_features(W_d[tr], 64.0, *anchor_d, eps_d, 320.0, 4)
        mu_tr, sd_tr = np.mean(X_tr, axis=0), np.std(X_tr, axis=0) + 1e-6
        rf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6).fit(X_tr, y_d[tr])

        X_te_0 = extract_clean_features(W_d[te], 64.0, *anchor_d, eps_d, 320.0, 4)
        p0 = smooth_session_scores(rf.predict_proba(X_te_0)[:, 1], sess_d[te], win=3)
        m0 = bin_metrics(y_d[te], p0)
        for mk in m0:
            d_m["Fixed_Anchor"][mk].append(m0[mk])

        for delta in (0.10, 0.20):
            pct = int(delta * 100)
            grid = build_trust_grid(anchor_d, delta)
            best = {c: (-1e18, None) for c in ("C1_Kurtosis", "C2_Coherence", "C3_DistAlign")}
            oracle = (999.0, None)
            for th in grid:
                F_te, jk, jc, jw = compute_unsupervised_scores(W_d[te], 64.0, th, eps_d, 320.0, 4, mu_tr, sd_tr)
                pr = smooth_session_scores(rf.predict_proba(F_te)[:, 1], sess_d[te], win=3)
                mt = bin_metrics(y_d[te], pr)
                for cname, sc in [("C1_Kurtosis", jk), ("C2_Coherence", jc), ("C3_DistAlign", jw)]:
                    if sc > best[cname][0]:
                        best[cname] = (sc, mt)
                if mt["eer"] < oracle[0]:
                    oracle = (mt["eer"], mt)
            for cname in ("C1_Kurtosis", "C2_Coherence", "C3_DistAlign"):
                mt = best[cname][1]
                for mk in mt:
                    d_m[f"TTA_{pct}%_{cname}"][mk].append(mt[mk])
            for mk in oracle[1]:
                d_m[f"Oracle_{pct}%_diag"][mk].append(oracle[1][mk])

    res_d = {}
    for k in tags_d:
        r = {mk: float(np.mean(d_m[k][mk])) for mk in ["auc", "eer", "spec95"]}
        res_d[k] = r
        print(f"  {k:<24} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = res_d
    print(f"  [Daphnet done in {time.perf_counter() - td:.1f}s]", flush=True)

    # =========================================================================
    # 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 5-fold CV -> unlabeled test fold)
    # =========================================================================
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, Full-Test-Fold Unsupervised TTA) ===", flush=True)
    tw = time.perf_counter()
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)
    anchor_w = (-0.50, 0.35, -6.0)

    probs_w = {k: np.zeros((len(y_idx), n_cls)) for k in tags_d}
    emask = np.zeros(len(y_idx), dtype=bool)

    for tr, te in folds:
        emask[te] = True
        eps_w = fit_eps_abs(Ww[tr])
        X_tr = extract_clean_features(Ww[tr], 20.0, *anchor_w, eps_w, 450.0, 6)
        mu_tr, sd_tr = np.mean(X_tr, axis=0), np.std(X_tr, axis=0) + 1e-6
        rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6).fit(X_tr, y_idx[tr])

        X_te_0 = extract_clean_features(Ww[te], 20.0, *anchor_w, eps_w, 450.0, 6)
        probs_w["Fixed_Anchor"][te] = rf.predict_proba(X_te_0)

        for delta in (0.10, 0.20):
            pct = int(delta * 100)
            grid = build_trust_grid(anchor_w, delta)
            best = {c: (-1e18, None) for c in ("C1_Kurtosis", "C2_Coherence", "C3_DistAlign")}
            oracle = (-1.0, None)
            for th in grid:
                F_te, jk, jc, jw = compute_unsupervised_scores(Ww[te], 20.0, th, eps_w, 450.0, 6, mu_tr, sd_tr)
                pr = rf.predict_proba(F_te)
                acc = float(np.mean(np.argmax(pr, axis=1) == y_idx[te]))
                for cname, sc in [("C1_Kurtosis", jk), ("C2_Coherence", jc), ("C3_DistAlign", jw)]:
                    if sc > best[cname][0]:
                        best[cname] = (sc, pr)
                if acc > oracle[0]:
                    oracle = (acc, pr)
            for cname in ("C1_Kurtosis", "C2_Coherence", "C3_DistAlign"):
                probs_w[f"TTA_{pct}%_{cname}"][te] = best[cname][1]
            probs_w[f"Oracle_{pct}%_diag"][te] = oracle[1]

    res_w = {}
    y_ev = y_idx[emask]
    for k in tags_d:
        mat = probs_w[k][emask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        res_w[k] = r
        print(f"  {k:<24} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w
    print(f"  [WISDM done in {time.perf_counter() - tw:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "00_tta_unsupervised_3domains.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Unsupervised Full-Test TTA results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
