"""
Decisive Ablation: Pure Pre-Signal Configurations vs. Raw Signal (0, 0, 0)
Across All 3 Domains (Speech Deepfake, Parkinson FoG, Gait Biometrics).

Uses the EXACT same micro-window + Zero-Phase FFT + PLV + Autocorrelation extractor
and the EXACT same Random Forest classifier to isolate the true contribution of the
Pre-Signal Transform operator P_{gamma, alpha, beta}:
  1. RAW (0.00, 0.00, 0.00)            : Original signal, no transform (strictest control)
  2. PreSig-Mild (0.35, +0.35, 0.00)   : Mild whitening + fractional derivative
  3. PreSig-Strong (0.85, +0.40, 0.00) : Strong whitening (phase-focused singularities)
  4. PreSig-Disp (0.35, +0.35, beta*)  : Mild whitening + train-selected beta* != 0
  5. Hybrid-Loc (Peaks in PreSig -> Micro-window in RAW) : Separates localization from morphology
  6. RAW + PreSig-Strong               : Tests complementarity (amplitude + phase-focused)

License: Apache 2.0
"""

import glob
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
from scipy.io import wavfile
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))

from presignal import evaluate_multiclass
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_transform_diagnostics import (
    apply_global_presignal_batch,
    augment_3d,
    fit_eps_abs,
)

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FORNORM_DIR = r"c:\EXP\26_TRANF\data\for_norm_official\for-norm"


def extract_features_generic(
    W_raw: np.ndarray,
    fs: float,
    gamma: float,
    alpha: float,
    beta: float,
    eps_abs: np.ndarray,
    half_w_ms: float,
    k_peaks: int,
    hybrid_loc: bool = False,
) -> np.ndarray:
    """
    Unified micro-window feature extractor.
    If hybrid_loc=True: detects singularity peaks t_k on Strong Pre-Signal (0.85, 0.40, 0)
    but extracts the micro-windows on the raw signal W (separating localization from morphology).
    """
    W = augment_3d(W_raw) if W_raw.shape[2] >= 3 else W_raw
    M, N, C = W.shape

    if hybrid_loc:
        P_det = apply_global_presignal_batch(W, fs, 0.85, 0.40, 0.0, eps_abs)
        P_feat = W - np.mean(W, axis=1, keepdims=True)
    else:
        P_feat = apply_global_presignal_batch(W, fs, gamma, alpha, beta, eps_abs)
        P_det = P_feat

    mean_dc = np.mean(W, axis=1)
    P0 = P_feat - np.mean(P_feat, axis=1, keepdims=True)
    var = np.mean(P0 ** 2, axis=1) + 1e-10
    st = np.sqrt(var)
    energy_p = np.log1p(st)
    skew = np.mean(P0 ** 3, axis=1) / (var ** 1.5)
    kurt = np.log1p(np.maximum(0.0, np.mean(P0 ** 4, axis=1) / (var ** 2)))
    crest = np.max(np.abs(P0), axis=1) / st
    e_sorted = np.sort(P0 ** 2, axis=1)[:, ::-1, :]
    conc = np.sum(e_sorted[:, : max(1, N // 10), :], axis=1) / (np.sum(e_sorted, axis=1) + 1e-10)

    # Peak detection on P_det
    P_det0 = P_det - np.mean(P_det, axis=1, keepdims=True)
    abs_det = np.abs(P_det0)
    seg_splits = np.array_split(np.arange(N), k_peaks)
    peak_idx = np.stack([seg[0] + np.argmax(abs_det[:, seg, :], axis=1) for seg in seg_splits], axis=2)

    half_w = max(2, min(N // 2 - 2, int(round(fs * half_w_ms / 1000.0))))
    L_win = 2 * half_w + 1
    P_pad = np.pad(P0, ((0, 0), (half_w, half_w), (0, 0)), mode="constant")

    m_grid = np.arange(M)[:, None, None, None]
    c_grid = np.arange(C)[None, :, None, None]
    offsets = np.arange(L_win)[None, None, None, :]
    snippets = P_pad[m_grid, peak_idx[:, :, :, None] + offsets, c_grid]
    center_sign = np.where(snippets[:, :, :, half_w : half_w + 1] >= 0, 1.0, -1.0)
    snippets = snippets * center_sign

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


def select_best_beta_fisher(W_tr, y_tr, fs, eps_abs, gamma, alpha, half_w_ms, k_peaks):
    """Select beta* in {-2.0, -0.8, +0.8, +2.0} strictly on train via Fisher ratio."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(W_tr), size=min(400, len(W_tr)), replace=False)
    Ws, ys = W_tr[idx], y_tr[idx]
    classes = np.unique(ys)
    best_b, best_sc = 0.8, -1e18
    for b in [-2.0, -0.8, 0.8, 2.0]:
        X = extract_features_generic(Ws, fs, gamma, alpha, b, eps_abs, half_w_ms, k_peaks)
        mu = np.mean(X, axis=0)
        sb = np.zeros_like(mu)
        sw = np.zeros_like(mu)
        for c in classes:
            mc = ys == c
            if np.sum(mc) < 2:
                continue
            xc = X[mc]
            muc = np.mean(xc, axis=0)
            sb += np.sum(mc) * ((muc - mu) ** 2)
            sw += np.sum((xc - muc) ** 2, axis=0)
        sc = float(np.mean(sb / (sw + 1e-6)))
        if sc > best_sc:
            best_sc, best_b = sc, b
    return best_b


def load_fornorm_subset(split: str, n_per_class: int, seg_len: int = 24000):
    rng = np.random.default_rng(42)
    W_list, y_list = [], []
    for cls_name, lbl in [("real", 0), ("fake", 1)]:
        files = sorted(glob.glob(os.path.join(FORNORM_DIR, split, cls_name, "*.wav")))
        sel = rng.choice(len(files), size=min(n_per_class, len(files)), replace=False)
        for i in sel:
            try:
                sr, audio = wavfile.read(files[i])
                if audio.ndim > 1:
                    audio = audio[:, 0]
                x = audio.astype(np.float64)
                x = x / (np.max(np.abs(x)) + 1e-8)
                if len(x) >= seg_len:
                    st = (len(x) - seg_len) // 2
                    seg = x[st : st + seg_len]
                else:
                    seg = np.pad(x, (0, seg_len - len(x)))
                W_list.append(seg[:, None])
                y_list.append(lbl)
            except Exception:
                continue
    return np.array(W_list, dtype=np.float64), np.array(y_list, dtype=int)


def bin_metrics(y_true, scores):
    auc = float(roc_auc_score(y_true, scores) * 100.0)
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]) * 100.0)
    idx95 = np.where(tpr >= 0.95)[0]
    s95 = float((1.0 - fpr[idx95[0]]) * 100.0) if len(idx95) > 0 else 0.0
    return {"auc": auc, "eer": eer, "spec95": s95}


def main():
    t0 = time.perf_counter()
    results = {}

    # -------------------------------------------------------------------------
    # 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, 2000 train -> 1000 val / 1000 test)
    # -------------------------------------------------------------------------
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, half_w=2.5ms, k=12) ===", flush=True)
    W_tr, y_tr = load_fornorm_subset("training", 1000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 500)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5
    b_speech = select_best_beta_fisher(W_tr, y_tr, 16000.0, eps_s, 0.35, 0.35, 2.5, 12)

    speech_res = {}
    X_cache = {}
    configs = [
        ("1_RAW_0_0_0", (0.0, 0.0, 0.0), False),
        ("2_PreSig_Mild_0.35", (0.35, 0.35, 0.0), False),
        ("3_PreSig_Strong_0.85", (0.85, 0.40, 0.0), False),
        (f"4_PreSig_Disp_b={b_speech:+.1f}", (0.35, 0.35, b_speech), False),
        ("5_Hybrid_Loc_PreSig->RAW", (0.0, 0.0, 0.0), True),
    ]
    for name, (g, a, b), hyb in configs:
        Xtr = extract_features_generic(W_tr, 16000.0, g, a, b, eps_s, 2.5, 12, hybrid_loc=hyb)
        Xva = extract_features_generic(W_va, 16000.0, g, a, b, eps_s, 2.5, 12, hybrid_loc=hyb)
        Xte = extract_features_generic(W_te, 16000.0, g, a, b, eps_s, 2.5, 12, hybrid_loc=hyb)
        X_cache[name] = (Xtr, Xva, Xte)
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6)
        rf.fit(Xtr, y_tr)
        m_va = bin_metrics(y_va, rf.predict_proba(Xva)[:, 1])
        m_te = bin_metrics(y_te, rf.predict_proba(Xte)[:, 1])
        speech_res[name] = {"val": m_va, "test": m_te}
        print(f"  {name:<26} | Val EER={m_va['eer']:5.2f}% (AUC {m_va['auc']:.2f}%) | Test EER={m_te['eer']:5.2f}% (AUC {m_te['auc']:.2f}%, Spec@95 {m_te['spec95']:.1f}%)", flush=True)

    # 6. RAW + PreSig-Strong
    Xtr_c = np.hstack([X_cache["1_RAW_0_0_0"][0], X_cache["3_PreSig_Strong_0.85"][0]])
    Xva_c = np.hstack([X_cache["1_RAW_0_0_0"][1], X_cache["3_PreSig_Strong_0.85"][1]])
    Xte_c = np.hstack([X_cache["1_RAW_0_0_0"][2], X_cache["3_PreSig_Strong_0.85"][2]])
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6)
    rf.fit(Xtr_c, y_tr)
    m_va = bin_metrics(y_va, rf.predict_proba(Xva_c)[:, 1])
    m_te = bin_metrics(y_te, rf.predict_proba(Xte_c)[:, 1])
    speech_res["6_RAW_plus_PreSig_Strong"] = {"val": m_va, "test": m_te}
    print(f"  {'6_RAW_plus_PreSig_Strong':<26} | Val EER={m_va['eer']:5.2f}% (AUC {m_va['auc']:.2f}%) | Test EER={m_te['eer']:5.2f}% (AUC {m_te['auc']:.2f}%, Spec@95 {m_te['spec95']:.1f}%)", flush=True)
    results["speech_fornorm"] = speech_res

    # -------------------------------------------------------------------------
    # 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS, half_w=320ms)
    # -------------------------------------------------------------------------
    print("\n=== 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO, half_w=320ms, k=4) ===", flush=True)
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    daph_keys = ["1_RAW_0_0_0", "2_PreSig_Mild_0.35", "3_PreSig_Strong_0.85", "4_PreSig_Disp_beta*", "5_Hybrid_Loc_PreSig->RAW", "6_RAW_plus_PreSig_Strong"]
    d_metrics = {k: {"auc": [], "eer": [], "spec95": []} for k in daph_keys}

    for pid in patients:
        tr = np.where(s_d != pid)[0]
        te = np.where(s_d == pid)[0]
        eps_d = fit_eps_abs(W_d[tr])
        b_d = select_best_beta_fisher(W_d[tr], y_d[tr], 64.0, eps_d, 0.35, 0.35, 320.0, 4)
        feats_tr, feats_te = {}, {}
        for k, (g, a, b), hyb in [
            ("1_RAW_0_0_0", (0.0, 0.0, 0.0), False),
            ("2_PreSig_Mild_0.35", (0.35, 0.35, 0.0), False),
            ("3_PreSig_Strong_0.85", (0.85, 0.40, 0.0), False),
            ("4_PreSig_Disp_beta*", (0.35, 0.35, b_d), False),
            ("5_Hybrid_Loc_PreSig->RAW", (0.0, 0.0, 0.0), True),
        ]:
            feats_tr[k] = extract_features_generic(W_d[tr], 64.0, g, a, b, eps_d, 320.0, 4, hybrid_loc=hyb)
            feats_te[k] = extract_features_generic(W_d[te], 64.0, g, a, b, eps_d, 320.0, 4, hybrid_loc=hyb)
        feats_tr["6_RAW_plus_PreSig_Strong"] = np.hstack([feats_tr["1_RAW_0_0_0"], feats_tr["3_PreSig_Strong_0.85"]])
        feats_te["6_RAW_plus_PreSig_Strong"] = np.hstack([feats_te["1_RAW_0_0_0"], feats_te["3_PreSig_Strong_0.85"]])

        for k in daph_keys:
            rf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6)
            rf.fit(feats_tr[k], y_d[tr])
            probs = smooth_session_scores(rf.predict_proba(feats_te[k])[:, 1], sess_d[te], win=3)
            m = bin_metrics(y_d[te], probs)
            for mk in m:
                d_metrics[k][mk].append(m[mk])

    daph_res = {}
    for k in daph_keys:
        daph_res[k] = {mk: float(np.mean(d_metrics[k][mk])) for mk in ["auc", "eer", "spec95"]}
        r = daph_res[k]
        print(f"  {k:<26} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = daph_res

    # -------------------------------------------------------------------------
    # 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 20 Hz, 5-fold CV, half_w=450ms)
    # -------------------------------------------------------------------------
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Watch, 20 Hz, 5-fold CV, half_w=450ms, k=6) ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)

    probs_w = {k: np.zeros((len(y_idx), n_cls)) for k in daph_keys}
    eval_mask = np.zeros(len(y_idx), dtype=bool)
    for tr, te in folds:
        eval_mask[te] = True
        eps_w = fit_eps_abs(Ww[tr])
        b_w = select_best_beta_fisher(Ww[tr], y_idx[tr], 20.0, eps_w, 0.35, 0.35, 450.0, 6)
        feats_tr, feats_te = {}, {}
        for k, (g, a, b), hyb in [
            ("1_RAW_0_0_0", (0.0, 0.0, 0.0), False),
            ("2_PreSig_Mild_0.35", (0.35, 0.35, 0.0), False),
            ("3_PreSig_Strong_0.85", (0.85, 0.40, 0.0), False),
            ("4_PreSig_Disp_beta*", (0.35, 0.35, b_w), False),
            ("5_Hybrid_Loc_PreSig->RAW", (0.0, 0.0, 0.0), True),
        ]:
            feats_tr[k] = extract_features_generic(Ww[tr], 20.0, g, a, b, eps_w, 450.0, 6, hybrid_loc=hyb)
            feats_te[k] = extract_features_generic(Ww[te], 20.0, g, a, b, eps_w, 450.0, 6, hybrid_loc=hyb)
        feats_tr["6_RAW_plus_PreSig_Strong"] = np.hstack([feats_tr["1_RAW_0_0_0"], feats_tr["3_PreSig_Strong_0.85"]])
        feats_te["6_RAW_plus_PreSig_Strong"] = np.hstack([feats_te["1_RAW_0_0_0"], feats_te["3_PreSig_Strong_0.85"]])

        for k in daph_keys:
            rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6)
            rf.fit(feats_tr[k], y_idx[tr])
            probs_w[k][te] = rf.predict_proba(feats_te[k])

    wisdm_res = {}
    y_ev = y_idx[eval_mask]
    for k in daph_keys:
        mat = probs_w[k][eval_mask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        wisdm_res[k] = r
        print(f"  {k:<26} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = wisdm_res

    out_json = os.path.join(RESULTS_DIR, "00_ablation_vs_raw_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Ablation vs RAW completed in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
