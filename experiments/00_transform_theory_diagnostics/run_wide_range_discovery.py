"""
Wide-Range Parameter Discovery for the Generalized Pre-Signal Transform
Across All 3 Studies (Speech Deepfake, Gait Biometrics, Parkinson FoG).

Explores the expanded physical parameter space STRICTLY on training data (zero leakage):
    gamma in [-2.0, +2.0]  (<0 spectral resonance enhancement, 0 intact, >0 whitening/inversion)
    alpha in [-3.0, +3.0]  (fractional integration <-> high-order fractional differentiation)
    beta  in [-20.0, +20.0] (strong linear group-delay quadratic phase dispersion)

Uses genuine local-maximum Non-Maximum Suppression (NMS) peak detection (replacing fixed
K-segment splitting) and compares with the exact same Random Forest (300 trees):
  1. RAW (0.0, 0.0, 0.0)
  2. Wide-Range Optimal Single Operator (gamma*, alpha*, beta*) selected via train Fisher ratio
  3. Wide-Range Top-2 Distant Operators (best operator + best physically distinct operator in train)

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
from scipy.signal import find_peaks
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
from run_ablation_vs_raw import bin_metrics, load_fornorm_subset
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_transform_diagnostics import augment_3d, fit_eps_abs

RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def apply_wide_presignal_batch(
    W: np.ndarray, fs: float, gamma: float, alpha: float, beta: float, eps_abs: np.ndarray
) -> np.ndarray:
    """
    Generalized Pre-Signal operator supporting negative gamma (spectral enhancement),
    wide fractional order alpha in [-4, +4], and strong quadratic dispersion beta in [-30, +30].
    """
    M, N, C = W.shape
    W0 = W - np.mean(W, axis=1, keepdims=True)
    X = np.fft.rfft(W0, axis=1)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    w_norm = (freqs / (fs / 2.0))[None, :, None]
    omega = np.pi * w_norm

    mag = np.abs(X)
    max_m = np.max(mag, axis=1, keepdims=True) + 1e-9
    # Normalize magnitude before negative/high-gamma power for numerical stability
    mag_rel = (mag + eps_abs + 0.03 * max_m) / max_m
    inv_w = np.power(mag_rel, -gamma)
    # Clip extreme inversion gain to avoid float overflow when gamma > 1.5
    inv_w = np.clip(inv_w, 1e-6, 1e6)

    frac_op = np.power(0.04 + 1j * omega, alpha)
    disp_op = np.exp(1j * beta * np.pi * (w_norm ** 2))

    P = np.fft.irfft(X * inv_w * frac_op * disp_op, n=N, axis=1)
    # Scale-normalize each window/channel only for numerical hygiene (keeping relative energy in L1)
    return np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)


def extract_nms_presignal_features(
    W_raw: np.ndarray,
    fs: float,
    gamma: float,
    alpha: float,
    beta: float,
    eps_abs: np.ndarray,
    half_w_ms: float,
    min_dist_ms: float,
    fast_mode: bool = False,
) -> np.ndarray:
    """
    Extract unified 3-level Pre-Signal features using genuine local-maximum NMS peak detection.
    When fast_mode=True, returns compact (mean_sil + Zero-Phase log-mag) for fast grid search.
    """
    W = augment_3d(W_raw) if W_raw.shape[2] >= 3 else W_raw
    M, N, C = W.shape
    P = apply_wide_presignal_batch(W, fs, gamma, alpha, beta, eps_abs)
    P0 = P - np.mean(P, axis=1, keepdims=True)

    half_w = max(2, min(N // 2 - 2, int(round(fs * half_w_ms / 1000.0))))
    min_dist = max(2, int(round(fs * min_dist_ms / 1000.0)))
    L_win = 2 * half_w + 1
    hann = np.hanning(L_win)
    n_fft = max(16, 1 << int(np.ceil(np.log2(L_win))))
    n_bins = n_fft // 2 + 1
    idx_b = np.linspace(0, n_bins - 1, min(8, n_bins)).astype(int)

    if fast_mode:
        # Fast vectorized proxy for 392-point wide-range search:
        # Top-4 NMS-spaced peaks via stride-segmented maxima + Zero-Phase FFT
        k_p = max(3, min(8, N // max(min_dist * 2, 16)))
        P_pad = np.pad(P0, ((0, 0), (half_w, half_w), (0, 0)), mode="constant")
        abs_P = np.abs(P0)
        segs = np.array_split(np.arange(N), k_p)
        pk_idx = np.stack([s[0] + np.argmax(abs_P[:, s, :], axis=1) for s in segs], axis=2)
        m_g = np.arange(M)[:, None, None, None]
        c_g = np.arange(C)[None, :, None, None]
        off = np.arange(L_win)[None, None, None, :]
        sn = P_pad[m_g, pk_idx[:, :, :, None] + off, c_g]
        sn = sn * np.where(sn[:, :, :, half_w : half_w + 1] >= 0, 1.0, -1.0) * hann[None, None, None, :]
        sn = sn / (np.linalg.norm(sn, axis=3, keepdims=True) + 1e-8)
        mean_sil = np.mean(sn, axis=2)  # (M, C, L_win)

        pad_f = np.zeros((M, C, k_p, n_fft), dtype=np.float64)
        pad_f[:, :, :, : half_w + 1] = sn[:, :, :, half_w:]
        pad_f[:, :, :, n_fft - half_w :] = sn[:, :, :, :half_w]
        W_f = np.fft.rfft(pad_f, n=n_fft, axis=3)
        lm = np.mean(np.log1p(np.abs(W_f[:, :, :, idx_b]) / 1e-3), axis=2)
        return np.hstack([mean_sil.reshape(M, -1), lm.reshape(M, -1)])

    # FULL NMS PEAK DETECTION (exact local maxima with adaptive threshold & min_dist)
    mean_dc = np.mean(W, axis=1)
    var = np.mean(P0 ** 2, axis=1) + 1e-10
    st = np.sqrt(var)
    energy_p = np.log1p(st)
    skew = np.mean(P0 ** 3, axis=1) / (var ** 1.5)
    kurt = np.log1p(np.maximum(0.0, np.mean(P0 ** 4, axis=1) / (var ** 2)))
    crest = np.max(np.abs(P0), axis=1) / st
    e_sorted = np.sort(P0 ** 2, axis=1)[:, ::-1, :]
    conc = np.sum(e_sorted[:, : max(1, N // 10), :], axis=1) / (np.sum(e_sorted, axis=1) + 1e-10)

    n_dct_m = min(6, L_win)
    n_dct_s = min(4, L_win)
    nb = len(idx_b)
    n_plv = min(5, nb)
    n_cos = min(4, nb)
    n_sin = min(4, max(1, nb - 1))

    # Per-(sample, channel) NMS extraction
    feat_l23 = np.zeros((M, C, 5 + n_dct_m + n_dct_s + 2 * nb + n_plv + n_cos + n_sin), dtype=np.float64)

    for m in range(M):
        for c in range(C):
            sig = P0[m, :, c]
            abs_s = np.abs(sig)
            mx = float(np.max(abs_s)) + 1e-9
            med = float(np.median(abs_s))
            mad = float(np.median(np.abs(abs_s - med))) + 1e-9
            thr = min(0.45 * mx, max(0.25 * mx, med + 1.0 * mad))
            pks, _ = find_peaks(abs_s, distance=min_dist, height=thr)
            if len(pks) == 0:
                pks = np.array([int(np.argmax(abs_s))], dtype=int)
            elif len(pks) > 24:
                top = np.argsort(abs_s[pks])[-24:]
                pks = np.sort(pks[top])

            kp = len(pks)
            sn_mat = np.zeros((kp, L_win), dtype=np.float64)
            norms = np.zeros(kp, dtype=np.float64)
            for k_i, pk in enumerate(pks):
                sgn = 1.0 if sig[pk] >= 0.0 else -1.0
                ini, fin = pk - half_w, pk + half_w + 1
                s_ini, s_fin = max(0, ini), min(N, fin)
                d_ini = s_ini - ini
                sn_mat[k_i, d_ini : d_ini + (s_fin - s_ini)] = sig[s_ini:s_fin] * sgn
                sn_mat[k_i] *= hann
                nrm = float(np.linalg.norm(sn_mat[k_i])) + 1e-8
                norms[k_i] = nrm
                sn_mat[k_i] /= nrm

            mean_sil = np.mean(sn_mat, axis=0)
            std_sil = np.std(sn_mat, axis=0) if kp > 1 else np.zeros(L_win)

            imp_e = np.log1p(float(np.mean(norms)))
            shimmer = float(np.std(norms) / (np.mean(norms) + 1e-8)) if kp > 1 else 0.0
            if kp > 2:
                iv = np.diff(pks).astype(np.float64)
                jitter = float(np.std(iv) / (np.mean(iv) + 1e-6))
            else:
                jitter = 0.0
            pk_rate = float(kp) / (N / fs)
            pre_e = float(np.sum(mean_sil[:half_w] ** 2))
            post_e = float(np.sum(mean_sil[half_w + 1 :] ** 2))
            asym = (post_e - pre_e) / (post_e + pre_e + 1e-6)

            d_m = fft_dct(mean_sil, type=2, norm="ortho")[:n_dct_m]
            d_s = fft_dct(std_sil, type=2, norm="ortho")[:n_dct_s]

            zp = np.zeros((kp, n_fft), dtype=np.float64)
            zp[:, : half_w + 1] = sn_mat[:, half_w:]
            zp[:, n_fft - half_w :] = sn_mat[:, :half_w]
            Wf = np.fft.rfft(zp, n=n_fft, axis=1)[:, idx_b]
            mw = np.abs(Wf) + 1e-6
            lm = np.log1p(mw / 1e-3)
            uph = Wf / mw
            mph = np.mean(uph, axis=0)

            feat_l23[m, c] = np.concatenate([
                [imp_e, shimmer, jitter, pk_rate, asym],
                d_m, d_s,
                np.mean(lm, axis=0),
                np.std(lm, axis=0) if kp > 1 else np.zeros(nb),
                np.abs(mph[:n_plv]),
                np.real(mph[:n_cos]),
                np.imag(mph[1 : 1 + n_sin]),
            ])

    # Level 3: Autocorrelation of P0
    P_f = np.fft.rfft(P0, axis=1)
    ac = np.fft.irfft(np.abs(P_f) ** 2, n=N, axis=1)
    ac_n = ac / (ac[:, 0:1, :] + 1e-8)
    ac_dct = fft_dct(ac_n[:, 1 : N // 2, :], type=2, norm="ortho", axis=1)[:, :8, :].reshape(M, -1)

    X_out = np.hstack([mean_dc, energy_p, skew, kurt, crest, conc, feat_l23.reshape(M, -1), ac_dct])
    return np.nan_to_num(X_out.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def search_wide_range_on_train(
    W_tr: np.ndarray, y_tr: np.ndarray, fs: float, eps_abs: np.ndarray, half_w_ms: float, min_dist_ms: float
):
    """
    Search the expanded parameter space strictly on training data (zero leakage):
      gamma in {-2.0, -1.0, -0.5, 0.0, 0.35, 0.75, 1.25, 2.0}
      alpha in {-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0}
      beta  in {-20.0, -8.0, -2.0, 0.0, +2.0, +8.0, +20.0}
    Returns best_1 and best_2 (physically distinct second operator).
    """
    rng = np.random.default_rng(42)
    idx = rng.choice(len(W_tr), size=min(320, len(W_tr)), replace=False)
    Ws, ys = W_tr[idx], y_tr[idx]
    classes = np.unique(ys)

    gammas = [-2.0, -1.0, -0.5, 0.0, 0.35, 0.75, 1.25, 2.0]
    alphas = [-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0]
    betas = [-20.0, -8.0, -2.0, 0.0, 2.0, 8.0, 20.0]

    scored = []
    for g in gammas:
        for a in alphas:
            for b in betas:
                X = extract_nms_presignal_features(Ws, fs, g, a, b, eps_abs, half_w_ms, min_dist_ms, fast_mode=True)
                mu = np.mean(X, axis=0)
                sb = np.zeros_like(mu)
                sw = np.zeros_like(mu)
                for c in classes:
                    mc = ys == c
                    nc = int(np.sum(mc))
                    if nc < 2:
                        continue
                    xc = X[mc]
                    muc = np.mean(xc, axis=0)
                    sb += nc * ((muc - mu) ** 2)
                    sw += np.sum((xc - muc) ** 2, axis=0)
                jf = float(np.mean(sb / (sw + 1e-6)))
                scored.append((jf, (g, a, b)))

    scored.sort(key=lambda t: t[0], reverse=True)
    best_1 = scored[0][1]
    # Pick best physically distinct second operator (different gamma or alpha regime)
    best_2 = scored[1][1]
    for _, p in scored[1:]:
        if abs(p[0] - best_1[0]) >= 0.75 or abs(p[1] - best_1[1]) >= 1.5:
            best_2 = p
            break
    return best_1, best_2, scored[:5]


def main():
    t0 = time.perf_counter()
    results = {}

    # -------------------------------------------------------------------------
    # 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, NMS detector, wide range)
    # -------------------------------------------------------------------------
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, 16 kHz, WIDE-RANGE DISCOVERY) ===", flush=True)
    W_tr, y_tr = load_fornorm_subset("training", 1000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 500)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5

    p1_s, p2_s, top5_s = search_wide_range_on_train(W_tr, y_tr, 16000.0, eps_s, half_w_ms=2.5, min_dist_ms=2.5)
    print(f"  [Train Fisher Top-3] {[(round(sc,4), p) for sc, p in top5_s[:3]]}", flush=True)

    X_raw_tr = extract_nms_presignal_features(W_tr, 16000.0, 0.0, 0.0, 0.0, eps_s, 2.5, 2.5)
    X_raw_te = extract_nms_presignal_features(W_te, 16000.0, 0.0, 0.0, 0.0, eps_s, 2.5, 2.5)
    X_p1_tr = extract_nms_presignal_features(W_tr, 16000.0, *p1_s, eps_s, 2.5, 2.5)
    X_p1_te = extract_nms_presignal_features(W_te, 16000.0, *p1_s, eps_s, 2.5, 2.5)
    X_p2_tr = extract_nms_presignal_features(W_tr, 16000.0, *p2_s, eps_s, 2.5, 2.5)
    X_p2_te = extract_nms_presignal_features(W_te, 16000.0, *p2_s, eps_s, 2.5, 2.5)

    res_s = {"best_1": p1_s, "best_2": p2_s}
    for name, Xtr, Xte in [
        ("RAW_0_0_0", X_raw_tr, X_raw_te),
        ("Wide_Best1", X_p1_tr, X_p1_te),
        ("Wide_Top2_Pair", np.hstack([X_p1_tr, X_p2_tr]), np.hstack([X_p1_te, X_p2_te])),
    ]:
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=6)
        rf.fit(Xtr, y_tr)
        m = bin_metrics(y_te, rf.predict_proba(Xte)[:, 1])
        res_s[name] = m
        print(f"  {name:<18} | Test EER={m['eer']:5.2f}% | AUC={m['auc']:.2f}% | Spec@95={m['spec95']:.1f}%", flush=True)
    results["speech_fornorm"] = res_s

    # -------------------------------------------------------------------------
    # 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS, WIDE RANGE)
    # -------------------------------------------------------------------------
    print("\n=== 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO, WIDE-RANGE DISCOVERY) ===", flush=True)
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in ["RAW_0_0_0", "Wide_Best1", "Wide_Top2_Pair"]}
    d_p1s, d_p2s = [], []

    for pid in patients:
        tr, te = np.where(s_d != pid)[0], np.where(s_d == pid)[0]
        eps_d = fit_eps_abs(W_d[tr])
        p1, p2, _ = search_wide_range_on_train(W_d[tr], y_d[tr], 64.0, eps_d, half_w_ms=320.0, min_dist_ms=160.0)
        d_p1s.append(p1); d_p2s.append(p2)

        Xr_tr = extract_nms_presignal_features(W_d[tr], 64.0, 0.0, 0.0, 0.0, eps_d, 320.0, 160.0)
        Xr_te = extract_nms_presignal_features(W_d[te], 64.0, 0.0, 0.0, 0.0, eps_d, 320.0, 160.0)
        X1_tr = extract_nms_presignal_features(W_d[tr], 64.0, *p1, eps_d, 320.0, 160.0)
        X1_te = extract_nms_presignal_features(W_d[te], 64.0, *p1, eps_d, 320.0, 160.0)
        X2_tr = extract_nms_presignal_features(W_d[tr], 64.0, *p2, eps_d, 320.0, 160.0)
        X2_te = extract_nms_presignal_features(W_d[te], 64.0, *p2, eps_d, 320.0, 160.0)

        for name, Xtr, Xte in [
            ("RAW_0_0_0", Xr_tr, Xr_te),
            ("Wide_Best1", X1_tr, X1_te),
            ("Wide_Top2_Pair", np.hstack([X1_tr, X2_tr]), np.hstack([X1_te, X2_te])),
        ]:
            rf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=6)
            rf.fit(Xtr, y_d[tr])
            pr = smooth_session_scores(rf.predict_proba(Xte)[:, 1], sess_d[te], win=3)
            m = bin_metrics(y_d[te], pr)
            for mk in m:
                d_m[name][mk].append(m[mk])

    print(f"  [Discovered Best1 per fold] {d_p1s}", flush=True)
    res_d = {"best_1_folds": d_p1s, "best_2_folds": d_p2s}
    for name in ["RAW_0_0_0", "Wide_Best1", "Wide_Top2_Pair"]:
        r = {mk: float(np.mean(d_m[name][mk])) for mk in ["auc", "eer", "spec95"]}
        res_d[name] = r
        print(f"  {name:<18} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = res_d

    # -------------------------------------------------------------------------
    # 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 20 Hz, 5-fold CV)
    # -------------------------------------------------------------------------
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Watch, 20 Hz, WIDE-RANGE DISCOVERY) ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)

    probs_w = {k: np.zeros((len(y_idx), n_cls)) for k in ["RAW_0_0_0", "Wide_Best1", "Wide_Top2_Pair"]}
    eval_mask = np.zeros(len(y_idx), dtype=bool)
    w_p1s, w_p2s = [], []

    for tr, te in folds:
        eval_mask[te] = True
        eps_w = fit_eps_abs(Ww[tr])
        p1, p2, _ = search_wide_range_on_train(Ww[tr], y_idx[tr], 20.0, eps_w, half_w_ms=450.0, min_dist_ms=300.0)
        w_p1s.append(p1); w_p2s.append(p2)

        Xr_tr = extract_nms_presignal_features(Ww[tr], 20.0, 0.0, 0.0, 0.0, eps_w, 450.0, 300.0)
        Xr_te = extract_nms_presignal_features(Ww[te], 20.0, 0.0, 0.0, 0.0, eps_w, 450.0, 300.0)
        X1_tr = extract_nms_presignal_features(Ww[tr], 20.0, *p1, eps_w, 450.0, 300.0)
        X1_te = extract_nms_presignal_features(Ww[te], 20.0, *p1, eps_w, 450.0, 300.0)
        X2_tr = extract_nms_presignal_features(Ww[tr], 20.0, *p2, eps_w, 450.0, 300.0)
        X2_te = extract_nms_presignal_features(Ww[te], 20.0, *p2, eps_w, 450.0, 300.0)

        for name, Xtr, Xte in [
            ("RAW_0_0_0", Xr_tr, Xr_te),
            ("Wide_Best1", X1_tr, X1_te),
            ("Wide_Top2_Pair", np.hstack([X1_tr, X2_tr]), np.hstack([X1_te, X2_te])),
        ]:
            rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=6)
            rf.fit(Xtr, y_idx[tr])
            probs_w[name][te] = rf.predict_proba(Xte)

    print(f"  [Discovered Best1 per fold] {w_p1s}", flush=True)
    res_w = {"best_1_folds": w_p1s, "best_2_folds": w_p2s}
    y_ev = y_idx[eval_mask]
    for name in ["RAW_0_0_0", "Wide_Best1", "Wide_Top2_Pair"]:
        mat = probs_w[name][eval_mask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        res_w[name] = r
        print(f"  {name:<18} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w

    out_json = os.path.join(RESULTS_DIR, "00_wide_range_discovery_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Wide-range discovery completed in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
