"""
Controlled In-Place Micro-Window Quality Filtering Ablation (57 dims vs. 57 dims)
on the Winning Linear Dispersive Pre-Signal Operator (gamma=0.0, alpha=+0.35, beta*)
Across All 3 Domains:
  1. Speech Deepfake (FoR-norm, 4000 train -> 1000 val / 2000 test, beta=-15.0)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients, beta=-20.0)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold CV, beta=-6.0)

Tests Prof. San Segundo's in-place quality gating hypothesis WITHOUT adding extra feature bloat:
  Instead of blindly averaging all K candidate micro-windows, score each candidate m_k with a
  physical quality metric Q_k and aggregate ONLY the highest-quality micro-windows (Top-50% or
  Top-33%, or fixed threshold with safe Top-2 fallback):
    - Baseline_Blind:   Standard blind average over all K segments (57 dims/ch)
    - Q1_Crest:         Local impulsivity |m_k[0]| / RMS(m_k) (rejects flat noise / fricatives)
    - Q2_Energy:        Local RMS energy ||m_k||_2 (rejects silences / pauses)
    - Q3_PulseBoth:     Combined Q_crest * log(1 + E_k / med_E) (requires BOTH loud AND impulsive)
    - Q4_Consensus:     Cosine agreement <m_k, mean(m)> (rejects outlier / corrupted windows)
    - Q3_HardThr+Rate:  Fixed physical threshold (crest > 2.0 & rel_E > 0.35, fallback Top-2) + 1 scalar pass_rate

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
from run_transform_diagnostics import augment_3d
from run_wide_range_discovery import apply_wide_presignal_batch

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
EPS_DUMMY = np.array([[[1e-5]]], dtype=np.float64)


def extract_quality_filtered_features(
    W_raw: np.ndarray,
    fs: float,
    beta: float,
    half_w_ms: float,
    k_pool: int,
    mode: str = "blind",
    keep_frac: float = 0.5,
) -> np.ndarray:
    """
    Exact 57-dim/ch Linear Dispersive Pre-Signal extractor (gamma=0.0, alpha=+0.35, beta),
    replacing the blind micro-window average IN-PLACE with quality-filtered aggregation.
    Modes:
      - 'blind':       average all k_pool segments (standard baseline)
      - 'Q1_crest':    keep top keep_frac by local crest |m[0]| / RMS(m)
      - 'Q2_energy':   keep top keep_frac by local energy ||m||_2
      - 'Q3_both':     keep top keep_frac by crest * log1p(rel_energy)
      - 'Q4_cons':     keep top keep_frac by cosine similarity to initial mean
      - 'Q3_hardthr':  keep windows with (crest > 2.0 & rel_energy > 0.35), fallback top-2, +1 scalar pass_rate
    """
    W = augment_3d(W_raw) if W_raw.shape[2] >= 3 else W_raw
    M, N, C = W.shape
    P = apply_wide_presignal_batch(W, fs, 0.0, 0.35, beta, EPS_DUMMY)
    P0 = P - np.mean(P, axis=1, keepdims=True)

    # Global signal stats (identical across all modes)
    mean_dc = np.mean(W, axis=1)
    var = np.mean(P0 ** 2, axis=1) + 1e-10
    st = np.sqrt(var)
    energy_p = np.log1p(st)
    skew = np.mean(P0 ** 3, axis=1) / (var ** 1.5)
    kurt = np.log1p(np.maximum(0.0, np.mean(P0 ** 4, axis=1) / (var ** 2)))
    crest = np.max(np.abs(P0), axis=1) / st
    e_sorted = np.sort(P0 ** 2, axis=1)[:, ::-1, :]
    conc = np.sum(e_sorted[:, : max(1, N // 10), :], axis=1) / (np.sum(e_sorted, axis=1) + 1e-10)

    # Extract k_pool candidate micro-windows
    abs_P = np.abs(P0)
    seg_splits = np.array_split(np.arange(N), k_pool)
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
    local_crest = sn_pk / sn_rms
    med_rms = np.median(sn_rms, axis=2, keepdims=True) + 1e-9
    rel_energy = sn_rms / med_rms

    win_tap = np.hanning(L_win)[None, None, None, :]
    sn_w = snippets * win_tap
    norms = np.linalg.norm(sn_w, axis=3, keepdims=True) + 1e-8
    sn_norm = sn_w / norms  # (M, C, K, L_win)

    # Compute binary selection mask sel of shape (M, C, K)
    k_keep = max(2, int(round(k_pool * keep_frac)))
    extra_rate = None

    if mode == "blind":
        sel = np.ones((M, C, k_pool), dtype=np.float64)
    elif mode == "Q3_hardthr":
        raw_pass = (local_crest > 2.0) & (rel_energy > 0.35)
        extra_rate = np.mean(raw_pass, axis=2)  # (M, C)
        # Fallback to top-2 by Q3_both if fewer than 2 windows pass
        q3 = local_crest * np.log1p(rel_energy)
        top2_idx = np.argsort(q3, axis=2)[:, :, -2:]
        fallback = np.zeros_like(raw_pass, dtype=bool)
        np.put_along_axis(fallback, top2_idx, True, axis=2)
        use_fb = np.sum(raw_pass, axis=2, keepdims=True) < 2
        sel = np.where(use_fb, fallback, raw_pass).astype(np.float64)
    else:
        if mode == "Q1_crest":
            score = local_crest
        elif mode == "Q2_energy":
            score = sn_rms
        elif mode == "Q3_both":
            score = local_crest * np.log1p(rel_energy)
        elif mode == "Q4_cons":
            init_mean = np.mean(sn_norm, axis=2, keepdims=True)
            init_mean /= np.linalg.norm(init_mean, axis=3, keepdims=True) + 1e-9
            score = np.sum(sn_norm * init_mean, axis=3)
        else:
            raise ValueError(mode)
        top_idx = np.argsort(score, axis=2)[:, :, -k_keep:]
        sel = np.zeros((M, C, k_pool), dtype=np.float64)
        np.put_along_axis(sel, top_idx, 1.0, axis=2)

    # Normalize weights over selected micro-windows
    w = sel / (np.sum(sel, axis=2, keepdims=True) + 1e-12)  # (M, C, K)

    # Quality-filtered mean & std micro-window
    mean_snip = np.sum(sn_norm * w[:, :, :, None], axis=2)
    std_snip = np.sqrt(np.sum(w[:, :, :, None] * ((sn_norm - mean_snip[:, :, None, :]) ** 2), axis=2) + 1e-12)

    # Quality-filtered impact energy & shimmer
    n0 = norms[:, :, :, 0]
    m_n0 = np.sum(n0 * w, axis=2)
    s_n0 = np.sqrt(np.sum(w * ((n0 - m_n0[:, :, None]) ** 2), axis=2) + 1e-12)
    impact_energy = np.log1p(m_n0)
    shimmer = s_n0 / (m_n0 + 1e-8)

    # Jitter on selected peaks (sorted by time)
    jitter = np.zeros((M, C), dtype=np.float64)
    for i in range(M):
        for c in range(C):
            pks = peak_idx[i, c, sel[i, c] > 0.5]
            if len(pks) > 2:
                iv = np.diff(np.sort(pks)).astype(np.float64)
                jitter[i, c] = np.std(iv) / (np.mean(iv) + 1e-6)

    pre_e = np.sum(mean_snip[:, :, :half_w] ** 2, axis=2)
    post_e = np.sum(mean_snip[:, :, half_w + 1 :] ** 2, axis=2)
    asym = (post_e - pre_e) / (post_e + pre_e + 1e-6)

    snip_dct = fft_dct(mean_snip, type=2, norm="ortho", axis=2)[:, :, : min(6, L_win)].reshape(M, -1)
    std_dct = fft_dct(std_snip, type=2, norm="ortho", axis=2)[:, :, : min(4, L_win)].reshape(M, -1)

    n_fft = max(16, 1 << int(np.ceil(np.log2(L_win))))
    padded = np.zeros((M, C, k_pool, n_fft), dtype=np.float64)
    padded[:, :, :, : half_w + 1] = sn_norm[:, :, :, half_w:]
    padded[:, :, :, n_fft - half_w :] = sn_norm[:, :, :, :half_w]

    W_fft = np.fft.rfft(padded, n=n_fft, axis=3)
    mag_w = np.abs(W_fft) + 1e-6
    log_mag = np.log1p(mag_w / 1e-3)
    unit_ph = W_fft / mag_w

    idx_b = np.linspace(0, W_fft.shape[3] - 1, min(8, W_fft.shape[3])).astype(int)
    lm_b = log_mag[:, :, :, idx_b]
    mean_lm_3 = np.sum(lm_b * w[:, :, :, None], axis=2)
    std_lm_3 = np.sqrt(np.sum(w[:, :, :, None] * ((lm_b - mean_lm_3[:, :, None, :]) ** 2), axis=2) + 1e-12)
    mean_lm = mean_lm_3.reshape(M, -1)
    std_lm = std_lm_3.reshape(M, -1)

    mean_ph = np.sum(unit_ph[:, :, :, idx_b] * w[:, :, :, None], axis=2)
    plv = np.abs(mean_ph[:, :, : min(5, len(idx_b))]).reshape(M, -1)
    cos_ph = np.real(mean_ph[:, :, : min(4, len(idx_b))]).reshape(M, -1)
    sin_ph = np.imag(mean_ph[:, :, 1 : min(5, len(idx_b))]).reshape(M, -1)

    P_f = np.fft.rfft(P0, axis=1)
    ac = np.fft.irfft(np.abs(P_f) ** 2, n=N, axis=1)
    ac_n = ac / (ac[:, 0:1, :] + 1e-8)
    ac_dct = fft_dct(ac_n[:, 1 : N // 2, :], type=2, norm="ortho", axis=1)[:, :8, :].reshape(M, -1)

    blocks = [
        mean_dc, energy_p, skew, kurt, crest, conc,
        impact_energy, shimmer, jitter, asym,
        snip_dct, std_dct, mean_lm, std_lm, plv, cos_ph, sin_ph, ac_dct,
    ]
    if extra_rate is not None:
        blocks.append(extra_rate)
    return np.nan_to_num(np.hstack(blocks).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def main():
    t0 = time.perf_counter()
    results = {}

    MODES = [
        ("Baseline_Blind",       "blind",      1.00),
        ("Q1_Crest_Top50%",      "Q1_crest",   0.50),
        ("Q2_Energy_Top50%",     "Q2_energy",  0.50),
        ("Q3_PulseBoth_Top50%",  "Q3_both",    0.50),
        ("Q3_PulseBoth_Top33%",  "Q3_both",    0.33),
        ("Q4_Consensus_Top50%",  "Q4_cons",    0.50),
        ("Q3_HardThr+Rate",      "Q3_hardthr", 0.50),
    ]

    # 1. SPEECH (FoR-norm, 4000 train -> 1000 val / 2000 test, beta=-15.0, k_pool=24)
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, Linear beta=-15.0, k_pool=24) ===", flush=True)
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 1000)
    res_s = {}
    for label, mode, frac in MODES:
        kp = 12 if mode == "blind" else 24
        Xtr = extract_quality_filtered_features(W_tr, 16000.0, -15.0, 2.5, kp, mode, frac)
        Xva = extract_quality_filtered_features(W_va, 16000.0, -15.0, 2.5, kp, mode, frac)
        Xte = extract_quality_filtered_features(W_te, 16000.0, -15.0, 2.5, kp, mode, frac)
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=8).fit(Xtr, y_tr)
        mv = bin_metrics(y_va, rf.predict_proba(Xva)[:, 1])
        mt = bin_metrics(y_te, rf.predict_proba(Xte)[:, 1])
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[label] = {"dims": int(Xtr.shape[1]), "val": mv, "test": mt}
        print(f"  {label:<22} ({Xtr.shape[1]:3d}d) | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:5.1f}%", flush=True)
    results["speech_fornorm"] = res_s

    # 2. DAPHNET FoG (LOSO 8 pat, beta=-20.0, k_pool=8)
    print("\n=== 2. PARKINSON DAPHNET FoG (LOSO 8 pat, Linear beta=-20.0, k_pool=8) ===", flush=True)
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    splits_d = [(np.where(s_d != pid)[0], np.where(s_d == pid)[0]) for pid in patients]
    res_d = {}
    for label, mode, frac in MODES:
        kp = 4 if mode == "blind" else 8
        Xd = extract_quality_filtered_features(W_d, 64.0, -20.0, 320.0, kp, mode, frac)
        aucs, eers, s95s = [], [], []
        for tr, te in splits_d:
            rf = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=8).fit(Xd[tr], y_d[tr])
            pr = smooth_session_scores(rf.predict_proba(Xd[te])[:, 1], sess_d[te], win=3)
            m = bin_metrics(y_d[te], pr)
            aucs.append(m["auc"]); eers.append(m["eer"]); s95s.append(m["spec95"])
        r = {"dims": int(Xd.shape[1]), "auc": float(np.mean(aucs)), "eer": float(np.mean(eers)), "spec95": float(np.mean(s95s))}
        res_d[label] = r
        print(f"  {label:<22} ({r['dims']:3d}d) | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = res_d

    # 3. WISDM-19 WATCH (51 subj, 5-fold CV, beta=-6.0, k_pool=12)
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Watch, Linear beta=-6.0, k_pool=12) ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)
    emask = np.zeros(len(y_idx), dtype=bool)
    for _, te in folds:
        emask[te] = True
    y_ev = y_idx[emask]

    res_w = {}
    for label, mode, frac in MODES:
        kp = 6 if mode == "blind" else 12
        Xw = extract_quality_filtered_features(Ww, 20.0, -6.0, 450.0, kp, mode, frac)
        pr_all = np.zeros((len(y_idx), n_cls))
        for tr, te in folds:
            rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=8).fit(Xw[tr], y_idx[tr])
            pr_all[te] = rf.predict_proba(Xw[te])
        r = evaluate_multiclass(y_ev, np.argmax(pr_all[emask], axis=1), y_proba=pr_all[emask], classes=np.arange(n_cls))
        r["dims"] = int(Xw.shape[1])
        res_w[label] = r
        print(f"  {label:<22} ({r['dims']:3d}d) | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w

    out_json = os.path.join(RESULTS_DIR, "00_quality_gated_aggregation_3domains.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Quality-Gated Aggregation results in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
