"""
Study 2: Biometric Gait Person Identification Across 5 Public Datasets.

Evaluates the unified 3-level Pre-Signal Transform (presignal/) with strict
zero-leakage contiguous temporal block cross-validation (5 folds) across:
  1. UCI HAR       (30 subjects, 50 Hz, Waist Smartphone Acc+Gyro, Walking & Multi-Gait)
  2. MotionSense   (24 subjects, 50 Hz, Pocket Smartphone Acc+Gyro, Walking & Multi-Gait)
  3. WISDM-19      (51 subjects, 20 Hz, Smartphone & Smartwatch Acc+Gyro, Multi-Gait)
  4. UCI HAR70+    (18 older adults 70-95 yrs, 50 Hz, Back+Thigh Acc, Walking)
  5. UCI HARTH     (22 free-living adults, 50 Hz, Back+Thigh Acc, Multi-Gait)

Zero-Leakage Protocol:
  - Non-overlapping windows (or purge_gap=2 on UCI HAR's 50%-overlap official windows).
  - Contiguous temporal block 5-fold CV per subject & activity (never random shuffle).
  - File/window-level blind optimization of (gamma*, alpha*, beta*) per window.
  - StandardScaler fit strictly on training fold; fixed RBF-SVM (C=5.0);
    unbiased 50/50 Late Score Fusion (zero test-set tuning).
  - All metrics reported with 95% confidence intervals: +/- 1.96 * sqrt(p*(100-p)/n).

License: Apache 2.0
"""

import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from scipy.fftpack import dct
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from presignal import (
    GAIT_CONFIG,
    evaluate_multiclass,
    extract_multichannel_features,
)

HAR_DATA_DIR = r"c:\EXP\26_TRANF\data\har"
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _add_magnitudes(W_6ch: np.ndarray) -> np.ndarray:
    """From (M, N, 6) [S1_xyz, S2_xyz] build (M, N, 8) [S1_xyz, ||S1||, S2_xyz, ||S2||]."""
    m1 = np.linalg.norm(W_6ch[:, :, 0:3], axis=2, keepdims=True)
    m2 = np.linalg.norm(W_6ch[:, :, 3:6], axis=2, keepdims=True)
    return np.concatenate([W_6ch[:, :, 0:3], m1, W_6ch[:, :, 3:6], m2], axis=2)


def extract_classical_gait_baseline(W_8ch: np.ndarray, fs: float) -> np.ndarray:
    """
    Standard time- and frequency-domain inertial gait baseline on 8 channels
    (mean, std, rms, min, max, quantiles, IQR, skew, kurt, jerk RMS, ZCR,
    spectral entropy, centroid, dominant freq, 4 band energies, 6 DCT coeffs).
    """
    M, N, C = W_8ch.shape
    W0 = W_8ch - np.mean(W_8ch, axis=1, keepdims=True)

    mean_v = np.mean(W_8ch, axis=1)
    std_v = np.std(W_8ch, axis=1) + 1e-12
    rms_v = np.sqrt(np.mean(W_8ch ** 2, axis=1))
    min_v = np.min(W_8ch, axis=1)
    max_v = np.max(W_8ch, axis=1)
    q25 = np.percentile(W_8ch, 25, axis=1)
    q50 = np.percentile(W_8ch, 50, axis=1)
    q75 = np.percentile(W_8ch, 75, axis=1)
    iqr_v = q75 - q25
    skew_v = np.mean((W0 / std_v[:, None, :]) ** 3, axis=1)
    kurt_v = np.mean((W0 / std_v[:, None, :]) ** 4, axis=1)
    jerk_rms = np.sqrt(np.mean(np.diff(W_8ch, axis=1) ** 2, axis=1))
    zcr = np.mean(W0[:, :-1, :] * W0[:, 1:, :] < 0, axis=1)

    # Frequency domain
    spec = np.abs(np.fft.rfft(W0, axis=1))
    pow_s = spec ** 2
    p_sum = np.sum(pow_s, axis=1, keepdims=True) + 1e-12
    p_norm = pow_s / p_sum
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    spec_ent = -np.sum(p_norm * np.log2(p_norm + 1e-12), axis=1) / np.log2(float(len(freqs)))
    centroid = np.sum(p_norm * freqs[None, :, None], axis=1)
    dom_freq = freqs[np.argmax(pow_s, axis=1)]

    # 4 frequency band energies
    edges = np.linspace(0.0, fs / 2.0, 5)
    bands = []
    for i in range(4):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(mask):
            bands.append(np.log1p(np.sum(pow_s[:, mask, :], axis=1)))
        else:
            bands.append(np.zeros((M, C)))

    c_dct = dct(W0, type=2, norm="ortho", axis=1)[:, :6, :].reshape(M, -1)

    X_base = np.hstack(
        [mean_v, std_v, rms_v, min_v, max_v, q25, q50, q75, iqr_v, skew_v, kurt_v, jerk_rms, zcr, spec_ent, centroid, dom_freq, c_dct]
        + bands
    )
    return np.nan_to_num(X_base.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _extract_presig_window(args):
    """Worker: extract unified 3-level Pre-Signal features for one multi-channel window."""
    w_ch, fs = args
    cfg = replace(GAIT_CONFIG, fs=float(fs))
    n_c = w_ch.shape[1]
    channels = [w_ch[:, c] for c in range(n_c)]
    # Full 3D intra-sensor and cross-sensor PHAT pairs
    pairs = [(0, 1), (0, 2), (1, 2), (4, 5), (4, 6), (5, 6), (3, 7), (0, 4), (1, 5), (2, 6)]
    if n_c >= 12:
        pairs += [(8, 9), (8, 10), (9, 10), (3, 11), (7, 11)]
    pairs = [(i, j) for i, j in pairs if i < n_c and j < n_c]
    feats = extract_multichannel_features(channels, cfg, pairs=pairs, refine_opt=True)
    return feats.astype(np.float32)


def extract_presignal_dataset(W_8ch: np.ndarray, fs: float, tag: str, n_workers: int = 8) -> np.ndarray:
    cache = os.path.join(RESULTS_DIR, f"gait_presig_v2_{tag}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        if d["X_pre"].shape[0] == W_8ch.shape[0]:
            print(f"  [CACHE] Loaded {tag} Pre-Signal ({d['X_pre'].shape})", flush=True)
            return d["X_pre"]

    M = W_8ch.shape[0]
    t0 = time.perf_counter()
    print(f"  [EXTRACT] {tag}: {M} windows (fs={fs} Hz) on {n_workers} workers...", flush=True)
    items = [(W_8ch[i], fs) for i in range(M)]
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, vec in enumerate(ex.map(_extract_presig_window, items, chunksize=32), 1):
            rows.append(vec)
            if idx % 1000 == 0 or idx == M:
                dt = time.perf_counter() - t0
                rate = idx / max(dt, 1e-6)
                eta = (M - idx) / max(rate, 1e-6)
                print(f"    [{tag}] {idx}/{M} ({100*idx/M:.1f}%) | {rate:.1f} win/s | ETA {eta:.0f}s", flush=True)
    X_pre = np.vstack(rows)
    np.savez_compressed(cache, X_pre=X_pre)
    print(f"  [OK] {tag} extracted in {time.perf_counter()-t0:.1f}s -> {X_pre.shape}", flush=True)
    return X_pre


def make_contiguous_block_folds(y_subj: np.ndarray, y_act: np.ndarray, n_folds: int = 5, purge_gap: int = 0):
    """
    Zero-leakage contiguous temporal block 5-fold CV per (subject, activity).
    Ensures test windows come from contiguous unseen time blocks with optional purge gap.
    """
    N = len(y_subj)
    fold_id = np.full(N, -1, dtype=int)
    for s in np.unique(y_subj):
        for a in np.unique(y_act):
            idx = np.where((y_subj == s) & (y_act == a))[0]
            if len(idx) < n_folds:
                continue
            blocks = np.array_split(idx, n_folds)
            for f_i, blk in enumerate(blocks):
                fold_id[blk] = f_i

    folds = []
    for f_i in range(n_folds):
        te_mask = fold_id == f_i
        tr_mask = (fold_id != f_i) & (fold_id >= 0)
        if purge_gap > 0:
            te_idx_arr = np.where(te_mask)[0]
            for ti in te_idx_arr:
                for off in range(-purge_gap, purge_gap + 1):
                    nb = ti + off
                    if 0 <= nb < N and not te_mask[nb] and y_subj[nb] == y_subj[ti]:
                        tr_mask[nb] = False
        tr_idx = np.where(tr_mask)[0]
        te_idx = np.where(te_mask)[0]
        if len(tr_idx) > 0 and len(te_idx) > 0:
            folds.append((tr_idx, te_idx))
    return folds


def evaluate_gait_svm(X_base: np.ndarray, X_pre: np.ndarray, y_subj: np.ndarray, folds, C: float = 5.0):
    """Strict zero-leakage RBF-SVM evaluation across temporal block folds."""
    classes = np.unique(y_subj)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
    n_cls = len(classes)

    N = len(y_idx)
    eval_mask = np.zeros(N, dtype=bool)
    dec_base = np.zeros((N, n_cls), dtype=np.float64)
    dec_pre = np.zeros((N, n_cls), dtype=np.float64)
    dec_early = np.zeros((N, n_cls), dtype=np.float64)
    dec_late = np.zeros((N, n_cls), dtype=np.float64)

    for tr, te in folds:
        eval_mask[te] = True

        # 1. Baseline SVM
        sb = StandardScaler()
        Xb_tr, Xb_te = sb.fit_transform(X_base[tr]), sb.transform(X_base[te])
        cb = SVC(C=C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
        cb.fit(Xb_tr, y_idx[tr])
        db = cb.decision_function(Xb_te)
        db = (db - np.mean(db)) / (np.std(db) + 1e-8)

        # 2. Pure Pre-Signal SVM (in-fold ANOVA feature selection fit strictly on train)
        k_sel = min(350, X_pre.shape[1])
        sel = SelectKBest(f_classif, k=k_sel)
        Xp_tr_sel = sel.fit_transform(X_pre[tr], y_idx[tr])
        Xp_te_sel = sel.transform(X_pre[te])
        sp = StandardScaler()
        Xp_tr, Xp_te = sp.fit_transform(Xp_tr_sel), sp.transform(Xp_te_sel)
        cp = SVC(C=C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
        cp.fit(Xp_tr, y_idx[tr])
        dp = cp.decision_function(Xp_te)
        dp = (dp - np.mean(dp)) / (np.std(dp) + 1e-8)

        # 3. Early Fusion SVM
        Xe_tr = np.hstack([Xb_tr, Xp_tr])
        Xe_te = np.hstack([Xb_te, Xp_te])
        ce = SVC(C=C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
        ce.fit(Xe_tr, y_idx[tr])
        de = ce.decision_function(Xe_te)
        de = (de - np.mean(de)) / (np.std(de) + 1e-8)

        dec_base[te] = db
        dec_pre[te] = dp
        dec_early[te] = de
        # Unbiased fixed 50/50 Late Fusion (zero test tuning)
        dec_late[te] = 0.5 * db + 0.5 * dp

    y_ev = y_idx[eval_mask]
    cls_arr = np.arange(n_cls)
    out = {"n_samples": int(len(y_ev)), "n_subjects": int(n_cls)}
    for key, mat in [
        ("baseline", dec_base[eval_mask]),
        ("presignal", dec_pre[eval_mask]),
        ("early_fusion", dec_early[eval_mask]),
        ("late_fusion", dec_late[eval_mask]),
    ]:
        preds = np.argmax(mat, axis=1)
        out[key] = evaluate_multiclass(y_ev, preds, y_proba=mat, classes=cls_arr)
    return out


# =============================================================================
# DATASET LOADERS (ALL 5 OFFICIAL DATASETS IN c:\EXP\26_TRANF\data\har)
# =============================================================================

def load_uci_har_gait():
    base = os.path.join(HAR_DATA_DIR, "uci_har", "UCI HAR Dataset")
    X561_list, W_list, y_list, s_list = [], [], [], []
    for split in ["train", "test"]:
        X561 = np.loadtxt(os.path.join(base, split, f"X_{split}.txt"))
        y_act = np.loadtxt(os.path.join(base, split, f"y_{split}.txt"), dtype=int)
        y_sub = np.loadtxt(os.path.join(base, split, f"subject_{split}.txt"), dtype=int)
        sig_dir = os.path.join(base, split, "Inertial Signals")
        sigs = []
        for pref in [
            "body_acc_x", "body_acc_y", "body_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z",
            "total_acc_x", "total_acc_y", "total_acc_z",
        ]:
            sigs.append(np.loadtxt(os.path.join(sig_dir, f"{pref}_{split}.txt")))
        W9 = np.stack(sigs, axis=2)  # (M, 128, 9)
        m1 = np.linalg.norm(W9[:, :, 0:3], axis=2, keepdims=True)
        m2 = np.linalg.norm(W9[:, :, 3:6], axis=2, keepdims=True)
        m3 = np.linalg.norm(W9[:, :, 6:9], axis=2, keepdims=True)
        W12 = np.concatenate([W9[:, :, 0:3], m1, W9[:, :, 3:6], m2, W9[:, :, 6:9], m3], axis=2)
        X561_list.append(X561)
        W_list.append(W12)
        y_list.append(y_act)
        s_list.append(y_sub)
    X561 = np.vstack(X561_list)
    W12 = np.vstack(W_list)
    y_act = np.concatenate(y_list)
    y_sub = np.concatenate(s_list)
    mask = np.isin(y_act, [1, 2, 3])  # Walking, Upstairs, Downstairs
    return X561[mask], W12[mask], y_act[mask], y_sub[mask]


def load_motionsense_gait(win_len=256):
    base = os.path.join(HAR_DATA_DIR, "motionsense", "motion-sense-master", "data", "A_DeviceMotion_data")
    act_map = {"wlk": 1, "ups": 2, "dws": 3, "jog": 4}
    W_all, a_all, s_all = [], [], []
    for fld in sorted(os.listdir(base)):
        pref = fld.split("_")[0]
        if pref not in act_map:
            continue
        act_id = act_map[pref]
        for sub_id in range(1, 25):
            fpath = os.path.join(base, fld, f"sub_{sub_id}.csv")
            if not os.path.exists(fpath):
                continue
            raw = np.genfromtxt(fpath, delimiter=",", skip_header=1, usecols=(7, 8, 9, 10, 11, 12))
            raw = raw[~np.isnan(raw).any(axis=1)]
            # Reorder to [userAcc_xyz, rotRate_xyz]
            ordered = raw[:, [3, 4, 5, 0, 1, 2]]
            for ini in range(0, len(ordered) - win_len + 1, win_len):
                W_all.append(ordered[ini : ini + win_len])
                a_all.append(act_id)
                s_all.append(sub_id)
    return _add_magnitudes(np.array(W_all, dtype=np.float64)), np.array(a_all, dtype=int), np.array(s_all, dtype=int)


def load_wisdm19_gait(device="phone", win_len=100):
    acc_dir = os.path.join(HAR_DATA_DIR, "wisdm19", "wisdm-dataset", "raw", device, "accel")
    gyro_dir = os.path.join(HAR_DATA_DIR, "wisdm19", "wisdm-dataset", "raw", device, "gyro")
    acc_files = sorted(glob.glob(os.path.join(acc_dir, f"data_*_accel_{device}.txt")))
    act_map = {"A": 1, "B": 2, "C": 3}  # Walking, Jogging, Stairs (Gil-Martin 2020 gait set)

    W_all, a_all, s_all = [], [], []
    for af in acc_files:
        sub_id = int(os.path.basename(af).split("_")[1])
        gf = os.path.join(gyro_dir, f"data_{sub_id}_gyro_{device}.txt")
        if not os.path.exists(gf):
            continue

        def parse_file(p):
            d = {}
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().rstrip(";").split(",")
                    if len(parts) == 6 and parts[1] in act_map:
                        try:
                            d.setdefault(parts[1], []).append([float(parts[3]), float(parts[4]), float(parts[5])])
                        except Exception:
                            pass
            return d

        da, dg = parse_file(af), parse_file(gf)
        for ak in sorted(act_map.keys()):
            if ak not in da or ak not in dg:
                continue
            a_arr = np.array(da[ak], dtype=np.float64)
            g_arr = np.array(dg[ak], dtype=np.float64)
            L = min(len(a_arr), len(g_arr))
            if L < win_len:
                continue
            comb = np.hstack([a_arr[:L], g_arr[:L]])
            for ini in range(0, L - win_len + 1, win_len):
                W_all.append(comb[ini : ini + win_len])
                a_all.append(act_map[ak])
                s_all.append(sub_id)
    return _add_magnitudes(np.array(W_all, dtype=np.float64)), np.array(a_all, dtype=int), np.array(s_all, dtype=int)


def load_har70_gait(win_len=256, max_per_subj=120):
    """UCI HAR70+ (18 older adults 70-95 yrs, 50 Hz, Back 3D Acc + Thigh 3D Acc, Walking label=1)."""
    csv_files = sorted(glob.glob(os.path.join(HAR_DATA_DIR, "har70", "**", "*.csv"), recursive=True))
    W_all, a_all, s_all = [], [], []
    for idx_s, fpath in enumerate(csv_files, 1):
        raw = np.genfromtxt(fpath, delimiter=",", skip_header=1, usecols=(1, 2, 3, 4, 5, 6, 7))
        raw = raw[~np.isnan(raw).any(axis=1)]
        data6 = raw[:, :6]
        lbls = raw[:, 6].astype(int)
        # Pure walking (1) and shuffling (3) non-overlapping 5.12s windows
        wins_s, acts_s = [], []
        for ini in range(0, len(lbls) - win_len + 1, win_len):
            seg_l = lbls[ini : ini + win_len]
            if seg_l[0] in (1, 3) and np.all(seg_l == seg_l[0]):
                wins_s.append(data6[ini : ini + win_len])
                acts_s.append(int(seg_l[0]))
        if len(wins_s) >= 5:
            if len(wins_s) > max_per_subj:
                sel = np.linspace(0, len(wins_s) - 1, max_per_subj, dtype=int)
                wins_s = [wins_s[i] for i in sel]
                acts_s = [acts_s[i] for i in sel]
            W_all.extend(wins_s)
            a_all.extend(acts_s)
            s_all.extend([idx_s] * len(wins_s))
    return _add_magnitudes(np.array(W_all, dtype=np.float64)), np.array(a_all, dtype=int), np.array(s_all, dtype=int)


def load_harth_gait(win_len=256, max_per_subj=120):
    """UCI HARTH (22 free-living adults, 50 Hz, Back 3D Acc + Thigh 3D Acc, Gait labels 1..5)."""
    csv_files = sorted(glob.glob(os.path.join(HAR_DATA_DIR, "harth", "**", "S*.csv"), recursive=True))
    W_all, a_all, s_all = [], [], []
    for idx_s, fpath in enumerate(csv_files, 1):
        rows = []
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            header = f.readline().strip().split(",")
            lbl_col = header.index("label") if "label" in header else 7
            for line in f:
                parts = line.strip().split(",")
                if len(parts) > lbl_col:
                    try:
                        rows.append([float(parts[c]) for c in range(1, 7)] + [float(parts[lbl_col])])
                    except Exception:
                        pass
        if not rows:
            continue
        raw = np.array(rows, dtype=np.float64)
        data6, lbls = raw[:, :6], raw[:, 6].astype(int)
        wins_s, acts_s = [], []
        for ini in range(0, len(lbls) - win_len + 1, win_len):
            seg_l = lbls[ini : ini + win_len]
            if seg_l[0] in (1, 2, 3, 4, 5) and np.all(seg_l == seg_l[0]):
                wins_s.append(data6[ini : ini + win_len])
                acts_s.append(int(seg_l[0]))
        if len(wins_s) >= 5:
            if len(wins_s) > max_per_subj:
                sel = np.linspace(0, len(wins_s) - 1, max_per_subj, dtype=int)
                wins_s = [wins_s[i] for i in sel]
                acts_s = [acts_s[i] for i in sel]
            W_all.extend(wins_s)
            a_all.extend(acts_s)
            s_all.extend([idx_s] * len(wins_s))
    return _add_magnitudes(np.array(W_all, dtype=np.float64)), np.array(a_all, dtype=int), np.array(s_all, dtype=int)


def print_scenario_summary(title: str, res: dict):
    print(f"\n>>> {title} (n={res['n_samples']} test windows, {res['n_subjects']} subjects)", flush=True)
    for k, lbl in [
        ("baseline", "1. Classical Baseline"),
        ("presignal", "2. Pure Pre-Signal   "),
        ("early_fusion", "3. Early Fusion      "),
        ("late_fusion", "4. Late Fusion (50/50)"),
    ]:
        r = res[k]
        print(
            f"    {lbl} | Acc = {r['accuracy_str']}% | F1 = {r['macro_f1_str']}% | "
            f"EER = {r['eer_str']}% | AUC = {r['auc']:.2f}%",
            flush=True,
        )


def main():
    t_start = time.perf_counter()
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    all_results = {}

    print("=== STUDY 2: GAIT BIOMETRICS ACROSS ALL 5 DATASETS (ZERO-LEAKAGE) ===", flush=True)

    # 1. UCI HAR (30 subjects, 50 Hz)
    print("\n[1/5] Loading UCI HAR (30 subjects, 50 Hz)...", flush=True)
    X561, W_uci, a_uci, s_uci = load_uci_har_gait()
    Xp_uci = extract_presignal_dataset(W_uci, fs=50.0, tag="uci_har_gait", n_workers=n_workers)
    # 1A: Walking Only (vs Official 561)
    m_w = a_uci == 1
    folds_w = make_contiguous_block_folds(s_uci[m_w], a_uci[m_w], n_folds=5, purge_gap=2)
    res_uci_w = evaluate_gait_svm(X561[m_w], Xp_uci[m_w], s_uci[m_w], folds_w)
    print_scenario_summary("UCI HAR — Walking Only (vs. Official 561)", res_uci_w)
    all_results["uci_har_walking"] = res_uci_w
    # 1B: Multi-Gait (Walk + Upstairs + Downstairs)
    folds_m = make_contiguous_block_folds(s_uci, a_uci, n_folds=5, purge_gap=2)
    res_uci_m = evaluate_gait_svm(X561, Xp_uci, s_uci, folds_m)
    print_scenario_summary("UCI HAR — Multi-Gait (vs. Official 561 & San-Segundo 2017)", res_uci_m)
    all_results["uci_har_multigait"] = res_uci_m

    # 2. MotionSense (24 subjects, 50 Hz)
    print("\n[2/5] Loading MotionSense (24 subjects, 50 Hz)...", flush=True)
    W_ms, a_ms, s_ms = load_motionsense_gait(win_len=256)
    Xb_ms = extract_classical_gait_baseline(W_ms, fs=50.0)
    Xp_ms = extract_presignal_dataset(W_ms, fs=50.0, tag="motionsense_gait", n_workers=n_workers)
    m_w = a_ms == 1
    res_ms_w = evaluate_gait_svm(Xb_ms[m_w], Xp_ms[m_w], s_ms[m_w], make_contiguous_block_folds(s_ms[m_w], a_ms[m_w], 5, 0))
    print_scenario_summary("MotionSense — Walking Only", res_ms_w)
    all_results["motionsense_walking"] = res_ms_w
    res_ms_m = evaluate_gait_svm(Xb_ms, Xp_ms, s_ms, make_contiguous_block_folds(s_ms, a_ms, 5, 0))
    print_scenario_summary("MotionSense — Multi-Gait (Walk+Up+Down+Jog)", res_ms_m)
    all_results["motionsense_multigait"] = res_ms_m

    # 3. WISDM-19 Phone & Watch (51 subjects, 20 Hz)
    for dev in ["phone", "watch"]:
        print(f"\n[3/5] Loading WISDM-19 {dev.upper()} (51 subjects, 20 Hz)...", flush=True)
        W_wi, a_wi, s_wi = load_wisdm19_gait(device=dev, win_len=100)
        Xb_wi = extract_classical_gait_baseline(W_wi, fs=20.0)
        Xp_wi = extract_presignal_dataset(W_wi, fs=20.0, tag=f"wisdm19_{dev}_gait", n_workers=n_workers)
        res_wi = evaluate_gait_svm(Xb_wi, Xp_wi, s_wi, make_contiguous_block_folds(s_wi, a_wi, 5, 0))
        print_scenario_summary(f"WISDM-19 {dev.upper()} — Multi-Gait (vs. Gil-Martin 2020)", res_wi)
        all_results[f"wisdm19_{dev}_multigait"] = res_wi

    # 4. UCI HAR70+ (18 older adults 70-95 yrs, 50 Hz)
    print("\n[4/5] Loading UCI HAR70+ (18 older adults 70-95 yrs, 50 Hz)...", flush=True)
    W_h70, a_h70, s_h70 = load_har70_gait(win_len=256)
    Xb_h70 = extract_classical_gait_baseline(W_h70, fs=50.0)
    Xp_h70 = extract_presignal_dataset(W_h70, fs=50.0, tag="har70_gait", n_workers=n_workers)
    res_h70 = evaluate_gait_svm(Xb_h70, Xp_h70, s_h70, make_contiguous_block_folds(s_h70, a_h70, 5, 0))
    print_scenario_summary("UCI HAR70+ — Elderly Gait (18 subjects, 70-95 yrs)", res_h70)
    all_results["har70_gait"] = res_h70

    # 5. UCI HARTH (22 free-living adults, 50 Hz)
    print("\n[5/5] Loading UCI HARTH (22 free-living adults, 50 Hz)...", flush=True)
    W_hth, a_hth, s_hth = load_harth_gait(win_len=256)
    Xb_hth = extract_classical_gait_baseline(W_hth, fs=50.0)
    Xp_hth = extract_presignal_dataset(W_hth, fs=50.0, tag="harth_gait", n_workers=n_workers)
    res_hth = evaluate_gait_svm(Xb_hth, Xp_hth, s_hth, make_contiguous_block_folds(s_hth, a_hth, 5, 0))
    print_scenario_summary("UCI HARTH — Free-Living Gait (22 subjects)", res_hth)
    all_results["harth_gait"] = res_hth

    out_json = os.path.join(RESULTS_DIR, "02_gait_biometrics_5datasets_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[SAVED] Complete Study 2 results in {time.perf_counter()-t_start:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
