"""
Study 2: Pure Pre-Signal Gait Biometrics vs. Published SOTA (5 Datasets).

Strict Zero-Leakage & File/Segment-Level Parameter Optimization Protocol:
  - Parameters (gamma*, alpha*, beta*) are NEVER optimized on short 2.5s windows.
  - Instead, they are blindly optimized ONCE per independent recording file or
    contiguous temporal evaluation block (never crossing train/test boundaries),
    then held fixed across all windows within that recording/block.
  - Pure Pre-Signal representation ONLY (no classical handcrafted baseline).
  - In-fold StandardScaler + SelectKBest(f_classif) fit strictly on training fold.
  - Direct comparison against published SOTA:
      * WISDM-19 (51 subj, 20 Hz, 10s windows, 10-fold contiguous block CV):
          Walking, Jogging, Stairs x {Phone, Watch, All (Phone+Watch)}
          vs. Weiss et al. (2019, RF) & Gil-Martin et al. (2020/2022, d-vector CNN).
      * UCI HAR (30 subj, 50 Hz, 5-fold contiguous block CV with purge_gap=2):
          Walking & Multi-Gait vs. San-Segundo et al. (2017, i-vectors: 82.30% / 6.10% EER).
      * MotionSense (24 subj, 50 Hz, 5.12s windows, file-level optimization per CSV trial).
      * UCI HAR70+ (18 older adults 70-95 yrs, 50 Hz, 5.12s windows, Back+Thigh Acc).
      * UCI HARTH (22 free-living adults, 50 Hz, 5.12s windows, Back+Thigh Acc).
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
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from presignal import (
    GAIT_CONFIG,
    evaluate_multiclass,
    extract_multichannel_features,
    optimize_presignal_params,
)

HAR_DATA_DIR = r"c:\EXP\26_TRANF\data\har"
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# Published SOTA references (Manuel Gil-Martin PhD Thesis 2022, Tables 22-23;
# Weiss et al. 2019; San-Segundo et al. 2017)
PUBLISHED_SOTA = {
    "wisdm19_walking_phone": {
        "weiss_2019": {"acc": 96.8, "eer": 9.3},
        "gil_martin_2020": {"acc": 99.35, "acc_ci": 0.52, "eer": 1.65, "eer_ci": 0.24},
    },
    "wisdm19_walking_watch": {
        "weiss_2019": {"acc": 78.9, "eer": 16.1},
        "gil_martin_2020": {"acc": 96.73, "acc_ci": 1.15, "eer": 2.31, "eer_ci": 0.28},
    },
    "wisdm19_walking_all": {
        "weiss_2019": {"acc": 97.4, "eer": 7.9},
        "gil_martin_2020": {"acc": 99.78, "acc_ci": 0.30, "eer": 0.88, "eer_ci": 0.17},
    },
    "wisdm19_jogging_phone": {
        "weiss_2019": {"acc": 96.0, "eer": 10.3},
        "gil_martin_2020": {"acc": 99.32, "acc_ci": 0.53, "eer": 1.05, "eer_ci": 0.20},
    },
    "wisdm19_jogging_watch": {
        "weiss_2019": {"acc": 82.1, "eer": 15.1},
        "gil_martin_2020": {"acc": 99.09, "acc_ci": 0.61, "eer": 1.37, "eer_ci": 0.22},
    },
    "wisdm19_jogging_all": {
        "weiss_2019": {"acc": 98.0, "eer": 9.8},
        "gil_martin_2020": {"acc": 99.66, "acc_ci": 0.38, "eer": 0.98, "eer_ci": 0.19},
    },
    "wisdm19_stairs_phone": {
        "weiss_2019": {"acc": 92.7, "eer": 11.8},
        "gil_martin_2020": {"acc": 97.56, "acc_ci": 1.00, "eer": 2.92, "eer_ci": 0.31},
    },
    "wisdm19_stairs_watch": {
        "weiss_2019": {"acc": 58.7, "eer": 21.6},
        "gil_martin_2020": {"acc": 88.44, "acc_ci": 2.07, "eer": 4.09, "eer_ci": 0.37},
    },
    "wisdm19_stairs_all": {
        "weiss_2019": {"acc": 95.1, "eer": 13.5},
        "gil_martin_2020": {"acc": 99.56, "acc_ci": 0.43, "eer": 1.36, "eer_ci": 0.21},
    },
    "uci_har_multigait": {
        "san_segundo_2017": {"acc": 82.30, "eer": 6.10},
    },
}


def _add_magnitudes(W_6ch: np.ndarray) -> np.ndarray:
    """From (M, N, 6) [S1_xyz, S2_xyz] build (M, N, 8) [S1_xyz, ||S1||, S2_xyz, ||S2||]."""
    m1 = np.linalg.norm(W_6ch[:, :, 0:3], axis=2, keepdims=True)
    m2 = np.linalg.norm(W_6ch[:, :, 3:6], axis=2, keepdims=True)
    return np.concatenate([W_6ch[:, :, 0:3], m1, W_6ch[:, :, 3:6], m2], axis=2)


def _gait_pairs(n_c: int):
    pairs = [(0, 1), (0, 2), (1, 2), (4, 5), (4, 6), (5, 6), (3, 7), (0, 4), (1, 5), (2, 6)]
    if n_c >= 12:
        pairs += [(8, 9), (8, 10), (9, 10), (3, 11), (7, 11)]
    return [(i, j) for i, j in pairs if i < n_c and j < n_c]


def _process_recording_block(args):
    """
    Worker: given one independent recording/block of shape (B_wins, N, C),
    1) Reconstruct the continuous recording/block signal per channel (removing overlap if step_samples < N),
    2) Blindly optimize (gamma*, alpha*, beta*) ONCE per channel on that full recording/block,
    3) Extract unified 3-level Pre-Signal features for each window using those fixed block parameters.
    """
    block_idx, W_blk, fs, step_samples = args
    cfg = replace(GAIT_CONFIG, fs=float(fs))
    B, N, C = W_blk.shape
    pairs = _gait_pairs(C)

    # Reconstruct continuous 1D signal per channel for blind file/block-level optimization
    if B == 1:
        cont = W_blk[0]
    elif step_samples >= N:
        cont = W_blk.reshape(-1, C)
    else:
        # Take non-overlapping step_samples from each window + tail of last window
        parts = [W_blk[i, :step_samples, :] for i in range(B - 1)]
        parts.append(W_blk[-1])
        cont = np.vstack(parts)

    # Cap optimization signal to 6000 samples (~2 min at 50 Hz) for uniform speed
    if cont.shape[0] > 6000:
        cont = cont[:6000]

    fixed_params_list = []
    for c in range(C):
        _, _, params = optimize_presignal_params(
            cont[:, c],
            gamma_bounds=cfg.gamma_bounds,
            alpha_bounds=cfg.alpha_bounds,
            beta_bounds=cfg.beta_bounds,
            eps_rel=cfg.eps_rel,
            eps_floor=cfg.eps_floor,
            refine=True,
        )
        fixed_params_list.append(params)

    rows = []
    for i in range(B):
        channels = [W_blk[i, :, c] for c in range(C)]
        feats = extract_multichannel_features(
            channels, cfg, pairs=pairs, refine_opt=False, fixed_params_list=fixed_params_list
        )
        rows.append(feats.astype(np.float32))

    return block_idx, np.vstack(rows)


def extract_presignal_filelevel(
    W: np.ndarray,
    block_ids: np.ndarray,
    fs: float,
    tag: str,
    step_samples: int = None,
    n_workers: int = 8,
) -> np.ndarray:
    """
    Extract file/block-level optimized Pre-Signal features for all windows in W.
    Each unique block_id is optimized independently (zero cross-block leakage).
    """
    cache = os.path.join(RESULTS_DIR, f"gait_filelevel_presig_{tag}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        if d["X_pre"].shape[0] == W.shape[0]:
            print(f"  [CACHE] Loaded {tag} file-level Pre-Signal ({d['X_pre'].shape})", flush=True)
            return d["X_pre"]

    M, N, C = W.shape
    if step_samples is None:
        step_samples = N

    unique_blocks = np.unique(block_ids)
    n_blocks = len(unique_blocks)
    block_indices = [np.where(block_ids == b)[0] for b in unique_blocks]
    items = [(i, W[idxs], fs, step_samples) for i, idxs in enumerate(block_indices)]

    t0 = time.perf_counter()
    print(
        f"  [EXTRACT] {tag}: {M} windows across {n_blocks} independent blocks (fs={fs} Hz) on {n_workers} workers...",
        flush=True,
    )

    X_pre = None
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for b_i, mat in ex.map(_process_recording_block, items, chunksize=4):
            if X_pre is None:
                X_pre = np.empty((M, mat.shape[1]), dtype=np.float32)
            X_pre[block_indices[b_i]] = mat
            done += 1
            if done % max(1, n_blocks // 5) == 0 or done == n_blocks:
                dt = time.perf_counter() - t0
                rate = done / max(dt, 1e-6)
                eta = (n_blocks - done) / max(rate, 1e-6)
                print(
                    f"    [{tag}] {done}/{n_blocks} blocks ({100.0 * done / n_blocks:.1f}%) | "
                    f"{rate:.1f} blk/s | ETA {eta:.0f}s",
                    flush=True,
                )

    np.savez_compressed(cache, X_pre=X_pre)
    print(f"  [OK] {tag} extracted in {time.perf_counter() - t0:.1f}s -> {X_pre.shape}", flush=True)
    return X_pre


def assign_contiguous_fold_blocks(y_subj: np.ndarray, y_act: np.ndarray, n_folds: int = 5):
    """
    Assign each window to a contiguous temporal fold (0..n_folds-1) per (subject, activity),
    and return both fold_id and a unique independent block_id per (subject, activity, fold)
    so that file/block-level optimization NEVER crosses train/test boundaries.
    """
    N = len(y_subj)
    fold_id = np.full(N, -1, dtype=int)
    block_id = np.full(N, -1, dtype=int)
    cur_blk = 0
    for s in np.unique(y_subj):
        for a in np.unique(y_act):
            idx = np.where((y_subj == s) & (y_act == a))[0]
            if len(idx) < n_folds:
                continue
            blocks = np.array_split(idx, n_folds)
            for f_i, blk in enumerate(blocks):
                fold_id[blk] = f_i
                block_id[blk] = cur_blk
                cur_blk += 1
    return fold_id, block_id


def folds_from_fold_ids(fold_id: np.ndarray, y_subj: np.ndarray, n_folds: int, purge_gap: int = 0):
    N = len(fold_id)
    folds = []
    for f_i in range(n_folds):
        te_mask = fold_id == f_i
        tr_mask = (fold_id != f_i) & (fold_id >= 0)
        if purge_gap > 0:
            for ti in np.where(te_mask)[0]:
                for off in range(-purge_gap, purge_gap + 1):
                    nb = ti + off
                    if 0 <= nb < N and not te_mask[nb] and y_subj[nb] == y_subj[ti]:
                        tr_mask[nb] = False
        tr_idx = np.where(tr_mask)[0]
        te_idx = np.where(te_mask)[0]
        if len(tr_idx) > 0 and len(te_idx) > 0:
            folds.append((tr_idx, te_idx))
    return folds


def evaluate_pure_presignal_svm(X_pre: np.ndarray, y_subj: np.ndarray, folds, C: float = 10.0, k_max: int = 400):
    """Strict zero-leakage Pure Pre-Signal RBF-SVM evaluation."""
    classes = np.unique(y_subj)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
    n_cls = len(classes)

    N = len(y_idx)
    eval_mask = np.zeros(N, dtype=bool)
    dec_pre = np.zeros((N, n_cls), dtype=np.float64)

    for tr, te in folds:
        eval_mask[te] = True
        k_sel = min(k_max, X_pre.shape[1])
        sel = SelectKBest(f_classif, k=k_sel)
        Xp_tr_sel = sel.fit_transform(X_pre[tr], y_idx[tr])
        Xp_te_sel = sel.transform(X_pre[te])

        sp = StandardScaler()
        Xp_tr = sp.fit_transform(Xp_tr_sel)
        Xp_te = sp.transform(Xp_te_sel)

        clf = SVC(C=C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
        clf.fit(Xp_tr, y_idx[tr])
        dp = clf.decision_function(Xp_te)
        dp = (dp - np.mean(dp)) / (np.std(dp) + 1e-8)
        dec_pre[te] = dp

    y_ev = y_idx[eval_mask]
    mat = dec_pre[eval_mask]
    preds = np.argmax(mat, axis=1)
    res = evaluate_multiclass(y_ev, preds, y_proba=mat, classes=np.arange(n_cls))
    res["n_samples"] = int(len(y_ev))
    res["n_subjects"] = int(n_cls)
    return res


def evaluate_wisdm_all_late_fusion(
    X_phone: np.ndarray,
    y_phone: np.ndarray,
    folds_phone,
    X_watch: np.ndarray,
    y_watch: np.ndarray,
    folds_watch,
    C: float = 10.0,
):
    """
    Evaluate WISDM-19 'All (Phone + Watch)' on paired 10-second windows per (subject, activity)
    using concatenated Pure Pre-Signal features (Phone + Watch) with zero-leakage 10-fold CV.
    """
    # Pair windows per subject (aligned chronologically within each 3-min recording)
    Xp_list, Xw_list, y_list, f_list = [], [], [], []
    common_subjs = sorted(set(np.unique(y_phone)) & set(np.unique(y_watch)))
    for s in common_subjs:
        ip = np.where(y_phone == s)[0]
        iw = np.where(y_watch == s)[0]
        L = min(len(ip), len(iw))
        if L < 10:
            continue
        Xp_list.append(X_phone[ip[:L]])
        Xw_list.append(X_watch[iw[:L]])
        y_list.append(np.full(L, s, dtype=int))
        blocks = np.array_split(np.arange(L), 10)
        f_sub = np.zeros(L, dtype=int)
        for fi, blk in enumerate(blocks):
            f_sub[blk] = fi
        f_list.append(f_sub)

    X_all = np.hstack([np.vstack(Xp_list), np.vstack(Xw_list)])
    y_all = np.concatenate(y_list)
    f_all = np.concatenate(f_list)
    folds_all = folds_from_fold_ids(f_all, y_all, n_folds=10, purge_gap=0)
    return evaluate_pure_presignal_svm(X_all, y_all, folds_all, C=C, k_max=600)


# =============================================================================
# DATASET LOADERS
# =============================================================================

def load_wisdm19_10s(device="phone", win_len=200):
    """Load WISDM-19 (51 subjects, 20 Hz) in non-overlapping 10-second windows (200 samples)."""
    acc_dir = os.path.join(HAR_DATA_DIR, "wisdm19", "wisdm-dataset", "raw", device, "accel")
    gyro_dir = os.path.join(HAR_DATA_DIR, "wisdm19", "wisdm-dataset", "raw", device, "gyro")
    acc_files = sorted(glob.glob(os.path.join(acc_dir, f"data_*_accel_{device}.txt")))
    act_map = {"A": 1, "B": 2, "C": 3}  # Walking, Jogging, Stairs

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
                            d.setdefault(parts[1], []).append(
                                [float(parts[3]), float(parts[4]), float(parts[5])]
                            )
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
    return (
        _add_magnitudes(np.array(W_all, dtype=np.float64)),
        np.array(a_all, dtype=int),
        np.array(s_all, dtype=int),
    )


def load_uci_har_gait():
    base = os.path.join(HAR_DATA_DIR, "uci_har", "UCI HAR Dataset")
    W_list, y_list, s_list = [], [], []
    for split in ["train", "test"]:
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
        W9 = np.stack(sigs, axis=2)
        m1 = np.linalg.norm(W9[:, :, 0:3], axis=2, keepdims=True)
        m2 = np.linalg.norm(W9[:, :, 3:6], axis=2, keepdims=True)
        m3 = np.linalg.norm(W9[:, :, 6:9], axis=2, keepdims=True)
        W12 = np.concatenate([W9[:, :, 0:3], m1, W9[:, :, 3:6], m2, W9[:, :, 6:9], m3], axis=2)
        W_list.append(W12)
        y_list.append(y_act)
        s_list.append(y_sub)
    W12 = np.vstack(W_list)
    y_act = np.concatenate(y_list)
    y_sub = np.concatenate(s_list)
    mask = np.isin(y_act, [1, 2, 3])
    return W12[mask], y_act[mask], y_sub[mask]


def load_motionsense_gait(win_len=256):
    base = os.path.join(HAR_DATA_DIR, "motionsense", "motion-sense-master", "data", "A_DeviceMotion_data")
    act_map = {"wlk": 1, "ups": 2, "dws": 3, "jog": 4}
    W_all, a_all, s_all, file_ids = [], [], [], []
    cur_fid = 0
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
            ordered = raw[:, [3, 4, 5, 0, 1, 2]]
            added = 0
            for ini in range(0, len(ordered) - win_len + 1, win_len):
                W_all.append(ordered[ini : ini + win_len])
                a_all.append(act_id)
                s_all.append(sub_id)
                file_ids.append(cur_fid)
                added += 1
            if added > 0:
                cur_fid += 1
    return (
        _add_magnitudes(np.array(W_all, dtype=np.float64)),
        np.array(a_all, dtype=int),
        np.array(s_all, dtype=int),
        np.array(file_ids, dtype=int),
    )


def load_har70_gait(win_len=256, max_per_subj=120):
    csv_files = sorted(glob.glob(os.path.join(HAR_DATA_DIR, "har70", "**", "*.csv"), recursive=True))
    W_all, a_all, s_all = [], [], []
    for idx_s, fpath in enumerate(csv_files, 1):
        raw = np.genfromtxt(fpath, delimiter=",", skip_header=1, usecols=(1, 2, 3, 4, 5, 6, 7))
        raw = raw[~np.isnan(raw).any(axis=1)]
        data6, lbls = raw[:, :6], raw[:, 6].astype(int)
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
    return (
        _add_magnitudes(np.array(W_all, dtype=np.float64)),
        np.array(a_all, dtype=int),
        np.array(s_all, dtype=int),
    )


def load_harth_gait(win_len=256, max_per_subj=120):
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
    return (
        _add_magnitudes(np.array(W_all, dtype=np.float64)),
        np.array(a_all, dtype=int),
        np.array(s_all, dtype=int),
    )


def print_row(label: str, r: dict, sota_key: str = None):
    sota_str = ""
    if sota_key and sota_key in PUBLISHED_SOTA:
        parts = []
        for ref, vals in PUBLISHED_SOTA[sota_key].items():
            parts.append(f"{ref}: Acc={vals['acc']:.2f}%, EER={vals['eer']:.2f}%")
        sota_str = "  ||  SOTA: " + " | ".join(parts)
    print(
        f"  {label:<32} | n={r['n_samples']:4d} ({r['n_subjects']:2d} subj) | "
        f"Acc = {r['accuracy_str']}% | F1 = {r['macro_f1_str']}% | "
        f"EER = {r['eer_str']}% | AUC = {r['auc']:.2f}%{sota_str}",
        flush=True,
    )


def main():
    t0 = time.perf_counter()
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    results = {"published_sota": PUBLISHED_SOTA, "pure_presignal": {}}

    print("=== STUDY 2: PURE PRE-SIGNAL (FILE/BLOCK-LEVEL OPT) vs. PUBLISHED SOTA ===", flush=True)

    # -------------------------------------------------------------------------
    # 1. WISDM-19 (51 subjects, 20 Hz, 10s windows, 10-fold CV per activity)
    # -------------------------------------------------------------------------
    print("\n[1/5] WISDM-19 (51 subjects, 20 Hz, 10-second windows, 10-fold CV)...", flush=True)
    wisdm_data = {}
    for dev in ["phone", "watch"]:
        W_w, a_w, s_w = load_wisdm19_10s(device=dev, win_len=200)
        f_w, b_w = assign_contiguous_fold_blocks(s_w, a_w, n_folds=10)
        valid = b_w >= 0
        W_w, a_w, s_w, f_w, b_w = W_w[valid], a_w[valid], s_w[valid], f_w[valid], b_w[valid]
        X_w = extract_presignal_filelevel(W_w, b_w, fs=20.0, tag=f"wisdm19_10s_{dev}", n_workers=n_workers)
        wisdm_data[dev] = (X_w, a_w, s_w, f_w)

    act_names = {1: "walking", 2: "jogging", 3: "stairs"}
    for act_id, aname in act_names.items():
        for dev in ["phone", "watch"]:
            X_w, a_w, s_w, f_w = wisdm_data[dev]
            m = a_w == act_id
            folds = folds_from_fold_ids(f_w[m], s_w[m], n_folds=10, purge_gap=0)
            res = evaluate_pure_presignal_svm(X_w[m], s_w[m], folds, C=10.0)
            key = f"wisdm19_{aname}_{dev}"
            results["pure_presignal"][key] = res
            print_row(f"WISDM-19 {aname.title()} ({dev.title()})", res, sota_key=key)

        # All (Phone + Watch)
        Xp, ap, sp, fp = wisdm_data["phone"]
        Xw, aw, sw, fw = wisdm_data["watch"]
        mp, mw = (ap == act_id), (aw == act_id)
        res_all = evaluate_wisdm_all_late_fusion(
            Xp[mp], sp[mp], None, Xw[mw], sw[mw], None, C=10.0
        )
        key_all = f"wisdm19_{aname}_all"
        results["pure_presignal"][key_all] = res_all
        print_row(f"WISDM-19 {aname.title()} (All)", res_all, sota_key=key_all)

    # Multi-Gait summary on WISDM-19 (10s windows, 10-fold CV)
    for dev in ["phone", "watch"]:
        X_w, a_w, s_w, f_w = wisdm_data[dev]
        folds = folds_from_fold_ids(f_w, s_w, n_folds=10, purge_gap=0)
        res_mg = evaluate_pure_presignal_svm(X_w, s_w, folds, C=10.0)
        key = f"wisdm19_multigait_{dev}"
        results["pure_presignal"][key] = res_mg
        print_row(f"WISDM-19 Multi-Gait ({dev.title()})", res_mg)

    # -------------------------------------------------------------------------
    # 2. UCI HAR (30 subjects, 50 Hz, 2.56s windows, file/block-level opt)
    # -------------------------------------------------------------------------
    print("\n[2/5] UCI HAR (30 subjects, 50 Hz, block-level opt, purge_gap=2)...", flush=True)
    W_u, a_u, s_u = load_uci_har_gait()
    f_u, b_u = assign_contiguous_fold_blocks(s_u, a_u, n_folds=5)
    valid = b_u >= 0
    W_u, a_u, s_u, f_u, b_u = W_u[valid], a_u[valid], s_u[valid], f_u[valid], b_u[valid]
    # UCI HAR windows have 50% overlap -> step_samples = 64
    X_u = extract_presignal_filelevel(W_u, b_u, fs=50.0, tag="uci_har_blk", step_samples=64, n_workers=n_workers)

    mw = a_u == 1
    res_uw = evaluate_pure_presignal_svm(X_u[mw], s_u[mw], folds_from_fold_ids(f_u[mw], s_u[mw], 5, purge_gap=2))
    results["pure_presignal"]["uci_har_walking"] = res_uw
    print_row("UCI HAR Walking Only", res_uw)

    res_um = evaluate_pure_presignal_svm(X_u, s_u, folds_from_fold_ids(f_u, s_u, 5, purge_gap=2))
    results["pure_presignal"]["uci_har_multigait"] = res_um
    print_row("UCI HAR Multi-Gait", res_um, sota_key="uci_har_multigait")

    # -------------------------------------------------------------------------
    # 3. MotionSense (24 subjects, 50 Hz, 5.12s windows, block-level opt)
    # -------------------------------------------------------------------------
    print("\n[3/5] MotionSense (24 subjects, 50 Hz, 5.12s windows)...", flush=True)
    W_m, a_m, s_m, _ = load_motionsense_gait(win_len=256)
    f_m, b_m = assign_contiguous_fold_blocks(s_m, a_m, n_folds=5)
    valid = b_m >= 0
    W_m, a_m, s_m, f_m, b_m = W_m[valid], a_m[valid], s_m[valid], f_m[valid], b_m[valid]
    X_m = extract_presignal_filelevel(W_m, b_m, fs=50.0, tag="motionsense_blk", n_workers=n_workers)

    mw = a_m == 1
    res_mw = evaluate_pure_presignal_svm(X_m[mw], s_m[mw], folds_from_fold_ids(f_m[mw], s_m[mw], 5, purge_gap=0))
    results["pure_presignal"]["motionsense_walking"] = res_mw
    print_row("MotionSense Walking Only", res_mw)

    res_mm = evaluate_pure_presignal_svm(X_m, s_m, folds_from_fold_ids(f_m, s_m, 5, purge_gap=0))
    results["pure_presignal"]["motionsense_multigait"] = res_mm
    print_row("MotionSense Multi-Gait", res_mm)

    # -------------------------------------------------------------------------
    # 4. UCI HAR70+ (18 older adults 70-95 yrs, 50 Hz, 5.12s windows)
    # -------------------------------------------------------------------------
    print("\n[4/5] UCI HAR70+ (18 older adults 70-95 yrs, 50 Hz, 5.12s windows)...", flush=True)
    W_70, a_70, s_70 = load_har70_gait(win_len=256)
    f_70, b_70 = assign_contiguous_fold_blocks(s_70, a_70, n_folds=5)
    valid = b_70 >= 0
    W_70, a_70, s_70, f_70, b_70 = W_70[valid], a_70[valid], s_70[valid], f_70[valid], b_70[valid]
    X_70 = extract_presignal_filelevel(W_70, b_70, fs=50.0, tag="har70_blk", n_workers=n_workers)
    res_70 = evaluate_pure_presignal_svm(X_70, s_70, folds_from_fold_ids(f_70, s_70, 5, purge_gap=0))
    results["pure_presignal"]["har70_gait"] = res_70
    print_row("UCI HAR70+ (18 elderly)", res_70)

    # -------------------------------------------------------------------------
    # 5. UCI HARTH (22 free-living adults, 50 Hz, 5.12s windows)
    # -------------------------------------------------------------------------
    print("\n[5/5] UCI HARTH (22 free-living adults, 50 Hz, 5.12s windows)...", flush=True)
    W_h, a_h, s_h = load_harth_gait(win_len=256)
    f_h, b_h = assign_contiguous_fold_blocks(s_h, a_h, n_folds=5)
    valid = b_h >= 0
    W_h, a_h, s_h, f_h, b_h = W_h[valid], a_h[valid], s_h[valid], f_h[valid], b_h[valid]
    X_h = extract_presignal_filelevel(W_h, b_h, fs=50.0, tag="harth_blk", n_workers=n_workers)
    res_h = evaluate_pure_presignal_svm(X_h, s_h, folds_from_fold_ids(f_h, s_h, 5, purge_gap=0))
    results["pure_presignal"]["harth_gait"] = res_h
    print_row("UCI HARTH (22 free-living)", res_h)

    out_json = os.path.join(RESULTS_DIR, "02_gait_filelevel_sota_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] File-level Study 2 results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
