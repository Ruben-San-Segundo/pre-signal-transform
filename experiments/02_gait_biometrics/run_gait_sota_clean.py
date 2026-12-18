"""
Study 2: Pure Pre-Signal Gait Biometrics vs. Published SOTA (5 Datasets).

Methodological Design (Zero Leakage, Coherent Fixed Fractional-Order Family):
  - Evaluates ONLY the Pure Pre-Signal 3-level representation (no classical baseline).
  - Uses the coherent multi-scale fractional Pre-Signal family
    (gamma, alpha) in {(0.70, 0.0), (0.85, 0.4), (0.85, 0.8), (0.80, -0.4)} with beta = 0,
    preserving exact phase and feature-space consistency between train and test.
  - Level 1: Basal state + 4 fractional orders (energy, skew, kurt, crest, top-10% conc) + MGD.
  - Level 2: K-segment micro-window singularity silhouettes with thermal-noise gating
             (phys_scale) + Zero-Phase FFT log-magnitude mean and variability.
  - Level 3: Inter-impact PLV & phase symmetry + Bilateral Step (odd, tau1) vs. Stride
             (even, tau2) autocorrelation on fixed whitened Pre-Signal (gamma=0.80) + 8 DCT
             + Cross-Channel PHAT coupling.
  - Strict Zero Leakage:
      * Contiguous temporal block CV per (subject, activity) (never random shuffle).
      * Thermal-noise calibration (InertialCalibration), SelectKBest(f_classif),
        StandardScaler, and RBF-SVM fit STRICTLY on each training fold.
  - All metrics reported with 95% Wald confidence intervals: +/- 1.96 * sqrt(p*(100-p)/n).

License: Apache 2.0
"""

import glob
import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from presignal import (
    evaluate_multiclass,
    extract_presignal_inertial_batch,
    fit_inertial_calibration,
)

HAR_DATA_DIR = r"c:\EXP\26_TRANF\data\har"
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# Exact Published SOTA references (Manuel Gil-Martin PhD Thesis 2022, Tables 22-23;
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


def make_contiguous_block_folds(y_subj: np.ndarray, y_act: np.ndarray, n_folds: int = 5, purge_gap: int = 0):
    """Contiguous temporal block CV per (subject, activity) with optional purge gap."""
    N = len(y_subj)
    fold_id = np.full(N, -1, dtype=int)
    for s in np.unique(y_subj):
        for a in np.unique(y_act[y_subj == s]):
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


def evaluate_pure_presignal_cv(
    W_raw: np.ndarray,
    y_subj: np.ndarray,
    folds,
    fs: float,
    C: float = 5.0,
    k_max: int = 320,
):
    """
    Strict zero-leakage CV: thermal-noise calibration, feature extraction,
    ANOVA feature selection, StandardScaler, and RBF-SVM all fit strictly on train.
    """
    classes = np.unique(y_subj)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
    n_cls = len(classes)

    N = len(y_idx)
    eval_mask = np.zeros(N, dtype=bool)
    dec_pre = np.zeros((N, n_cls), dtype=np.float64)

    for tr, te in folds:
        eval_mask[te] = True
        cal = fit_inertial_calibration(W_raw[tr], fs=fs)
        X_tr = extract_presignal_inertial_batch(W_raw[tr], fs=fs, calibration=cal)
        X_te = extract_presignal_inertial_batch(W_raw[te], fs=fs, calibration=cal)

        k_sel = min(k_max, X_tr.shape[1])
        sel = SelectKBest(f_classif, k=k_sel)
        X_tr_s = sel.fit_transform(X_tr, y_idx[tr])
        X_te_s = sel.transform(X_te)

        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_s)
        X_te_s = sc.transform(X_te_s)

        clf = SVC(C=C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
        clf.fit(X_tr_s, y_idx[tr])
        dp = clf.decision_function(X_te_s)
        dec_pre[te] = dp / (np.std(dp) + 1e-8)

    y_ev = y_idx[eval_mask]
    mat = dec_pre[eval_mask]
    preds = np.argmax(mat, axis=1)
    res = evaluate_multiclass(y_ev, preds, y_proba=mat, classes=np.arange(n_cls))
    res["n_samples"] = int(len(y_ev))
    res["n_subjects"] = int(n_cls)
    return res


def evaluate_wisdm_all_cv(W_phone, y_phone, W_watch, y_watch, fs=20.0, C=5.0, k_max=500):
    """Evaluate WISDM-19 'All (Phone + Watch)' on chronologically paired 10s windows (10-fold CV)."""
    Wp_l, Ww_l, y_l, a_l = [], [], [], []
    common = sorted(set(np.unique(y_phone)) & set(np.unique(y_watch)))
    for s in common:
        ip = np.where(y_phone == s)[0]
        iw = np.where(y_watch == s)[0]
        L = min(len(ip), len(iw))
        if L < 10:
            continue
        Wp_l.append(W_phone[ip[:L]])
        Ww_l.append(W_watch[iw[:L]])
        y_l.append(np.full(L, s, dtype=int))
        a_l.append(np.ones(L, dtype=int))

    Wp = np.vstack(Wp_l)
    Ww = np.vstack(Ww_l)
    y_all = np.concatenate(y_l)
    a_all = np.concatenate(a_l)
    folds = make_contiguous_block_folds(y_all, a_all, n_folds=10, purge_gap=0)

    classes = np.unique(y_all)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in y_all], dtype=int)
    n_cls = len(classes)

    N = len(y_idx)
    eval_mask = np.zeros(N, dtype=bool)
    dec_all = np.zeros((N, n_cls), dtype=np.float64)

    for tr, te in folds:
        eval_mask[te] = True
        cal_p = fit_inertial_calibration(Wp[tr], fs=fs)
        cal_w = fit_inertial_calibration(Ww[tr], fs=fs)
        X_tr = np.hstack([
            extract_presignal_inertial_batch(Wp[tr], fs=fs, calibration=cal_p),
            extract_presignal_inertial_batch(Ww[tr], fs=fs, calibration=cal_w),
        ])
        X_te = np.hstack([
            extract_presignal_inertial_batch(Wp[te], fs=fs, calibration=cal_p),
            extract_presignal_inertial_batch(Ww[te], fs=fs, calibration=cal_w),
        ])
        k_sel = min(k_max, X_tr.shape[1])
        sel = SelectKBest(f_classif, k=k_sel)
        X_tr_s = sel.fit_transform(X_tr, y_idx[tr])
        X_te_s = sel.transform(X_te)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_s)
        X_te_s = sc.transform(X_te_s)
        clf = SVC(C=C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
        clf.fit(X_tr_s, y_idx[tr])
        dp = clf.decision_function(X_te_s)
        dec_all[te] = dp / (np.std(dp) + 1e-8)

    y_ev = y_idx[eval_mask]
    mat = dec_all[eval_mask]
    preds = np.argmax(mat, axis=1)
    res = evaluate_multiclass(y_ev, preds, y_proba=mat, classes=np.arange(n_cls))
    res["n_samples"] = int(len(y_ev))
    res["n_subjects"] = int(n_cls)
    return res


# =============================================================================
# OFFICIAL DATASET LOADERS (ALL 5 DATASETS IN c:\EXP\26_TRANF\data\har)
# =============================================================================

def load_wisdm19_10s(device="phone", win_len=200):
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
    return np.array(W_all, dtype=np.float64), np.array(a_all, dtype=int), np.array(s_all, dtype=int)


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
        W_list.append(np.stack(sigs, axis=2))
        y_list.append(y_act)
        s_list.append(y_sub)
    W9 = np.vstack(W_list)
    y_act = np.concatenate(y_list)
    y_sub = np.concatenate(s_list)
    mask = np.isin(y_act, [1, 2, 3])
    return W9[mask], y_act[mask], y_sub[mask]


def load_motionsense_gait(win_len=256):
    """Load MotionSense (24 subjects, 50 Hz, 9 DeviceMotion channels: userAcc, rotRate, gravity)."""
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
            raw = np.genfromtxt(fpath, delimiter=",", skip_header=1, usecols=(4, 5, 6, 7, 8, 9, 10, 11, 12))
            raw = raw[~np.isnan(raw).any(axis=1)]
            ordered = raw[:, [6, 7, 8, 3, 4, 5, 0, 1, 2]]  # userAcc, rotRate, gravity
            for ini in range(0, len(ordered) - win_len + 1, win_len):
                W_all.append(ordered[ini : ini + win_len])
                a_all.append(act_id)
                s_all.append(sub_id)
    return np.array(W_all, dtype=np.float64), np.array(a_all, dtype=int), np.array(s_all, dtype=int)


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
    return np.array(W_all, dtype=np.float64), np.array(a_all, dtype=int), np.array(s_all, dtype=int)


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
    return np.array(W_all, dtype=np.float64), np.array(a_all, dtype=int), np.array(s_all, dtype=int)


def print_row(label: str, r: dict, sota_key: str = None):
    sota_str = ""
    if sota_key and sota_key in PUBLISHED_SOTA:
        parts = [f"{ref}: {v['acc']:.2f}% / {v['eer']:.2f}%" for ref, v in PUBLISHED_SOTA[sota_key].items()]
        sota_str = "  ||  SOTA: " + " | ".join(parts)
    print(
        f"  {label:<30} | n={r['n_samples']:4d} ({r['n_subjects']:2d} subj) | "
        f"Acc = {r['accuracy_str']}% | F1 = {r['macro_f1_str']}% | "
        f"EER = {r['eer_str']}% | AUC = {r['auc']:.2f}%{sota_str}",
        flush=True,
    )


def main():
    t0 = time.perf_counter()
    results = {"published_sota": PUBLISHED_SOTA, "pure_presignal": {}}

    print("=== STUDY 2: PURE PRE-SIGNAL (COHERENT MULTI-SCALE + BILATERAL AUTOCORR) vs. SOTA ===", flush=True)

    # 1. WISDM-19 (51 subjects, 20 Hz, 10s windows, 10-fold contiguous CV)
    print("\n[1/5] WISDM-19 (51 subjects, 20 Hz, 10-second windows, 10-fold CV)...", flush=True)
    Wp, ap, sp = load_wisdm19_10s(device="phone", win_len=200)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)

    for act_id, aname in [(1, "walking"), (2, "jogging"), (3, "stairs")]:
        for dev, Wd, ad, sd in [("phone", Wp, ap, sp), ("watch", Ww, aw, sw)]:
            m = ad == act_id
            folds = make_contiguous_block_folds(sd[m], ad[m], n_folds=10, purge_gap=0)
            res = evaluate_pure_presignal_cv(Wd[m], sd[m], folds, fs=20.0, C=5.0, k_max=320)
            key = f"wisdm19_{aname}_{dev}"
            results["pure_presignal"][key] = res
            print_row(f"WISDM-19 {aname.title()} ({dev.title()})", res, sota_key=key)

        mp, mw = (ap == act_id), (aw == act_id)
        res_all = evaluate_wisdm_all_cv(Wp[mp], sp[mp], Ww[mw], sw[mw], fs=20.0, C=5.0, k_max=500)
        key_all = f"wisdm19_{aname}_all"
        results["pure_presignal"][key_all] = res_all
        print_row(f"WISDM-19 {aname.title()} (All)", res_all, sota_key=key_all)

    for dev, Wd, ad, sd in [("phone", Wp, ap, sp), ("watch", Ww, aw, sw)]:
        folds = make_contiguous_block_folds(sd, ad, n_folds=10, purge_gap=0)
        res_mg = evaluate_pure_presignal_cv(Wd, sd, folds, fs=20.0, C=5.0, k_max=320)
        results["pure_presignal"][f"wisdm19_multigait_{dev}"] = res_mg
        print_row(f"WISDM-19 Multi-Gait ({dev.title()})", res_mg)

    # 2. UCI HAR (30 subjects, 50 Hz, 2.56s windows, purge_gap=2)
    print("\n[2/5] UCI HAR (30 subjects, 50 Hz, 2.56s windows, purge_gap=2)...", flush=True)
    W_u, a_u, s_u = load_uci_har_gait()
    mw = a_u == 1
    res_uw = evaluate_pure_presignal_cv(W_u[mw], s_u[mw], make_contiguous_block_folds(s_u[mw], a_u[mw], 5, purge_gap=2), fs=50.0, C=5.0, k_max=320)
    results["pure_presignal"]["uci_har_walking"] = res_uw
    print_row("UCI HAR Walking Only", res_uw)

    res_um = evaluate_pure_presignal_cv(W_u, s_u, make_contiguous_block_folds(s_u, a_u, 5, purge_gap=2), fs=50.0, C=5.0, k_max=320)
    results["pure_presignal"]["uci_har_multigait"] = res_um
    print_row("UCI HAR Multi-Gait", res_um, sota_key="uci_har_multigait")

    # 3. MotionSense (24 subjects, 50 Hz, 5.12s windows, 9 DeviceMotion channels)
    print("\n[3/5] MotionSense (24 subjects, 50 Hz, 5.12s windows)...", flush=True)
    W_m, a_m, s_m = load_motionsense_gait(win_len=256)
    mw = a_m == 1
    res_mw = evaluate_pure_presignal_cv(W_m[mw], s_m[mw], make_contiguous_block_folds(s_m[mw], a_m[mw], 5, purge_gap=0), fs=50.0, C=5.0, k_max=320)
    results["pure_presignal"]["motionsense_walking"] = res_mw
    print_row("MotionSense Walking Only", res_mw)

    res_mm = evaluate_pure_presignal_cv(W_m, s_m, make_contiguous_block_folds(s_m, a_m, 5, purge_gap=0), fs=50.0, C=5.0, k_max=320)
    results["pure_presignal"]["motionsense_multigait"] = res_mm
    print_row("MotionSense Multi-Gait", res_mm)

    # 4. UCI HAR70+ (18 older adults 70-95 yrs, 50 Hz, 5.12s windows)
    print("\n[4/5] UCI HAR70+ (18 older adults 70-95 yrs, 50 Hz, 5.12s windows)...", flush=True)
    W_70, a_70, s_70 = load_har70_gait(win_len=256)
    res_70 = evaluate_pure_presignal_cv(W_70, s_70, make_contiguous_block_folds(s_70, a_70, 5, purge_gap=0), fs=50.0, C=5.0, k_max=320)
    results["pure_presignal"]["har70_gait"] = res_70
    print_row("UCI HAR70+ (18 elderly)", res_70)

    # 5. UCI HARTH (22 free-living adults, 50 Hz, 5.12s windows)
    print("\n[5/5] UCI HARTH (22 free-living adults, 50 Hz, 5.12s windows)...", flush=True)
    W_h, a_h, s_h = load_harth_gait(win_len=256)
    res_h = evaluate_pure_presignal_cv(W_h, s_h, make_contiguous_block_folds(s_h, a_h, 5, purge_gap=0), fs=50.0, C=5.0, k_max=320)
    results["pure_presignal"]["harth_gait"] = res_h
    print_row("UCI HARTH (22 free-living)", res_h)

    out_json = os.path.join(RESULTS_DIR, "02_gait_sota_clean_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Clean Study 2 results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
