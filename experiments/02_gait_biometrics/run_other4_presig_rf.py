"""
Study 2 (Unified Pipeline): Pure Pre-Signal + Random Forest across the other 4 Gait Datasets.

Applies the exact same Pure Pre-Signal + Random Forest (300 trees, zero-leakage
in-fold thermal calibration, contiguous temporal block 5-fold CV) used on WISDM-19 to:
  1. UCI HAR       (30 subjects, 50 Hz, 2.56s windows, purge_gap=2): Walking & Multi-Gait
  2. MotionSense   (24 subjects, 50 Hz, 5.12s windows): Walking & Multi-Gait
  3. UCI HAR70+    (18 older adults 70-95 yrs, 50 Hz, 5.12s windows)
  4. UCI HARTH     (22 free-living adults, 50 Hz, 5.12s windows)

License: Apache 2.0
"""

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)

from presignal import (
    evaluate_multiclass,
    extract_presignal_inertial_batch,
    fit_inertial_calibration,
)
from run_gait_sota_clean import (
    PUBLISHED_SOTA,
    RESULTS_DIR,
    load_har70_gait,
    load_harth_gait,
    load_motionsense_gait,
    load_uci_har_gait,
    make_contiguous_block_folds,
)


def _eval_fold_rf(args):
    tr, te, W_raw, y_idx, fs = args
    cal = fit_inertial_calibration(W_raw[tr], fs=fs)
    X_tr = extract_presignal_inertial_batch(W_raw[tr], fs=fs, calibration=cal)
    X_te = extract_presignal_inertial_batch(W_raw[te], fs=fs, calibration=cal)
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1)
    rf.fit(X_tr, y_idx[tr])
    probs = rf.predict_proba(X_te)
    return te, probs


def evaluate_rf_cv(W_raw, y_subj, folds, fs=50.0, n_workers=5):
    classes = np.unique(y_subj)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
    n_cls = len(classes)

    N = len(y_idx)
    eval_mask = np.zeros(N, dtype=bool)
    prob_all = np.zeros((N, n_cls), dtype=np.float64)

    tasks = [(tr, te, W_raw, y_idx, fs) for tr, te in folds]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for te, probs in ex.map(_eval_fold_rf, tasks):
            eval_mask[te] = True
            prob_all[te] = probs

    y_ev = y_idx[eval_mask]
    mat = prob_all[eval_mask]
    res = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
    res["n_samples"] = int(len(y_ev))
    res["n_subjects"] = int(n_cls)
    return res


def main():
    t0 = time.perf_counter()
    results = {}
    print("=== STUDY 2: PURE PRE-SIGNAL + RANDOM FOREST (OTHER 4 DATASETS, ZERO LEAKAGE) ===", flush=True)

    # 1. UCI HAR (30 subjects, 50 Hz, 2.56s, purge_gap=2)
    W_u, a_u, s_u = load_uci_har_gait()
    mw = a_u == 1
    for key, title, W_s, a_s, s_s, pg in [
        ("uci_har_walking", "UCI HAR Walking Only", W_u[mw], a_u[mw], s_u[mw], 2),
        ("uci_har_multigait", "UCI HAR Multi-Gait", W_u, a_u, s_u, 2),
    ]:
        ts = time.perf_counter()
        folds = make_contiguous_block_folds(s_s, a_s, n_folds=5, purge_gap=pg)
        res = evaluate_rf_cv(W_s, s_s, folds, fs=50.0, n_workers=5)
        results[key] = res
        print(
            f"  {title:<28} | n={res['n_samples']:4d} ({res['n_subjects']:2d} subj) | "
            f"Acc = {res['accuracy_str']}% | F1 = {res['macro_f1_str']}% | "
            f"EER = {res['eer_str']}% | AUC = {res['auc']:.2f}%  ({time.perf_counter()-ts:.1f}s)",
            flush=True,
        )

    # 2. MotionSense (24 subjects, 50 Hz, 5.12s)
    W_m, a_m, s_m = load_motionsense_gait(win_len=256)
    mw = a_m == 1
    for key, title, W_s, a_s, s_s in [
        ("motionsense_walking", "MotionSense Walking Only", W_m[mw], a_m[mw], s_m[mw]),
        ("motionsense_multigait", "MotionSense Multi-Gait", W_m, a_m, s_m),
    ]:
        ts = time.perf_counter()
        folds = make_contiguous_block_folds(s_s, a_s, n_folds=5, purge_gap=0)
        res = evaluate_rf_cv(W_s, s_s, folds, fs=50.0, n_workers=5)
        results[key] = res
        print(
            f"  {title:<28} | n={res['n_samples']:4d} ({res['n_subjects']:2d} subj) | "
            f"Acc = {res['accuracy_str']}% | F1 = {res['macro_f1_str']}% | "
            f"EER = {res['eer_str']}% | AUC = {res['auc']:.2f}%  ({time.perf_counter()-ts:.1f}s)",
            flush=True,
        )

    # 3. UCI HAR70+ (18 older adults 70-95 yrs, 50 Hz, 5.12s)
    W_70, a_70, s_70 = load_har70_gait(win_len=256)
    ts = time.perf_counter()
    res_70 = evaluate_rf_cv(W_70, s_70, make_contiguous_block_folds(s_70, a_70, n_folds=5, purge_gap=0), fs=50.0, n_workers=5)
    results["har70_gait"] = res_70
    print(
        f"  {'UCI HAR70+ (18 elderly)':<28} | n={res_70['n_samples']:4d} ({res_70['n_subjects']:2d} subj) | "
        f"Acc = {res_70['accuracy_str']}% | F1 = {res_70['macro_f1_str']}% | "
        f"EER = {res_70['eer_str']}% | AUC = {res_70['auc']:.2f}%  ({time.perf_counter()-ts:.1f}s)",
        flush=True,
    )

    # 4. UCI HARTH (22 free-living adults, 50 Hz, 5.12s)
    W_h, a_h, s_h = load_harth_gait(win_len=256)
    ts = time.perf_counter()
    res_h = evaluate_rf_cv(W_h, s_h, make_contiguous_block_folds(s_h, a_h, n_folds=5, purge_gap=0), fs=50.0, n_workers=5)
    results["harth_gait"] = res_h
    print(
        f"  {'UCI HARTH (22 free-living)':<28} | n={res_h['n_samples']:4d} ({res_h['n_subjects']:2d} subj) | "
        f"Acc = {res_h['accuracy_str']}% | F1 = {res_h['macro_f1_str']}% | "
        f"EER = {res_h['eer_str']}% | AUC = {res_h['auc']:.2f}%  ({time.perf_counter()-ts:.1f}s)",
        flush=True,
    )

    out_json = os.path.join(RESULTS_DIR, "02_other4_presig_rf_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Other 4 datasets RF results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
