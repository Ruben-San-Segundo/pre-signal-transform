"""
Study 2: Pure Pre-Signal (Random Forest & ExtraTrees, 2.5s-Avg) vs. Gil-Martin d-vector CNN.

Exact 10-fold contiguous temporal block CV on WISDM-19 (Tables 22-23 of Gil-Martin 2022):
  - 9 conditions: {Walking, Jogging, Stairs} x {Phone, Watch, All (Phone+Watch)}.
  - Pure Pre-Signal features ONLY (no classical handcrafted features).
  - Thermal-noise calibration (InertialCalibration) fit strictly on training fold.
  - Sub-windows of 2.5s (50% overlap, 7 per 10s parent window, never crossing folds).
  - Evaluates calibrated probability averaging across the 7 sub-windows per 10s segment:
      1. Pure Pre-Signal + Random Forest (300 trees)
      2. Pure Pre-Signal + ExtraTrees (300 trees)

License: Apache 2.0
"""

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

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
    load_wisdm19_10s,
    make_contiguous_block_folds,
)
from run_wisdm19_subwin_optionA import pair_phone_watch, split_10s_to_subwins


def _eval_fold_trees(args):
    tr, te, W_10s, y_idx, fs = args
    n_sub = 7

    W_sub_tr = split_10s_to_subwins(W_10s[tr]).reshape(-1, 50, W_10s.shape[2])
    y_sub_tr = np.repeat(y_idx[tr], n_sub)
    W_sub_te = split_10s_to_subwins(W_10s[te]).reshape(-1, 50, W_10s.shape[2])

    cal = fit_inertial_calibration(W_sub_tr, fs=fs)
    X_tr = extract_presignal_inertial_batch(W_sub_tr, fs=fs, calibration=cal)
    X_te = extract_presignal_inertial_batch(W_sub_te, fs=fs, calibration=cal)

    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1)
    rf.fit(X_tr, y_sub_tr)
    p_rf = np.mean(rf.predict_proba(X_te).reshape(len(te), n_sub, -1), axis=1)

    et = ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=1)
    et.fit(X_tr, y_sub_tr)
    p_et = np.mean(et.predict_proba(X_te).reshape(len(te), n_sub, -1), axis=1)

    return te, p_rf, p_et


def evaluate_trees_cv(W_10s, y_subj, folds, fs=20.0, n_workers=5):
    classes = np.unique(y_subj)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
    n_cls = len(classes)

    N = len(y_idx)
    eval_mask = np.zeros(N, dtype=bool)
    prob_rf = np.zeros((N, n_cls), dtype=np.float64)
    prob_et = np.zeros((N, n_cls), dtype=np.float64)

    tasks = [(tr, te, W_10s, y_idx, fs) for tr, te in folds]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for te, prf, pet in ex.map(_eval_fold_trees, tasks):
            eval_mask[te] = True
            prob_rf[te] = prf
            prob_et[te] = pet

    y_ev = y_idx[eval_mask]
    cls_arr = np.arange(n_cls)
    out = {"n_samples": int(len(y_ev)), "n_subjects": int(n_cls)}
    for name, mat in [("presignal_rf", prob_rf[eval_mask]), ("presignal_et", prob_et[eval_mask])]:
        out[name] = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=cls_arr)
    return out


def main():
    t0 = time.perf_counter()
    print("=== WISDM-19 (10-FOLD CV): PURE PRE-SIGNAL (RF & ExtraTrees) vs. GIL-MARTIN d-VECTOR CNN ===", flush=True)

    Wp, ap, sp = load_wisdm19_10s(device="phone", win_len=200)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)

    scenarios = []
    for act_id, aname in [(1, "walking"), (2, "jogging"), (3, "stairs")]:
        mp, mw = (ap == act_id), (aw == act_id)
        scenarios.append((f"wisdm19_{aname}_phone", f"{aname.title()} (Phone)", Wp[mp], sp[mp], ap[mp]))
        scenarios.append((f"wisdm19_{aname}_watch", f"{aname.title()} (Watch)", Ww[mw], sw[mw], aw[mw]))
        W_all, y_all, a_all = pair_phone_watch(Wp[mp], sp[mp], Ww[mw], sw[mw])
        scenarios.append((f"wisdm19_{aname}_all", f"{aname.title()} (All)", W_all, y_all, a_all))

    results = {}
    for idx, (key, title, W_s, y_s, a_s) in enumerate(scenarios, 1):
        ts = time.perf_counter()
        folds = make_contiguous_block_folds(y_s, a_s, n_folds=10, purge_gap=0)
        res = evaluate_trees_cv(W_s, y_s, folds, fs=20.0, n_workers=5)
        results[key] = res
        gm = PUBLISHED_SOTA[key]["gil_martin_2020"]
        rf = res["presignal_rf"]
        et = res["presignal_et"]
        dt = time.perf_counter() - ts
        eta = (len(scenarios) - idx) * ((time.perf_counter() - t0) / idx)
        print(
            f"[{idx}/9] {title:<18} | PreSig-RF: {rf['accuracy_str']}% / EER {rf['eer_str']}% | "
            f"PreSig-ET: {et['accuracy_str']}% / EER {et['eer_str']}% | "
            f"Gil-Martin CNN: {gm['acc']:.2f}% / EER {gm['eer']:.2f}%  ({dt:.1f}s, ETA {eta:.0f}s)",
            flush=True,
        )

    out_json = os.path.join(RESULTS_DIR, "02_wisdm19_presig_trees_vs_dvector.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
