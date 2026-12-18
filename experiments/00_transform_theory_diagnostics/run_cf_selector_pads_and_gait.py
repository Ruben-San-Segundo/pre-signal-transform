"""
Complete Dual-Selector Comparison: Evaluate Crest-Factor Selection (CF, 50%)
on PADS (469 patients) and Gait (WISDM-19 9 conditions + 4 External 50 Hz datasets)
using the exact same RF-300 zero-leakage protocols as Consensus Selection (CS, 50%).

CPU-only (~2 minutes). Saves `results/00_cf_selector_pads_and_gait.json`.
"""

from concurrent.futures import ProcessPoolExecutor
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
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))

from presignal import evaluate_multiclass
from run_pads_469_benchmark import PADS_TASKS, load_pads_469
from run_pads_469_pertask_linear import eval_pertask_cv
from run_gait_sota_clean import (
    load_har70_gait,
    load_harth_gait,
    load_motionsense_gait,
    load_uci_har_gait,
    load_wisdm19_10s,
    make_contiguous_block_folds,
)
from run_final_gait_all5_with_macro_eer import _eval_50hz_fold, _eval_wisdm_fold
from run_quality_gated_aggregation_3domains import extract_quality_filtered_features
from run_wisdm19_subwin_optionA import pair_phone_watch, split_10s_to_subwins

RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def main():
    t0 = time.perf_counter()
    out = {"pads_469_cf": {}, "wisdm19_9cond_cf": {}, "other4_50hz_cf": {}}

    # 1. PADS 469 patients — CF (50%), beta=-15.0
    print("=== 1. PADS 469 PATIENTS — CF (50%, beta=-15.0, RF-300) ===", flush=True)
    W_tasks, _, conds = load_pads_469(win_len=960)
    conds_arr = np.array(conds)
    is_pd = conds_arr == "Parkinson's"
    is_hc = conds_arr == "Healthy"
    is_dd = (~is_pd) & (~is_hc)
    tasks_def = [
        ("PD_vs_HC", is_pd | is_hc, is_pd[is_pd | is_hc].astype(int)),
        ("PD_vs_DD", is_pd | is_dd, is_pd[is_pd | is_dd].astype(int)),
        ("PD_vs_All", np.ones(len(conds_arr), dtype=bool), is_pd.astype(int)),
    ]
    mats_cf = []
    for tname in PADS_TASKS:
        Wt = W_tasks[tname]
        Fl = extract_quality_filtered_features(Wt[:, 0], 100.0, -15.0, 250.0, 12, mode="Q1_crest", keep_frac=0.5)
        Fr = extract_quality_filtered_features(Wt[:, 1], 100.0, -15.0, 250.0, 12, mode="Q1_crest", keep_frac=0.5)
        mats_cf.append(np.hstack([0.5 * (Fl + Fr), np.abs(Fl - Fr)]).astype(np.float32))
    for tlabel, mask, y_sub in tasks_def:
        r, _, _ = eval_pertask_cv(mats_cf, y_sub, mask)
        out["pads_469_cf"][tlabel] = r
        print(f"  PADS CF {tlabel:<10} | BalAcc={r['bal_acc']:.2f}±{r['bal_acc_ci95']:.2f}% | AUC={r['auc']:.2f}%", flush=True)

    # 2. WISDM-19 (9 conditions) — CF (50%), beta=-6.0
    print("\n=== 2. WISDM-19 (9 CONDITIONS) — CF (50%, beta=-6.0, RF-300) ===", flush=True)
    Wp, ap, sp = load_wisdm19_10s(device="phone", win_len=200)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    scenarios = []
    for act_id, aname in [(1, "walking"), (2, "jogging"), (3, "stairs")]:
        mp, mw = (ap == act_id), (aw == act_id)
        scenarios.append((f"wisdm19_{aname}_phone", Wp[mp], sp[mp], ap[mp]))
        scenarios.append((f"wisdm19_{aname}_watch", Ww[mw], sw[mw], aw[mw]))
        W_all, y_all, a_all = pair_phone_watch(Wp[mp], sp[mp], Ww[mw], sw[mw])
        scenarios.append((f"wisdm19_{aname}_all", W_all, y_all, a_all))

    n_sub = 7
    for key, W_10s, y_subj, a_arr in scenarios:
        folds = make_contiguous_block_folds(y_subj, a_arr, n_folds=10, purge_gap=0)
        classes = np.unique(y_subj)
        c_map = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
        n_cls = len(classes)

        W_sub = split_10s_to_subwins(W_10s).reshape(-1, 50, W_10s.shape[2])
        X_sub = extract_quality_filtered_features(W_sub, 20.0, -6.0, 450.0, k_pool=8, mode="Q1_crest", keep_frac=0.5).astype(np.float32)
        X_sub = X_sub.reshape(len(y_idx), n_sub, -1)

        prob = np.zeros((len(y_idx), n_cls), dtype=np.float64)
        emask = np.zeros(len(y_idx), dtype=bool)
        with ProcessPoolExecutor(max_workers=5) as ex:
            for te, pr in ex.map(_eval_wisdm_fold, [(tr, te, X_sub, y_idx, n_sub) for tr, te in folds]):
                emask[te] = True
                prob[te] = pr
        r = evaluate_multiclass(y_idx[emask], np.argmax(prob[emask], axis=1), y_proba=prob[emask], classes=np.arange(n_cls))
        out["wisdm19_9cond_cf"][key] = r
        print(f"  {key:<22} | Acc={r['accuracy_str']}% | MicEER={r['eer']:4.2f}% | MacEER={r['eer_macro']:4.2f}%", flush=True)

    # 3. External 4 50 Hz Gait Datasets — CF (50%), beta=-15.0
    print("\n=== 3. EXTERNAL 4 GAIT DATASETS (50 Hz) — CF (50%, beta=-15.0, RF-300) ===", flush=True)
    W_u, a_u, s_u = load_uci_har_gait()
    W_ms, a_ms, s_ms = load_motionsense_gait()
    W_70, a_70, s_70 = load_har70_gait()
    W_ht, a_ht, s_ht = load_harth_gait()
    ext_sets = [
        ("uci_har_walking",     W_u[a_u == 1], a_u[a_u == 1], s_u[a_u == 1], 2),
        ("uci_har_multigait",   W_u,           a_u,           s_u,           2),
        ("motionsense_walking", W_ms[a_ms == 1], a_ms[a_ms == 1], s_ms[a_ms == 1], 0),
        ("har70_older_adults",  W_70,          a_70,          s_70,          0),
        ("harth_free_living",   W_ht,          a_ht,          s_ht,          0),
    ]
    for dkey, W_s, a_s, s_s, pg in ext_sets:
        folds = make_contiguous_block_folds(s_s, a_s, n_folds=5, purge_gap=pg)
        classes = np.unique(s_s)
        c_map = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([c_map[c] for c in s_s], dtype=int)
        n_cls = len(classes)
        X_cf = extract_quality_filtered_features(W_s, 50.0, -15.0, 350.0, k_pool=8, mode="Q1_crest", keep_frac=0.5).astype(np.float32)
        prob = np.zeros((len(y_idx), n_cls), dtype=np.float64)
        emask = np.zeros(len(y_idx), dtype=bool)
        with ProcessPoolExecutor(max_workers=5) as ex:
            for te, pr in ex.map(_eval_50hz_fold, [(tr, te, X_cf, y_idx) for tr, te in folds]):
                emask[te] = True
                prob[te] = pr
        r = evaluate_multiclass(y_idx[emask], np.argmax(prob[emask], axis=1), y_proba=prob[emask], classes=np.arange(n_cls))
        out["other4_50hz_cf"][dkey] = r
        print(f"  {dkey:<20} | Acc={r['accuracy_str']}% | MicEER={r['eer']:4.2f}% | MacEER={r['eer_macro']:4.2f}%", flush=True)

    out_path = os.path.join(RESULTS_DIR, "00_cf_selector_pads_and_gait.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] CF selector PADS & Gait in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
