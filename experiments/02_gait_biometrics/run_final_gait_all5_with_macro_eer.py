"""
Final Paper Tables — Domain 3: Gait Biometrics Across All 5 Datasets (with Micro & Macro EER):
  1. WISDM-19 (ALL 9 conditions, 20 Hz, beta=-6.0, 10-fold contiguous CV, 2.5s-Avg, RF-300):
       - Unified Linear Pre-Signal (0, +0.35, -6.0) + Q4_Consensus_Top50% uniformly on ALL 9 conditions
       - Reports Accuracy (+-95% CI), Micro-EER, Macro-EER (mean across subjects), and AUC
  2. Generalization to 4 External 50 Hz Gait Datasets (beta=-15.0 predicted by -pi/2 * 50 * 0.20 = -15.7):
       - UCI HAR       (30 subjects, 50 Hz, Walking & Multi-Gait)
       - MotionSense   (24 subjects, 50 Hz, Walking & Multi-Gait)
       - UCI HAR70+    (18 older adults 70-95 yrs, 50 Hz)
       - UCI HARTH     (22 free-living adults, 50 Hz)
       - Head-to-head: Unified Linear PreSig (0, +0.35, -15.0) + Q4_Consensus vs. MFCC + Delta + Delta-Delta (RF-300)

License: Apache 2.0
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
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "00_transform_theory_diagnostics"))

from presignal import evaluate_multiclass
from run_gait_sota_clean import (
    PUBLISHED_SOTA,
    RESULTS_DIR,
    load_har70_gait,
    load_harth_gait,
    load_motionsense_gait,
    load_uci_har_gait,
    load_wisdm19_10s,
    make_contiguous_block_folds,
)
from run_presignal_vs_mfcc import extract_mfcc_delta_inertial
from run_quality_gated_aggregation_3domains import extract_quality_filtered_features
from run_wisdm19_subwin_optionA import pair_phone_watch, split_10s_to_subwins


def _eval_wisdm_fold(args):
    tr, te, X_sub, y_idx, n_sub = args
    X_tr = X_sub[tr].reshape(-1, X_sub.shape[2])
    y_tr = np.repeat(y_idx[tr], n_sub)
    X_te = X_sub[te].reshape(-1, X_sub.shape[2])
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1).fit(X_tr, y_tr)
    return te, np.mean(rf.predict_proba(X_te).reshape(len(te), n_sub, -1), axis=1)


def _eval_50hz_fold(args):
    tr, te, X_all, y_idx = args
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1).fit(X_all[tr], y_idx[tr])
    return te, rf.predict_proba(X_all[te])


def main():
    t0 = time.perf_counter()
    results = {"wisdm19_9cond": {}, "other4_50hz": {}}

    # =========================================================================
    # PART 1: WISDM-19 (ALL 9 CONDITIONS, 20 Hz, beta=-6.0, Q4_Consensus_Top50%)
    # =========================================================================
    print("=== 1. WISDM-19 (ALL 9 CONDITIONS, 10-FOLD 2.5s-AVG, RF-300, Q4_Consensus, beta=-6.0) ===", flush=True)
    tw = time.perf_counter()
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
        X_sub = extract_quality_filtered_features(W_sub, 20.0, -6.0, 450.0, k_pool=8, mode="Q4_cons", keep_frac=0.5).astype(np.float32)
        X_sub = X_sub.reshape(len(y_idx), n_sub, -1)

        prob = np.zeros((len(y_idx), n_cls), dtype=np.float64)
        emask = np.zeros(len(y_idx), dtype=bool)
        with ProcessPoolExecutor(max_workers=5) as ex:
            for te, pr in ex.map(_eval_wisdm_fold, [(tr, te, X_sub, y_idx, n_sub) for tr, te in folds]):
                emask[te] = True
                prob[te] = pr

        r = evaluate_multiclass(y_idx[emask], np.argmax(prob[emask], axis=1), y_proba=prob[emask], classes=np.arange(n_cls))
        results["wisdm19_9cond"][key] = r
        gm = PUBLISHED_SOTA[key]["gil_martin_2020"]
        print(
            f"  {key:<22} | Acc={r['accuracy_str']}% | MicroEER={r['eer']:4.2f}% | "
            f"MacroEER={r['eer_macro']:4.2f}% (±{r['eer_macro_std']:4.2f}) | AUC={r['auc']:.2f}% || "
            f"CNN: {gm['acc']:.2f}% / EER {gm['eer']:.2f}%",
            flush=True,
        )
    print(f"  [WISDM-19 9-cond done in {time.perf_counter()-tw:.1f}s]\n", flush=True)

    # =========================================================================
    # PART 2: OTHER 4 GAIT DATASETS AT 50 Hz (beta=-15.0, Q4_Consensus vs MFCC)
    # =========================================================================
    print("=== 2. EXTERNAL 50 Hz GAIT DATASETS (beta=-15.0, Q4_Consensus vs MFCC, RF-300) ===", flush=True)
    t4 = time.perf_counter()
    W_u, a_u, s_u = load_uci_har_gait()
    W_ms, a_ms, s_ms = load_motionsense_gait()
    W_70, a_70, s_70 = load_har70_gait()
    W_ht, a_ht, s_ht = load_harth_gait()

    ext_sets = [
        ("uci_har_walking",     W_u[a_u == 1], a_u[a_u == 1], s_u[a_u == 1], 2),
        ("uci_har_multigait",   W_u,           a_u,           s_u,           2),
        ("motionsense_walking", W_ms[a_ms == 1], a_ms[a_ms == 1], s_ms[a_ms == 1], 0),
        ("motionsense_multi",   W_ms,          a_ms,          s_ms,          0),
        ("har70_older_adults",  W_70,          a_70,          s_70,          0),
        ("harth_free_living",   W_ht,          a_ht,          s_ht,          0),
    ]

    for dkey, W_s, a_s, s_s, pg in ext_sets:
        folds = make_contiguous_block_folds(s_s, a_s, n_folds=5, purge_gap=pg)
        classes = np.unique(s_s)
        c_map = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([c_map[c] for c in s_s], dtype=int)
        n_cls = len(classes)

        X_ps = extract_quality_filtered_features(W_s, 50.0, -15.0, 350.0, k_pool=8, mode="Q4_cons", keep_frac=0.5).astype(np.float32)
        X_mf = extract_mfcc_delta_inertial(W_s, fs=50.0, frame_s=1.0, n_ceps=10).astype(np.float32)

        res_ds = {"n_subjects": int(n_cls), "n_windows": int(len(y_idx))}
        for mname, Xmat in [("PreSig_m15_Q4Cons", X_ps), ("MFCC_d_dd", X_mf)]:
            prob = np.zeros((len(y_idx), n_cls), dtype=np.float64)
            emask = np.zeros(len(y_idx), dtype=bool)
            with ProcessPoolExecutor(max_workers=5) as ex:
                for te, pr in ex.map(_eval_50hz_fold, [(tr, te, Xmat, y_idx) for tr, te in folds]):
                    emask[te] = True
                    prob[te] = pr
            r = evaluate_multiclass(y_idx[emask], np.argmax(prob[emask], axis=1), y_proba=prob[emask], classes=np.arange(n_cls))
            res_ds[mname] = r
        results["other4_50hz"][dkey] = res_ds
        rp, rm = res_ds["PreSig_m15_Q4Cons"], res_ds["MFCC_d_dd"]
        print(
            f"  {dkey:<20} ({n_cls:2d} subj) | "
            f"PreSig: {rp['accuracy_str']}% / MicEER {rp['eer']:4.2f}% / MacEER {rp['eer_macro']:4.2f}% || "
            f"MFCC: {rm['accuracy_str']}% / MicEER {rm['eer']:4.2f}% / MacEER {rm['eer_macro']:4.2f}%",
            flush=True,
        )
    print(f"  [External 4 datasets done in {time.perf_counter()-t4:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "02_final_gait_all5_micro_macro_eer.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Final Gait All-5 results in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
