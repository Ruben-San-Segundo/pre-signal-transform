"""
Unified Linear Dispersive Pre-Signal (gamma=0.0, alpha=+0.35, beta in {-15.0, -6.0, +15.0})
Evaluated on:
  1. Study 2B: PADS Smartwatch (ALL 469 Official PhysioNet Patients, 10-fold Stratified CV)
       - PD vs. HC (355 patients)
       - PD vs. DD (390 patients)
       - PD vs. All (469 patients)
  2. Study 3:  WISDM-19 Gait Biometrics (ALL 9 Conditions, 10-fold contiguous CV, 2.5s-Avg RF-300)
       - {Walking, Jogging, Stairs} x {Phone, Watch, All}

Zero data leakage, zero eps hyperparameter (gamma = 0.0 -> 100% linear & invertible).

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
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))

from presignal import compute_eer, evaluate_multiclass, wald_ci_95
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_pads_469_benchmark import PADS_TASKS, load_pads_469
from run_wide_parameter_sweeps import extract_clean_features
from run_wisdm19_subwin_optionA import pair_phone_watch, split_10s_to_subwins

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
EPS_DUMMY = np.array([[[1e-5]]], dtype=np.float64)  # unused when gamma = 0.0
BETAS = [-15.0, -6.0, 15.0]


# =============================================================================
# PART A: PADS 469 PATIENTS (10-FOLD STRATIFIED CV)
# =============================================================================
def run_pads_linear():
    print("=== PART A: PADS SMARTWATCH (ALL 469 PATIENTS, 10-FOLD CV) ===", flush=True)
    tp = time.perf_counter()
    W_tasks, pids, conds = load_pads_469(win_len=960)
    conds_arr = np.array(conds)
    is_pd = conds_arr == "Parkinson's"
    is_hc = conds_arr == "Healthy"
    is_dd = (~is_pd) & (~is_hc)

    tasks_def = [
        ("PD_vs_HC",  is_pd | is_hc, is_pd[is_pd | is_hc].astype(int)),
        ("PD_vs_DD",  is_pd | is_dd, is_pd[is_pd | is_dd].astype(int)),
        ("PD_vs_All", np.ones(len(conds_arr), dtype=bool), is_pd.astype(int)),
    ]

    out_pads = {}
    for beta in BETAS:
        tb = time.perf_counter()
        # Extract bilateral features per task: mean, |left-right| asymmetry, max
        task_feats = []
        for tname in PADS_TASKS:
            Wt = W_tasks[tname]  # (N_pat, 2, 960, 6)
            Fl = extract_clean_features(Wt[:, 0], 100.0, 0.0, 0.35, beta, EPS_DUMMY, 250.0, 6)
            Fr = extract_clean_features(Wt[:, 1], 100.0, 0.0, 0.35, beta, EPS_DUMMY, 250.0, 6)
            f_mean = 0.5 * (Fl + Fr)
            f_asym = np.abs(Fl - Fr)
            f_max = np.maximum(Fl, Fr)
            task_feats.append(np.hstack([f_mean, f_asym, f_max]))
        X_all = np.nan_to_num(np.hstack(task_feats).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        res_b = {}
        for tlabel, mask, y_sub in tasks_def:
            X_sub = X_all[mask]
            skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
            probs = np.zeros(len(y_sub), dtype=np.float64)
            preds = np.zeros(len(y_sub), dtype=int)
            for tr, te in skf.split(X_sub, y_sub):
                rf = RandomForestClassifier(
                    n_estimators=300, class_weight="balanced", oob_score=True, random_state=42, n_jobs=8
                ).fit(X_sub[tr], y_sub[tr])
                # Calibrate balanced-accuracy threshold strictly on training OOB probabilities (zero leakage!)
                oob_p = rf.oob_decision_function_[:, 1]
                valid_oob = ~np.isnan(oob_p)
                best_thr, best_ba = 0.5, -1.0
                for thr in np.linspace(0.25, 0.85, 61):
                    ba = balanced_accuracy_score(y_sub[tr][valid_oob], (oob_p[valid_oob] >= thr).astype(int))
                    if ba > best_ba:
                        best_ba, best_thr = ba, thr
                p = rf.predict_proba(X_sub[te])[:, 1]
                probs[te] = p
                preds[te] = (p >= best_thr).astype(int)
            bal = float(balanced_accuracy_score(y_sub, preds) * 100.0)
            auc = float(roc_auc_score(y_sub, probs) * 100.0)
            eer = float(compute_eer(y_sub, probs) * 100.0)
            ci = wald_ci_95(bal, len(y_sub))
            res_b[tlabel] = {"bal_acc": bal, "bal_acc_ci95": ci, "auc": auc, "eer": eer}
        out_pads[f"beta_{beta:+.1f}"] = res_b
        print(
            f"  PreSig(0, +0.35, {beta:+5.1f}) [{time.perf_counter()-tb:4.1f}s] | "
            f"PDvsHC: {res_b['PD_vs_HC']['bal_acc']:.2f}±{res_b['PD_vs_HC']['bal_acc_ci95']:.2f}% (AUC {res_b['PD_vs_HC']['auc']:.2f}%) | "
            f"PDvsDD: {res_b['PD_vs_DD']['bal_acc']:.2f}±{res_b['PD_vs_DD']['bal_acc_ci95']:.2f}% (AUC {res_b['PD_vs_DD']['auc']:.2f}%) | "
            f"PDvsAll: {res_b['PD_vs_All']['bal_acc']:.2f}% (AUC {res_b['PD_vs_All']['auc']:.2f}%)",
            flush=True,
        )
    print(f"  [PADS 469 done in {time.perf_counter()-tp:.1f}s]\n", flush=True)
    return out_pads


# =============================================================================
# PART B: WISDM-19 ALL 9 CONDITIONS (10-FOLD CONTIGUOUS CV, 2.5s-AVG RF-300)
# =============================================================================
def _eval_wisdm_fold(args):
    tr, te, X_sub, y_idx, n_sub = args
    # X_sub has shape (N_parent, n_sub, D)
    X_tr = X_sub[tr].reshape(-1, X_sub.shape[2])
    y_tr = np.repeat(y_idx[tr], n_sub)
    X_te = X_sub[te].reshape(-1, X_sub.shape[2])
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1).fit(X_tr, y_tr)
    p_rf = np.mean(rf.predict_proba(X_te).reshape(len(te), n_sub, -1), axis=1)
    return te, p_rf


def run_wisdm9_linear():
    print("=== PART B: WISDM-19 GAIT BIOMETRICS (ALL 9 CONDITIONS, 10-FOLD 2.5s-AVG RF-300) ===", flush=True)
    tw = time.perf_counter()
    Wp, ap, sp = load_wisdm19_10s(device="phone", win_len=200)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)

    act_map = [("walking", 1), ("jogging", 2), ("stairs", 3)]
    cond_data = []
    for aname, acode in act_map:
        mp = ap == acode
        mw = aw == acode
        cond_data.append((f"{aname}_phone", Wp[mp], sp[mp], ap[mp]))
        cond_data.append((f"{aname}_watch", Ww[mw], sw[mw], aw[mw]))
        W_all, s_all, a_all = pair_phone_watch(Wp[mp], sp[mp], Ww[mw], sw[mw])
        cond_data.append((f"{aname}_all", W_all, s_all, a_all))

    out_wisdm = {f"beta_{b:+.1f}": {} for b in BETAS}
    n_sub = 7
    for cname, W_10s, y_subj, a_arr in cond_data:
        folds = make_contiguous_block_folds(y_subj, a_arr, n_folds=10, purge_gap=0)
        classes = np.unique(y_subj)
        c_map = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
        n_cls = len(classes)

        # Split 10s -> 7 x 2.5s sub-windows (50 samples @ 20 Hz)
        W_sub = split_10s_to_subwins(W_10s).reshape(-1, 50, W_10s.shape[2])
        line_parts = []
        for beta in BETAS:
            # Linear gamma=0 -> zero eps calibration needed, zero leakage across folds!
            X_sub = extract_clean_features(W_sub, 20.0, 0.0, 0.35, beta, EPS_DUMMY, 450.0, 4).astype(np.float32)
            X_sub = X_sub.reshape(len(y_idx), n_sub, -1)

            prob = np.zeros((len(y_idx), n_cls), dtype=np.float64)
            emask = np.zeros(len(y_idx), dtype=bool)
            tasks = [(tr, te, X_sub, y_idx, n_sub) for tr, te in folds]
            with ProcessPoolExecutor(max_workers=5) as ex:
                for te, pr in ex.map(_eval_wisdm_fold, tasks):
                    emask[te] = True
                    prob[te] = pr

            y_ev = y_idx[emask]
            mat = prob[emask]
            r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
            out_wisdm[f"beta_{beta:+.1f}"][cname] = r
            line_parts.append(f"b={beta:+5.1f}: {r['accuracy']:5.2f}% / {r['eer']:4.2f}% EER")
        print(f"  {cname:<15} | " + "  |  ".join(line_parts), flush=True)

    print(f"  [WISDM-19 9-cond done in {time.perf_counter()-tw:.1f}s]", flush=True)
    return out_wisdm


def main():
    t0 = time.perf_counter()
    res = {
        "pads_469": run_pads_linear(),
        "wisdm19_9cond": run_wisdm9_linear(),
    }
    out_json = os.path.join(RESULTS_DIR, "00_linear_presig_pads_wisdm9.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[SAVED] Linear Pre-Signal PADS + WISDM-19 results in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
