"""
Study 2B: PADS Smartwatch (ALL 469 Official PhysioNet Patients, 10-Fold Stratified CV)
Clean Per-Task RF-300 Ensemble (exact same 57 features/channel as Speech & Gait, zero leakage):
  - Instead of concatenating 9,576 features for 319 patients, train 1 RF-300 per motor task
    (7 tasks x [Bilateral Mean + Bilateral Asymmetry] = 912 dims/task) and average task probabilities!
  - Calibrates Balanced-Accuracy threshold strictly on the training ensemble OOB probabilities.
  - Compares head-to-head:
      1. MFCC + Delta + Delta-Delta (Per-Task RF-300)
      2. Linear PreSig (0, +0.35, -6) — Blind (Per-Task RF-300)
      3. Linear PreSig (0, +0.35, -6) + Q4_Consensus_Top50% (Per-Task RF-300)
      4. Linear PreSig (0, +0.35, -15) + Q4_Consensus_Top50% (Per-Task RF-300)
      5. Fusion 50/50 (PreSig Q4 + MFCC)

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "00_transform_theory_diagnostics"))

from presignal import compute_eer, wald_ci_95
from run_pads_469_benchmark import PADS_TASKS, load_pads_469
from run_presignal_vs_mfcc import extract_mfcc_delta_inertial
from run_quality_gated_aggregation_3domains import extract_quality_filtered_features

RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def eval_pertask_cv(task_mats: list[np.ndarray], y_sub: np.ndarray, mask: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    """10-fold Stratified CV with 1 RF-300 per motor task + OOB-calibrated BalAcc threshold (zero leakage)."""
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    n = len(y_sub)
    probs = np.zeros(n, dtype=np.float64)
    preds = np.zeros(n, dtype=int)
    oob_all = np.zeros(n, dtype=np.float64)

    mats_sub = [M[mask] for M in task_mats]
    for tr, te in skf.split(mats_sub[0], y_sub):
        p_te_sum = np.zeros(len(te), dtype=np.float64)
        p_oob_sum = np.zeros(len(tr), dtype=np.float64)
        valid_oob = np.ones(len(tr), dtype=bool)

        for Xm in mats_sub:
            rf = RandomForestClassifier(
                n_estimators=300, class_weight="balanced", oob_score=True, random_state=42, n_jobs=8
            ).fit(Xm[tr], y_sub[tr])
            oob_p = rf.oob_decision_function_[:, 1]
            valid_oob &= ~np.isnan(oob_p)
            p_oob_sum += np.nan_to_num(oob_p, nan=0.5)
            p_te_sum += rf.predict_proba(Xm[te])[:, 1]

        p_oob = p_oob_sum / len(mats_sub)
        p_te = p_te_sum / len(mats_sub)

        # Calibrate BalAcc threshold strictly on train ensemble OOB
        best_thr, best_ba = 0.5, -1.0
        yt_v, po_v = y_sub[tr][valid_oob], p_oob[valid_oob]
        for thr in np.linspace(0.20, 0.85, 66):
            ba = balanced_accuracy_score(yt_v, (po_v >= thr).astype(int))
            if ba > best_ba:
                best_ba, best_thr = ba, thr

        probs[te] = p_te
        preds[te] = (p_te >= best_thr).astype(int)
        oob_all[te] = best_thr

    bal = float(balanced_accuracy_score(y_sub, preds) * 100.0)
    auc = float(roc_auc_score(y_sub, probs) * 100.0)
    eer = float(compute_eer(y_sub, probs))
    ci = wald_ci_95(bal, n)
    return {"bal_acc": bal, "bal_acc_ci95": ci, "auc": auc, "eer": eer}, probs, preds


def eval_fusion_pertask_cv(mats_a: list[np.ndarray], mats_b: list[np.ndarray], y_sub: np.ndarray, mask: np.ndarray) -> dict:
    """10-fold Stratified CV for 50/50 probability fusion with strict train-OOB BalAcc threshold calibration."""
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    n = len(y_sub)
    probs = np.zeros(n, dtype=np.float64)
    preds = np.zeros(n, dtype=int)

    ma_sub = [M[mask] for M in mats_a]
    mb_sub = [M[mask] for M in mats_b]
    for tr, te in skf.split(ma_sub[0], y_sub):
        pa_te, pa_oob, va = np.zeros(len(te)), np.zeros(len(tr)), np.ones(len(tr), dtype=bool)
        pb_te, pb_oob, vb = np.zeros(len(te)), np.zeros(len(tr)), np.ones(len(tr), dtype=bool)
        for Xm in ma_sub:
            rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", oob_score=True, random_state=42, n_jobs=8).fit(Xm[tr], y_sub[tr])
            op = rf.oob_decision_function_[:, 1]
            va &= ~np.isnan(op)
            pa_oob += np.nan_to_num(op, nan=0.5)
            pa_te += rf.predict_proba(Xm[te])[:, 1]
        for Xm in mb_sub:
            rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", oob_score=True, random_state=42, n_jobs=8).fit(Xm[tr], y_sub[tr])
            op = rf.oob_decision_function_[:, 1]
            vb &= ~np.isnan(op)
            pb_oob += np.nan_to_num(op, nan=0.5)
            pb_te += rf.predict_proba(Xm[te])[:, 1]
        p_oob = 0.5 * (pa_oob / len(ma_sub)) + 0.5 * (pb_oob / len(mb_sub))
        p_te = 0.5 * (pa_te / len(ma_sub)) + 0.5 * (pb_te / len(mb_sub))
        valid = va & vb
        best_thr, best_ba = 0.5, -1.0
        for thr in np.linspace(0.20, 0.85, 66):
            ba = balanced_accuracy_score(y_sub[tr][valid], (p_oob[valid] >= thr).astype(int))
            if ba > best_ba:
                best_ba, best_thr = ba, thr
        probs[te] = p_te
        preds[te] = (p_te >= best_thr).astype(int)

    bal = float(balanced_accuracy_score(y_sub, preds) * 100.0)
    auc = float(roc_auc_score(y_sub, probs) * 100.0)
    eer = float(compute_eer(y_sub, probs))
    ci = wald_ci_95(bal, n)
    return {"bal_acc": bal, "bal_acc_ci95": ci, "auc": auc, "eer": eer}


def main():
    t0 = time.perf_counter()
    print("=== PADS SMARTWATCH (ALL 469 PATIENTS, PER-TASK RF-300, 10-FOLD CV) ===", flush=True)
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

    # Build per-task bilateral feature matrices (Mean + |Left-Right| Asymmetry = 912 dims/task)
    def build_task_mats(extractor_fn):
        mats = []
        for tname in PADS_TASKS:
            Wt = W_tasks[tname]
            Fl = extractor_fn(Wt[:, 0])
            Fr = extractor_fn(Wt[:, 1])
            mats.append(np.hstack([0.5 * (Fl + Fr), np.abs(Fl - Fr)]).astype(np.float32))
        return mats

    print("Extracting features across 7 bilateral tasks x 469 patients...", flush=True)
    te0 = time.perf_counter()
    mats_mfcc = build_task_mats(lambda W: extract_mfcc_delta_inertial(W, fs=100.0, frame_s=1.0, n_ceps=10))
    mats_b6_blind = build_task_mats(lambda W: extract_quality_filtered_features(W, 100.0, -6.0, 250.0, 6, mode="blind"))
    mats_b6_q4 = build_task_mats(lambda W: extract_quality_filtered_features(W, 100.0, -6.0, 250.0, 12, mode="Q4_cons", keep_frac=0.5))
    mats_b15_q4 = build_task_mats(lambda W: extract_quality_filtered_features(W, 100.0, -15.0, 250.0, 12, mode="Q4_cons", keep_frac=0.5))
    print(f"Extraction done in {time.perf_counter()-te0:.1f}s!\n", flush=True)

    systems = [
        ("MFCC_d_dd",           mats_mfcc),
        ("PreSig_m6_Blind",     mats_b6_blind),
        ("PreSig_m6_Q4Cons",    mats_b6_q4),
        ("PreSig_m15_Q4Cons",   mats_b15_q4),
    ]

    results = {}
    stored_probs = {tlabel: {} for tlabel, _, _ in tasks_def}

    for sname, mats in systems:
        ts = time.perf_counter()
        res_s = {}
        for tlabel, mask, y_sub in tasks_def:
            r, pr, _ = eval_pertask_cv(mats, y_sub, mask)
            res_s[tlabel] = r
            stored_probs[tlabel][sname] = pr
        results[sname] = res_s
        print(
            f"  {sname:<20} ({mats[0].shape[1]:3d}d/task, {time.perf_counter()-ts:4.1f}s) | "
            f"PDvsHC: {res_s['PD_vs_HC']['bal_acc']:.2f}±{res_s['PD_vs_HC']['bal_acc_ci95']:.2f}% (AUC {res_s['PD_vs_HC']['auc']:.2f}%) | "
            f"PDvsDD: {res_s['PD_vs_DD']['bal_acc']:.2f}±{res_s['PD_vs_DD']['bal_acc_ci95']:.2f}% (AUC {res_s['PD_vs_DD']['auc']:.2f}%) | "
            f"PDvsAll: {res_s['PD_vs_All']['bal_acc']:.2f}% (AUC {res_s['PD_vs_All']['auc']:.2f}%)",
            flush=True,
        )

    # 50/50 Fusion (PreSig_m15_Q4Cons + MFCC_d_dd) with strict train-OOB BalAcc threshold calibration
    res_f = {}
    for tlabel, mask, y_sub in tasks_def:
        res_f[tlabel] = eval_fusion_pertask_cv(mats_b15_q4, mats_mfcc, y_sub, mask)
    results["Fusion_PreSigQ4+MFCC"] = res_f
    print(
        f"  {'Fusion_m15_CS+MFCC':<20} (50/50 OOB)          | "
        f"PDvsHC: {res_f['PD_vs_HC']['bal_acc']:.2f}±{res_f['PD_vs_HC']['bal_acc_ci95']:.2f}% (AUC {res_f['PD_vs_HC']['auc']:.2f}%) | "
        f"PDvsDD: {res_f['PD_vs_DD']['bal_acc']:.2f}±{res_f['PD_vs_DD']['bal_acc_ci95']:.2f}% (AUC {res_f['PD_vs_DD']['auc']:.2f}%) | "
        f"PDvsAll: {res_f['PD_vs_All']['bal_acc']:.2f}% (AUC {res_f['PD_vs_All']['auc']:.2f}%)",
        flush=True,
    )

    out_json = os.path.join(RESULTS_DIR, "03b_pads_469_pertask_linear.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] PADS 469 per-task results in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
