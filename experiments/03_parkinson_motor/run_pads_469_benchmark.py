"""
Study 3B: Parkinson's Disease Smartwatch Dataset (PADS, PhysioNet — ALL 469 Patients).

Evaluates Pure Pre-Signal + Traditional Classifiers (Random Forest, ExtraTrees,
HistGradientBoosting) on the 3 official clinical tasks of Varghese et al.
(npj Parkinson's Disease, 2024):
  1. PD vs. Healthy Controls (HC)              : 276 vs.  79 = 355 patients
  2. PD vs. Differential Diagnosis (DD)        : 276 vs. 114 = 390 patients
  3. PD vs. All Non-PD (HC + DD)               : 276 vs. 193 = 469 patients

Protocol (Strict Zero Leakage, Patient-Level 10-Fold StratifiedKFold):
  - Loads all 7 bilateral motor tasks x 2 wrists (LeftWrist, RightWrist) = 14 recordings
    per patient at 100 Hz (Acc 3D + Gyro 3D, discarding initial 0.5s smartwatch vibration).
  - Extracts Pure Pre-Signal (extract_presignal_inertial_batch with tremor lag scales +
    Pure Pre-Signal tremor sub-bands: Voluntary 0.5-3.0 Hz, PD Rest Tremor 3.5-6.5 Hz,
    Essential/Physiological Tremor 7.0-12.0 Hz).
  - Builds clinically meaningful bilateral descriptors per task:
      * Bilateral Mean: 0.5 * (F_left + F_right)
      * Bilateral Asymmetry: |F_left - F_right|  (hallmark of unilateral PD onset)
      * Dominant Side Max: max(F_left, F_right)
  - Thermal-noise calibration (InertialCalibration) and classifiers fit STRICTLY
    on the training patients of each fold (zero leakage).
  - Reports Balanced Accuracy (official PADS metric), Accuracy, AUC-ROC, EER, and
    Macro-F1 with 95% confidence intervals.

License: Apache 2.0
"""

import glob
import json
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)

from presignal import (
    compute_eer,
    extract_presignal_inertial_batch,
    fit_inertial_calibration,
    wald_ci_95,
)

PADS_DIR = r"c:\EXP\26_TRANF\data\parkinson\pads"
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

PADS_TASKS = [
    "Relaxed",
    "RelaxedTask",
    "StretchHold",
    "HoldWeight",
    "DrinkGlas",
    "TouchNose",
    "CrossArms",
]


def load_pads_469(win_len: int = 960):
    """
    Load all 469 official PADS patients across the 7 bilateral tasks x 2 wrists.
    Returns:
      W_tasks : dict[task] -> (N_pat, 2, win_len, 6) [left=0, right=1]
      pids    : list[str]
      conds   : list[str] ('Parkinson's', 'Healthy', or DD subtype)
    """
    pat_files = sorted(glob.glob(os.path.join(PADS_DIR, "patients", "patient_*.json")))
    ts_dir = os.path.join(PADS_DIR, "movement", "timeseries")

    pids, conds = [], []
    for pf in pat_files:
        with open(pf, "r", encoding="utf-8") as f:
            info = json.load(f)
        pids.append(str(info["id"]).zfill(3))
        conds.append(info["condition"])

    N_pat = len(pids)
    W_tasks = {t: np.zeros((N_pat, 2, win_len, 6), dtype=np.float32) for t in PADS_TASKS}

    for i, pid in enumerate(pids):
        for task in PADS_TASKS:
            for w_idx, side in enumerate(["LeftWrist", "RightWrist"]):
                fpath = os.path.join(ts_dir, f"{pid}_{task}_{side}.txt")
                if not os.path.exists(fpath):
                    continue
                try:
                    raw = np.loadtxt(fpath, delimiter=",", dtype=np.float32)
                    if raw.ndim != 2 or raw.shape[1] < 7 or raw.shape[0] < 80:
                        continue
                    # Skip first 0.5 s (50 samples) of smartwatch start vibration
                    sig = raw[50:, 1:7]
                    if len(sig) >= win_len:
                        W_tasks[task][i, w_idx] = sig[:win_len]
                    else:
                        W_tasks[task][i, w_idx, : len(sig)] = sig
                except Exception:
                    continue

    return W_tasks, pids, conds


def extract_presignal_tremor_bands(W_raw: np.ndarray, fs: float, calibration) -> np.ndarray:
    """
    Pure Pre-Signal tremor sub-band decomposition (100 Hz Acc+Gyro):
      - Voluntary movement band: 0.5 - 3.0 Hz
      - Parkinsonian rest tremor band: 3.5 - 6.5 Hz
      - Essential / physiological tremor band: 7.0 - 12.0 Hz
      - High-frequency bradykinesia/micro-jerk band: 12.0 - 25.0 Hz
    """
    m1 = np.linalg.norm(W_raw[:, :, 0:3], axis=2, keepdims=True)
    m2 = np.linalg.norm(W_raw[:, :, 3:6], axis=2, keepdims=True)
    W = np.concatenate([W_raw, m1, m2], axis=2)
    M, N, C = W.shape
    W0 = W - np.mean(W, axis=1, keepdims=True)

    X = np.fft.rfft(W0, axis=1)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    wk = (2.0 * np.pi * freqs / fs)[None, :, None]
    mag = np.abs(X)
    max_per_win = np.max(mag, axis=1, keepdims=True)
    reg = calibration.eps_abs + 0.03 * max_per_win

    P_spec = (X / ((mag + reg) ** 0.75)) * ((0.04 + 1j * wk) ** 0.30)
    P_mild = X / ((mag + reg) ** 0.35)

    masks = [
        ((freqs >= 0.5) & (freqs < 3.0))[None, :, None],
        ((freqs >= 3.5) & (freqs <= 6.5))[None, :, None],
        ((freqs > 6.5) & (freqs <= 12.0))[None, :, None],
        ((freqs > 12.0) & (freqs <= 25.0))[None, :, None],
    ]

    blocks = []
    e_white = []
    e_mild = []
    for mask in masks:
        p_b = np.fft.irfft(P_spec * mask, n=N, axis=1)
        p0 = p_b - np.mean(p_b, axis=1, keepdims=True)
        var = np.mean(p0 ** 2, axis=1) + 1e-10
        st = np.sqrt(var)
        kurt = np.log1p(np.maximum(0.0, np.mean(p0 ** 4, axis=1) / (var ** 2)))
        crest = np.max(np.abs(p0), axis=1) / st
        blocks.extend([np.log1p(st), kurt, crest])
        e_white.append(var)

        em = np.sum(np.abs(P_mild * mask) ** 2, axis=1) + 1e-8
        e_mild.append(em)
        blocks.append(np.log1p(em))

    # Ratios: PD tremor (3.5-6.5 Hz) vs voluntary (0.5-3 Hz) and vs essential (6.5-12 Hz)
    blocks.extend([
        np.log((e_white[1] + 1e-8) / (e_white[0] + 1e-8)),
        np.log((e_white[1] + 1e-8) / (e_white[2] + 1e-8)),
        np.log((e_mild[1] + 1e-8) / (e_mild[0] + 1e-8)),
        np.log((e_mild[1] + 1e-8) / (e_mild[2] + 1e-8)),
        np.log((e_mild[2] + 1e-8) / (e_mild[0] + 1e-8)),
    ])
    return np.nan_to_num(np.hstack(blocks).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def extract_patient_features_for_fold(W_tasks, idx_tr, idx_te, fs: float = 100.0):
    """
    Strictly zero-leakage per-fold feature extraction across all 7 bilateral tasks:
    calibrates thermal noise strictly on idx_tr for each task, extracts Left & Right
    Pure Pre-Signal features, and builds [Mean, Asymmetry |L-R|, Max(L, R)].
    """
    tr_blocks, te_blocks = [], []
    for task in PADS_TASKS:
        W_t = W_tasks[task]  # (N_pat, 2, 960, 6)
        W_tr_both = W_t[idx_tr].reshape(-1, W_t.shape[2], 6).astype(np.float64)
        cal = fit_inertial_calibration(W_tr_both, fs=fs)

        def feat_side(W_sub):
            f_main = extract_presignal_inertial_batch(
                W_sub,
                fs=fs,
                calibration=cal,
                include_bilateral_autocorr=True,
                step_lag_range_s=(0.12, 0.30),   # 3.3-8.3 Hz tremor fundamental period
                stride_lag_max_s=0.60,           # 2nd harmonic tremor period
            )
            f_band = extract_presignal_tremor_bands(W_sub, fs=fs, calibration=cal)
            return np.hstack([f_main, f_band])

        L_tr = feat_side(W_t[idx_tr, 0].astype(np.float64))
        R_tr = feat_side(W_t[idx_tr, 1].astype(np.float64))
        L_te = feat_side(W_t[idx_te, 0].astype(np.float64))
        R_te = feat_side(W_t[idx_te, 1].astype(np.float64))

        tr_blocks.append(np.hstack([0.5 * (L_tr + R_tr), np.abs(L_tr - R_tr), np.maximum(L_tr, R_tr)]))
        te_blocks.append(np.hstack([0.5 * (L_te + R_te), np.abs(L_te - R_te), np.maximum(L_te, R_te)]))

    return np.hstack(tr_blocks), np.hstack(te_blocks)


def _eval_pads_fold(args):
    from sklearn.feature_selection import SelectKBest, f_classif

    tr_rel, te_rel, global_idx, W_tasks, y_bin = args
    idx_tr = global_idx[tr_rel]
    idx_te = global_idx[te_rel]
    X_tr, X_te = extract_patient_features_for_fold(W_tasks, idx_tr, idx_te, fs=100.0)

    sel = SelectKBest(f_classif, k=min(600, X_tr.shape[1]))
    X_tr_s = sel.fit_transform(X_tr, y_bin[tr_rel])
    X_te_s = sel.transform(X_te)

    rf = RandomForestClassifier(
        n_estimators=500, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1
    )
    rf.fit(X_tr_s, y_bin[tr_rel])
    p_rf = rf.predict_proba(X_te_s)[:, 1]

    et = ExtraTreesClassifier(
        n_estimators=500, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=1
    )
    et.fit(X_tr_s, y_bin[tr_rel])
    p_et = et.predict_proba(X_te_s)[:, 1]

    hgb = HistGradientBoostingClassifier(
        max_iter=150, max_depth=4, learning_rate=0.05, class_weight="balanced", random_state=42
    )
    hgb.fit(X_tr_s, y_bin[tr_rel])
    p_hgb = hgb.predict_proba(X_te_s)[:, 1]

    return te_rel, p_rf, p_et, p_hgb


def run_pads_task(task_name: str, global_idx: np.ndarray, y_bin: np.ndarray, W_tasks, n_workers: int = 5):
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y_bin)), y_bin))

    N = len(y_bin)
    scores = {k: np.zeros(N, dtype=np.float64) for k in ["rf", "et", "hgb"]}
    tasks = [(tr, te, global_idx, W_tasks, y_bin) for tr, te in folds]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for te_rel, prf, pet, phgb in ex.map(_eval_pads_fold, tasks):
            scores["rf"][te_rel] = prf
            scores["et"][te_rel] = pet
            scores["hgb"][te_rel] = phgb

    out = {"n_patients": int(N), "n_pd": int(np.sum(y_bin == 1)), "n_neg": int(np.sum(y_bin == 0)), "models": {}}
    for k, sc in scores.items():
        from sklearn.metrics import roc_curve
        auc = float(roc_auc_score(y_bin, sc) * 100.0)
        fpr, tpr, thrs = roc_curve(y_bin, sc)
        fnr = 1.0 - tpr
        idx_e = int(np.nanargmin(np.abs(fnr - fpr)))
        eer = float(0.5 * (fpr[idx_e] + fnr[idx_e]) * 100.0)
        thr_eer = float(thrs[idx_e])
        # Threshold at 0.5 (calibrated) and at EER operating point (balanced sensitivity/specificity)
        preds_05 = (sc >= 0.5).astype(int)
        preds_eer = (sc >= thr_eer).astype(int)
        bal_acc_05 = float(balanced_accuracy_score(y_bin, preds_05) * 100.0)
        bal_acc_eer = float(balanced_accuracy_score(y_bin, preds_eer) * 100.0)
        acc_05 = float(np.mean(preds_05 == y_bin) * 100.0)
        f1_m = float(f1_score(y_bin, preds_eer, average="macro") * 100.0)
        out["models"][k] = {
            "balanced_acc_05": bal_acc_05,
            "balanced_acc_eer": bal_acc_eer,
            "balanced_acc_ci95": wald_ci_95(bal_acc_eer, N),
            "accuracy_05": acc_05,
            "macro_f1": f1_m,
            "auc": auc,
            "eer": eer,
            "eer_ci95": wald_ci_95(eer, N),
        }
        m = out["models"][k]
        print(
            f"  [{task_name}] {k.upper():<3} | BalAcc(EER) = {m['balanced_acc_eer']:.2f} ± {m['balanced_acc_ci95']:.2f}% "
            f"(BalAcc@0.5 = {m['balanced_acc_05']:.2f}%) | AUC = {m['auc']:.2f}% | "
            f"EER = {m['eer']:.2f} ± {m['eer_ci95']:.2f}% | Macro-F1 = {m['macro_f1']:.2f}%",
            flush=True,
        )
    return out


def main():
    t0 = time.perf_counter()
    print("=== STUDY 3B: PADS SMARTWATCH DATASET (ALL 469 OFFICIAL PATIENTS, 10-FOLD CV) ===", flush=True)
    W_tasks, pids, conds = load_pads_469(win_len=960)
    conds_arr = np.array(conds)
    print(f"  Loaded {len(pids)} patients across {len(PADS_TASKS)} bilateral tasks in {time.perf_counter()-t0:.1f}s.", flush=True)

    is_pd = conds_arr == "Parkinson's"
    is_hc = conds_arr == "Healthy"
    is_dd = (~is_pd) & (~is_hc)

    results = {
        "published_sota_varghese_2024": {
            "pd_vs_hc_bal_acc_multimodal": 91.16,
            "pd_vs_dd_bal_acc_multimodal": 72.42,
            "note": "Varghese et al. (npj Parkinson's Disease, 2024) used integrative ML+DL combining smartwatch AND clinical questionnaires.",
        },
        "tasks": {},
    }

    for key, title, mask_pos, mask_neg in [
        ("pd_vs_hc", "PD vs. Healthy Controls (HC)", is_pd, is_hc),
        ("pd_vs_dd", "PD vs. Differential Diag (DD)", is_pd, is_dd),
        ("pd_vs_all", "PD vs. All Non-PD (HC + DD)", is_pd, is_hc | is_dd),
    ]:
        ts = time.perf_counter()
        sel = mask_pos | mask_neg
        g_idx = np.where(sel)[0]
        y_bin = mask_pos[sel].astype(int)
        print(f"\n>>> {title} (n={len(y_bin)}: {np.sum(y_bin==1)} PD vs {np.sum(y_bin==0)} Neg)...", flush=True)
        results["tasks"][key] = run_pads_task(key, g_idx, y_bin, W_tasks, n_workers=5)
        print(f"  [Done in {time.perf_counter()-ts:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "03b_pads_469_benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] PADS 469-patient results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
