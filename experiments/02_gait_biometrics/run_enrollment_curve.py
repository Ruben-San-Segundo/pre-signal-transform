"""
Study 2 Extension: Influence of Enrollment Time on Gait Biometric Performance.

Evaluates how Identification Accuracy and Verification EER evolve as the
per-subject enrollment duration increases:
    T_enroll in {10s, 20s, 30s, 60s, 90s, 120s, 150s}

Protocol (Strict Zero Leakage):
  - Dataset: WISDM-19 (51 subjects, 20 Hz, 3-minute continuous recordings per activity).
  - Outer 5-fold contiguous temporal block CV per subject (each test fold = 20% = ~36s
    of unseen contiguous gait; identical test set across all enrollment durations).
  - For each T_enroll, ONLY the first (T_enroll / 10) contiguous 10s training windows
    per subject are used for enrollment (sub-windowed into 7 x 2.5s @ 50% overlap).
  - Compares on the exact same folds and 2.5s-Avg protocol:
      1. Pure Pre-Signal (SVM-RBF)
      2. Classical Time-Frequency Features (SVM-RBF)
      3. Classical Time-Frequency Features (Random Forest, Weiss-style)

License: Apache 2.0
"""

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.fft import dct as fft_dct
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
    RESULTS_DIR,
    load_wisdm19_10s,
    make_contiguous_block_folds,
)
from run_wisdm19_subwin_optionA import split_10s_to_subwins


def extract_classical_tf_batch(W_raw: np.ndarray, fs: float = 20.0) -> np.ndarray:
    """Standard time-frequency inertial features on 6 axes + 2 3D magnitudes."""
    m1 = np.linalg.norm(W_raw[:, :, 0:3], axis=2, keepdims=True)
    m2 = np.linalg.norm(W_raw[:, :, 3:6], axis=2, keepdims=True)
    W = np.concatenate([W_raw, m1, m2], axis=2)
    M, N, C = W.shape
    mean_v = np.mean(W, axis=1)
    W0 = W - mean_v[:, None, :]
    std_v = np.std(W0, axis=1) + 1e-9
    rms_v = np.sqrt(np.mean(W ** 2, axis=1))
    q10, q25, q50, q75, q90 = np.percentile(W, [10, 25, 50, 75, 90], axis=1)
    iqr_v = q75 - q25
    skew_v = np.mean((W0 / std_v[:, None, :]) ** 3, axis=1)
    kurt_v = np.log1p(np.maximum(0.0, np.mean((W0 / std_v[:, None, :]) ** 4, axis=1)))
    jerk_rms = np.sqrt(np.mean(np.diff(W, axis=1) ** 2, axis=1))
    zcr = np.mean(np.diff(np.sign(W0), axis=1) != 0, axis=1)

    spec = np.abs(np.fft.rfft(W0 * np.hanning(N)[None, :, None], axis=1)) ** 2
    p_sum = np.sum(spec, axis=1, keepdims=True) + 1e-12
    prob = spec / p_sum
    spec_ent = -np.sum(prob * np.log2(prob + 1e-12), axis=1)
    freqs = np.linspace(0.0, 1.0, spec.shape[1])[None, :, None]
    centroid = np.sum(freqs * spec, axis=1) / p_sum[:, 0, :]
    bands = [np.log1p(np.mean(b, axis=1)) for b in np.array_split(spec, 6, axis=1)]
    c_dct = fft_dct(W0, type=2, norm="ortho", axis=1)[:, :6, :].reshape(M, -1)

    X = np.hstack(
        [mean_v, std_v, rms_v, q10, q25, q50, q75, q90, iqr_v, skew_v, kurt_v, jerk_rms, zcr, spec_ent, centroid, c_dct]
        + bands
    )
    return np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _eval_fold_enrollment(args):
    tr_full, te, W_10s, y_idx, enroll_n_wins, fs, C = args
    n_sub = 7

    # Select strictly the first enroll_n_wins contiguous training windows per subject
    tr_sel_list = []
    for c in np.unique(y_idx[tr_full]):
        c_idx = tr_full[y_idx[tr_full] == c]
        tr_sel_list.append(c_idx[:enroll_n_wins])
    tr = np.concatenate(tr_sel_list)

    W_sub_tr = split_10s_to_subwins(W_10s[tr]).reshape(-1, 50, W_10s.shape[2])
    y_sub_tr = np.repeat(y_idx[tr], n_sub)
    W_sub_te = split_10s_to_subwins(W_10s[te]).reshape(-1, 50, W_10s.shape[2])

    # 1. Pure Pre-Signal SVM-RBF
    cal = fit_inertial_calibration(W_sub_tr, fs=fs)
    Xp_tr = extract_presignal_inertial_batch(W_sub_tr, fs=fs, calibration=cal)
    Xp_te = extract_presignal_inertial_batch(W_sub_te, fs=fs, calibration=cal)
    sel_p = SelectKBest(f_classif, k=min(320, Xp_tr.shape[1]))
    sc_p = StandardScaler()
    Xp_tr_s = sc_p.fit_transform(sel_p.fit_transform(Xp_tr, y_sub_tr))
    Xp_te_s = sc_p.transform(sel_p.transform(Xp_te))
    clf_p = SVC(C=C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
    clf_p.fit(Xp_tr_s, y_sub_tr)
    dp = np.mean(clf_p.decision_function(Xp_te_s).reshape(len(te), n_sub, -1), axis=1)
    dp = dp / (np.std(dp) + 1e-8)

    # 2. Classical TF SVM-RBF
    Xb_tr = extract_classical_tf_batch(W_sub_tr, fs=fs)
    Xb_te = extract_classical_tf_batch(W_sub_te, fs=fs)
    sc_b = StandardScaler()
    Xb_tr_s = sc_b.fit_transform(Xb_tr)
    Xb_te_s = sc_b.transform(Xb_te)
    clf_b = SVC(C=C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
    clf_b.fit(Xb_tr_s, y_sub_tr)
    db = np.mean(clf_b.decision_function(Xb_te_s).reshape(len(te), n_sub, -1), axis=1)
    db = db / (np.std(db) + 1e-8)

    # 3. Classical TF Random Forest (Weiss-style)
    rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1)
    rf.fit(Xb_tr, y_sub_tr)
    drf = np.mean(rf.predict_proba(Xb_te).reshape(len(te), n_sub, -1), axis=1)

    return te, dp, db, drf


def run_enrollment_scenario(W_10s, y_subj, y_act, enroll_secs_list, fs=20.0, C=8.0, n_workers=5):
    classes = np.unique(y_subj)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
    n_cls = len(classes)
    folds = make_contiguous_block_folds(y_subj, y_act, n_folds=5, purge_gap=0)

    curve = {}
    for t_sec in enroll_secs_list:
        n_wins = max(1, t_sec // 10)
        N = len(y_idx)
        eval_mask = np.zeros(N, dtype=bool)
        dec_p = np.zeros((N, n_cls))
        dec_b = np.zeros((N, n_cls))
        dec_rf = np.zeros((N, n_cls))

        tasks = [(tr, te, W_10s, y_idx, n_wins, fs, C) for tr, te in folds]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for te, dp, db, drf in ex.map(_eval_fold_enrollment, tasks):
                eval_mask[te] = True
                dec_p[te] = dp
                dec_b[te] = db
                dec_rf[te] = drf

        y_ev = y_idx[eval_mask]
        cls_arr = np.arange(n_cls)
        entry = {}
        for name, mat in [("presignal_svm", dec_p[eval_mask]), ("classical_svm", dec_b[eval_mask]), ("classical_rf", dec_rf[eval_mask])]:
            entry[name] = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=cls_arr)
        curve[str(t_sec)] = entry
    return curve


def main():
    t0 = time.perf_counter()
    enroll_secs = [10, 20, 30, 60, 90, 120, 140]
    print("=== STUDY 2: ENROLLMENT TIME EVOLUTION CURVE (10s -> 140s) ===", flush=True)

    Wp, ap, sp = load_wisdm19_10s(device="phone", win_len=200)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)

    scenarios = [
        ("walking_phone", "WISDM-19 Walking (Phone)", Wp[ap == 1], sp[ap == 1], ap[ap == 1]),
        ("walking_watch", "WISDM-19 Walking (Watch)", Ww[aw == 1], sw[aw == 1], aw[aw == 1]),
        ("stairs_phone", "WISDM-19 Stairs (Phone)", Wp[ap == 3], sp[ap == 3], ap[ap == 3]),
        ("jogging_phone", "WISDM-19 Jogging (Phone)", Wp[ap == 2], sp[ap == 2], ap[ap == 2]),
    ]

    all_curves = {}
    for key, title, W_s, y_s, a_s in scenarios:
        ts = time.perf_counter()
        print(f"\n>>> {title} (51 subjects, 5-fold contiguous CV)...", flush=True)
        curve = run_enrollment_scenario(W_s, y_s, a_s, enroll_secs, fs=20.0, C=8.0, n_workers=5)
        all_curves[key] = curve
        print(f"  {'T_enroll':>8} | {'Pre-Signal SVM Acc / EER':<30} | {'Classical SVM Acc / EER':<30} | {'Classical RF Acc / EER':<30}", flush=True)
        for t_sec in enroll_secs:
            e = curve[str(t_sec)]
            rp, rb, rr = e["presignal_svm"], e["classical_svm"], e["classical_rf"]
            print(
                f"  {t_sec:>6} s | {rp['accuracy_str']}% / {rp['eer_str']}%   | "
                f"{rb['accuracy_str']}% / {rb['eer_str']}%   | {rr['accuracy_str']}% / {rr['eer_str']}%",
                flush=True,
            )
        print(f"  [Done in {time.perf_counter() - ts:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "02_wisdm19_enrollment_curve_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"enroll_secs": enroll_secs, "curves": all_curves}, f, indent=2)
    print(f"\n[SAVED] Enrollment curve results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
