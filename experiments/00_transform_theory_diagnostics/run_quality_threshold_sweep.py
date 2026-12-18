"""
Sensitivity Sweep: Q1_Crest vs. Q4_Consensus Across Keep-Fractions {25%, 50%, 75%, 100% (Blind)}
in All 3 Domains (exact same 57 dims/ch Linear Dispersive Pre-Signal + RF-300):
  1. Speech Deepfake (FoR-norm, 4000 train -> 1000 val / 2000 test, beta=-15.0, k_pool=24)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients, beta=-20.0, k_pool=8)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold CV, beta=-6.0, k_pool=12)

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

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))

from presignal import evaluate_multiclass, wald_ci_95
from run_ablation_vs_raw import bin_metrics, load_fornorm_subset
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_quality_gated_aggregation_3domains import extract_quality_filtered_features

RESULTS_DIR = os.path.join(REPO_ROOT, "results")

CONFIGS = [
    ("Blind_100%",     "blind",    1.00),
    ("Q1_Crest_75%",   "Q1_crest", 0.75),
    ("Q1_Crest_50%",   "Q1_crest", 0.50),
    ("Q1_Crest_25%",   "Q1_crest", 0.25),
    ("Q4_Cons_75%",    "Q4_cons",  0.75),
    ("Q4_Cons_50%",    "Q4_cons",  0.50),
    ("Q4_Cons_25%",    "Q4_cons",  0.25),
]


def main():
    t0 = time.perf_counter()
    results = {}

    # 1. SPEECH (FoR-norm, 4000 -> 1000 val / 2000 test, beta=-15.0, k_pool=24)
    print("=== 1. SPEECH DEEPFAKE (FoR-norm, beta=-15.0, k_pool=24, RF-300) ===", flush=True)
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_va, y_va = load_fornorm_subset("validation", 500)
    W_te, y_te = load_fornorm_subset("testing", 1000)
    res_s = {}
    for label, mode, frac in CONFIGS:
        Xtr = extract_quality_filtered_features(W_tr, 16000.0, -15.0, 2.5, 24, mode, frac)
        Xva = extract_quality_filtered_features(W_va, 16000.0, -15.0, 2.5, 24, mode, frac)
        Xte = extract_quality_filtered_features(W_te, 16000.0, -15.0, 2.5, 24, mode, frac)
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=8).fit(Xtr, y_tr)
        mv = bin_metrics(y_va, rf.predict_proba(Xva)[:, 1])
        mt = bin_metrics(y_te, rf.predict_proba(Xte)[:, 1])
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[label] = {"val": mv, "test": mt}
        print(f"  {label:<16} | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:5.1f}%", flush=True)
    results["speech_fornorm"] = res_s

    # 2. DAPHNET FoG (LOSO 8 pat, beta=-20.0, k_pool=8, RF-300)
    print("\n=== 2. PARKINSON DAPHNET FoG (LOSO 8 pat, beta=-20.0, k_pool=8, RF-300) ===", flush=True)
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    splits_d = [(np.where(s_d != pid)[0], np.where(s_d == pid)[0]) for pid in patients]
    res_d = {}
    for label, mode, frac in CONFIGS:
        Xd = extract_quality_filtered_features(W_d, 64.0, -20.0, 320.0, 8, mode, frac)
        aucs, eers, s95s = [], [], []
        for tr, te in splits_d:
            rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=42, n_jobs=8).fit(Xd[tr], y_d[tr])
            pr = smooth_session_scores(rf.predict_proba(Xd[te])[:, 1], sess_d[te], win=3)
            m = bin_metrics(y_d[te], pr)
            aucs.append(m["auc"]); eers.append(m["eer"]); s95s.append(m["spec95"])
        r = {"auc": float(np.mean(aucs)), "eer": float(np.mean(eers)), "spec95": float(np.mean(s95s))}
        res_d[label] = r
        print(f"  {label:<16} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = res_d

    # 3. WISDM-19 WALKING WATCH (51 subj, 5-fold CV, beta=-6.0, k_pool=12, RF-300)
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Watch, beta=-6.0, k_pool=12, RF-300) ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)
    emask = np.zeros(len(y_idx), dtype=bool)
    for _, te in folds:
        emask[te] = True
    y_ev = y_idx[emask]

    res_w = {}
    for label, mode, frac in CONFIGS:
        Xw = extract_quality_filtered_features(Ww, 20.0, -6.0, 450.0, 12, mode, frac)
        pr_all = np.zeros((len(y_idx), n_cls))
        for tr, te in folds:
            rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=8).fit(Xw[tr], y_idx[tr])
            pr_all[te] = rf.predict_proba(Xw[te])
        r = evaluate_multiclass(y_ev, np.argmax(pr_all[emask], axis=1), y_proba=pr_all[emask], classes=np.arange(n_cls))
        res_w[label] = r
        print(f"  {label:<16} | Acc={r['accuracy_str']}% | MicroEER={r['eer']:4.2f}% | MacroEER={r['eer_macro']:4.2f}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w

    out_json = os.path.join(RESULTS_DIR, "00_quality_threshold_sweep_3domains.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Quality threshold sweep in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
