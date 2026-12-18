"""
Deep Beta Resonance Sweep (beta in {-60, -45, -30, -20, -15, -12, -6, 0, +6, +12, +15, +20, +30, +45, +60})
on the Inertial Domains:
  1. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients)
  2. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold CV)

Tests BOTH:
  - Linear dispersive operator (gamma = 0.0, alpha = +0.35, beta)
  - Domain-optimal (gamma*, alpha*, beta)
to check whether inertial signals exhibit a deep-beta physical focal resonance like Speech!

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

from presignal import evaluate_multiclass
from run_ablation_vs_raw import bin_metrics
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_transform_diagnostics import fit_eps_abs
from run_wide_parameter_sweeps import extract_clean_features

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
BETAS = [-60.0, -45.0, -30.0, -20.0, -15.0, -12.0, -6.0, 0.0, 6.0, 12.0, 15.0, 20.0, 30.0, 45.0, 60.0]


def main():
    t0 = time.perf_counter()
    results = {}

    # 1. DAPHNET FoG (LOSO 8 patients)
    print("=== 1. PARKINSON DAPHNET FoG — Deep Beta Resonance Sweep ===", flush=True)
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    splits_d = [(np.where(s_d != pid)[0], np.where(s_d == pid)[0]) for pid in patients]
    eps_d_glob = fit_eps_abs(W_d)

    res_d = {}
    for label, g, a in [("Linear_0_035", 0.0, 0.35), ("Whiten_05_035", 0.50, 0.35)]:
        print(f"  -- Config: {label} (gamma={g}, alpha={a}) --", flush=True)
        res_d[label] = {}
        for b in BETAS:
            Xd = extract_clean_features(W_d, 64.0, g, a, b, eps_d_glob, 320.0, 4)
            aucs, eers, s95s = [], [], []
            for tr, te in splits_d:
                rf = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=42, n_jobs=8).fit(Xd[tr], y_d[tr])
                pr = smooth_session_scores(rf.predict_proba(Xd[te])[:, 1], sess_d[te], win=3)
                m = bin_metrics(y_d[te], pr)
                aucs.append(m["auc"]); eers.append(m["eer"]); s95s.append(m["spec95"])
            r = {"auc": float(np.mean(aucs)), "eer": float(np.mean(eers)), "spec95": float(np.mean(s95s))}
            res_d[label][str(b)] = r
            print(f"    beta={b:+6.1f} | AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = res_d

    # 2. WISDM-19 WALKING WATCH (51 subj, 5-fold CV)
    print("\n=== 2. GAIT BIOMETRICS (WISDM-19 Watch) — Deep Beta Resonance Sweep ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)
    eps_w_glob = fit_eps_abs(Ww)
    emask = np.zeros(len(y_idx), dtype=bool)
    for _, te in folds:
        emask[te] = True
    y_ev = y_idx[emask]

    res_w = {}
    for label, g, a in [("Linear_0_035", 0.0, 0.35), ("Enhance_m05_035", -0.50, 0.35)]:
        print(f"  -- Config: {label} (gamma={g}, alpha={a}) --", flush=True)
        res_w[label] = {}
        for b in BETAS:
            Xw = extract_clean_features(Ww, 20.0, g, a, b, eps_w_glob, 450.0, 6)
            pr_all = np.zeros((len(y_idx), n_cls))
            for tr, te in folds:
                rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=8).fit(Xw[tr], y_idx[tr])
                pr_all[te] = rf.predict_proba(Xw[te])
            mat = pr_all[emask]
            r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
            res_w[label][str(b)] = {"accuracy": float(r["accuracy"]), "eer": float(r["eer"]), "auc": float(r["auc"])}
            print(f"    beta={b:+6.1f} | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = res_w

    out_json = os.path.join(RESULTS_DIR, "00_deep_beta_inertial.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Deep Beta Inertial Sweep in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
