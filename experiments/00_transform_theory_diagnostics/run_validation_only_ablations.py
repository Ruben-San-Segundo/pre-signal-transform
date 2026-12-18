"""
Strict Zero-Test-Peeking Validation Ablations Across All Three Domains.

Purpose
-------
To guarantee zero test-set leakage during architectural and hyperparameter
ablation (gamma, alpha, beta, and quality-gating threshold), every curve in
this script is computed STRICTLY on validation / inner-CV splits without ever
accessing the held-out test partitions:

  1. Speech Deepfake (FoR-norm, 16 kHz):
       Train on official `training/` subset (4,000 balanced WAVs),
       evaluate ONLY on official `validation/` split (2,000 balanced WAVs).
       The `testing/` directory is never loaded.

  2. Parkinson's FoG (Daphnet, 64 Hz):
       Hold out the final 2 patients untouched as an outer test partition,
       and run strict patient-independent inner LOSO exclusively on the
       remaining 6 training patients.

  3. Gait Biometrics (WISDM-19 Walking Watch, 20 Hz):
       Hold out the final contiguous 20% of each subject's recording untouched
       as an outer test partition, and run strict 4-fold contiguous inner CV
       exclusively on the first 80% (`train_val`).

Results are saved to:
  `results/00_validation_only_ablations_3domains.json`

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

from presignal import evaluate_multiclass, extract_linear_presignal_features
from run_ablation_vs_raw import bin_metrics, load_fornorm_subset
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def eval_speech_val(W_tr, y_tr, W_va, y_va, gamma=0.0, alpha=0.35, beta=-15.0,
                    quality_mode="Q1_crest", keep_frac=0.50):
    X_tr = extract_linear_presignal_features(
        W_tr, 16000.0, alpha=alpha, beta=beta, gamma=gamma,
        half_w_ms=2.5, k_pool=24, quality_mode=quality_mode, keep_frac=keep_frac,
        augment_3d_mag=False,
    )
    X_va = extract_linear_presignal_features(
        W_va, 16000.0, alpha=alpha, beta=beta, gamma=gamma,
        half_w_ms=2.5, k_pool=24, quality_mode=quality_mode, keep_frac=keep_frac,
        augment_3d_mag=False,
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    p_va = clf.predict_proba(X_va)[:, 1]
    return bin_metrics(y_va, p_va)


def eval_daphnet_inner_loso(W, y, pats, sess, gamma=0.0, alpha=0.35, beta=-20.0,
                            quality_mode="Q4_cons", keep_frac=0.50):
    X = extract_linear_presignal_features(
        W, 64.0, alpha=alpha, beta=beta, gamma=gamma,
        half_w_ms=320.0, k_pool=8, quality_mode=quality_mode, keep_frac=keep_frac,
        augment_3d_mag=True,
    )
    aucs, eers, specs = [], [], []
    for p in np.unique(pats):
        te = pats == p
        tr = ~te
        if len(np.unique(y[te])) < 2:
            continue
        clf = RandomForestClassifier(
            n_estimators=150, class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )
        clf.fit(X[tr], y[tr])
        prob = smooth_session_scores(clf.predict_proba(X[te])[:, 1], sess[te], win=7)
        m = bin_metrics(y[te], prob)
        aucs.append(m["auc"])
        eers.append(m["eer"])
        specs.append(m["spec95"])
    return {
        "auc": float(np.mean(aucs)),
        "eer": float(np.mean(eers)),
        "spec95": float(np.mean(specs)),
    }


def eval_wisdm_inner_cv(W, y_idx, folds, n_cls, gamma=0.0, alpha=0.35, beta=-6.0,
                        quality_mode="Q4_cons", keep_frac=0.50):
    X = extract_linear_presignal_features(
        W, 20.0, alpha=alpha, beta=beta, gamma=gamma,
        half_w_ms=450.0, k_pool=12, quality_mode=quality_mode, keep_frac=keep_frac,
        augment_3d_mag=True,
    )
    probs = np.zeros((len(y_idx), n_cls), dtype=np.float64)
    emask = np.zeros(len(y_idx), dtype=bool)
    for tr, te in folds:
        clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
        clf.fit(X[tr], y_idx[tr])
        probs[te] = clf.predict_proba(X[te])
        emask[te] = True
    preds = np.argmax(probs[emask], axis=1)
    m = evaluate_multiclass(y_idx[emask], preds, probs[emask])
    return {
        "accuracy": float(m["accuracy"]),
        "eer_micro": float(m["eer"]),
        "eer_macro": float(m["eer_macro"]),
        "auc": float(m["auc"]),
    }


def main():
    t0 = time.perf_counter()
    out = {}

    # -----------------------------------------------------------------------
    # 1. SPEECH DEEPFAKE (FoR-norm): Official training -> Official validation ONLY
    # -----------------------------------------------------------------------
    out_path = os.path.join(RESULTS_DIR, "00_validation_only_ablations_3domains.json")
    if "--skip-speech" in sys.argv and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            out["speech_fornorm_val"] = json.load(f)["speech_fornorm_val"]
        print("=== 1. SPEECH (Loaded cached official validation results) ===", flush=True)
    else:
        print("=== 1. SPEECH (FoR-norm Official Validation Split ONLY — Zero Test Access) ===", flush=True)
        W_tr, y_tr = load_fornorm_subset("training", 4000)
        W_va, y_va = load_fornorm_subset("validation", 2000)
        sp = {"gamma_sweep": {}, "alpha_sweep": {}, "beta_sweep": {}, "quality_sweep": {}}

        for g in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            m = eval_speech_val(W_tr, y_tr, W_va, y_va, gamma=g, alpha=0.35, beta=-15.0)
            sp["gamma_sweep"][str(g)] = m
            print(f"  [Speech Val] gamma={g:+4.1f} | Val EER={m['eer']:5.2f}% | Val AUC={m['auc']:6.2f}%", flush=True)

        for a in [-0.5, 0.0, 0.35, 0.75, 1.25]:
            m = eval_speech_val(W_tr, y_tr, W_va, y_va, gamma=0.0, alpha=a, beta=-15.0)
            sp["alpha_sweep"][str(a)] = m
            print(f"  [Speech Val] alpha={a:+5.2f} | Val EER={m['eer']:5.2f}% | Val AUC={m['auc']:6.2f}%", flush=True)

        for b in [-30.0, -20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 15.0, 30.0]:
            m = eval_speech_val(W_tr, y_tr, W_va, y_va, gamma=0.0, alpha=0.35, beta=b)
            sp["beta_sweep"][str(b)] = m
            print(f"  [Speech Val] beta={b:+5.1f}  | Val EER={m['eer']:5.2f}% | Val AUC={m['auc']:6.2f}%", flush=True)

        for mode, frac, tag in [
            ("blind", 1.0, "Blind_100%"),
            ("Q1_crest", 0.75, "Q1_Crest_75%"),
            ("Q1_crest", 0.50, "Q1_Crest_50%"),
            ("Q1_crest", 0.25, "Q1_Crest_25%"),
            ("Q4_cons", 0.75, "Q4_Cons_75%"),
            ("Q4_cons", 0.50, "Q4_Cons_50%"),
            ("Q4_cons", 0.25, "Q4_Cons_25%"),
        ]:
            m = eval_speech_val(W_tr, y_tr, W_va, y_va, gamma=0.0, alpha=0.35, beta=-15.0,
                                quality_mode=mode, keep_frac=frac)
            sp["quality_sweep"][tag] = m
            print(f"  [Speech Val] {tag:<13} | Val EER={m['eer']:5.2f}% | Val AUC={m['auc']:6.2f}%", flush=True)

        out["speech_fornorm_val"] = sp

    # -----------------------------------------------------------------------
    # 2. PARKINSON DAPHNET FoG: Inner 6-Patient LOSO (2 Outer Patients Held Out)
    # -----------------------------------------------------------------------
    if "--skip-daphnet" in sys.argv and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            out["daphnet_inner_val"] = json.load(f)["daphnet_inner_val"]
        print("\n=== 2. PARKINSON DAPHNET (Loaded cached inner validation results) ===", flush=True)
    else:
        print("\n=== 2. PARKINSON DAPHNET (Inner 6-Patient LOSO — 2 Outer Patients Untouched) ===", flush=True)
        W_d, y_d, pats_d, sess_d = load_daphnet_fog()
        all_pats = sorted(np.unique(pats_d))
        inner_pats = set(all_pats[:-2])  # Hold out last 2 patients untouched
        mask_in = np.array([p in inner_pats for p in pats_d])
        W_di, y_di, p_di, s_di = W_d[mask_in], y_d[mask_in], pats_d[mask_in], sess_d[mask_in]
        dp = {"held_out_outer_patients": [str(p) for p in all_pats[-2:]],
              "gamma_sweep": {}, "alpha_sweep": {}, "beta_sweep": {}, "quality_sweep": {}}

        for g in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            m = eval_daphnet_inner_loso(W_di, y_di, p_di, s_di, gamma=g, alpha=0.35, beta=-20.0)
            dp["gamma_sweep"][str(g)] = m
            print(f"  [Daphnet InVal] gamma={g:+4.1f} | AUC={m['auc']:6.2f}% | EER={m['eer']:5.2f}%", flush=True)

        for a in [-0.5, 0.0, 0.35, 0.75, 1.25]:
            m = eval_daphnet_inner_loso(W_di, y_di, p_di, s_di, gamma=0.0, alpha=a, beta=-20.0)
            dp["alpha_sweep"][str(a)] = m
            print(f"  [Daphnet InVal] alpha={a:+5.2f} | AUC={m['auc']:6.2f}% | EER={m['eer']:5.2f}%", flush=True)

        for b in [-45.0, -30.0, -20.0, -15.0, -6.0, 0.0, 6.0, 15.0, 20.0, 30.0, 45.0]:
            m = eval_daphnet_inner_loso(W_di, y_di, p_di, s_di, gamma=0.0, alpha=0.35, beta=b)
            dp["beta_sweep"][str(b)] = m
            print(f"  [Daphnet InVal] beta={b:+5.1f}  | AUC={m['auc']:6.2f}% | EER={m['eer']:5.2f}%", flush=True)

        for mode, frac, tag in [
            ("blind", 1.0, "Blind_100%"),
            ("Q1_crest", 0.75, "Q1_Crest_75%"),
            ("Q1_crest", 0.50, "Q1_Crest_50%"),
            ("Q1_crest", 0.25, "Q1_Crest_25%"),
            ("Q4_cons", 0.75, "Q4_Cons_75%"),
            ("Q4_cons", 0.50, "Q4_Cons_50%"),
            ("Q4_cons", 0.25, "Q4_Cons_25%"),
        ]:
            m = eval_daphnet_inner_loso(W_di, y_di, p_di, s_di, gamma=0.0, alpha=0.35, beta=-20.0,
                                        quality_mode=mode, keep_frac=frac)
            dp["quality_sweep"][tag] = m
            print(f"  [Daphnet InVal] {tag:<13} | AUC={m['auc']:6.2f}% | EER={m['eer']:5.2f}%", flush=True)

        out["daphnet_inner_val"] = dp

    # -----------------------------------------------------------------------
    # 3. GAIT WISDM-19 WATCH: Inner 4-Fold Contiguous CV on First 80% (Final 20% Untouched)
    # -----------------------------------------------------------------------
    print("\n=== 3. GAIT WISDM-19 WATCH (Inner 4-Fold CV on First 80% — Final 20% Untouched) ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    mask_walk = aw == 1
    W_w, a_w, s_w = Ww[mask_walk], aw[mask_walk], sw[mask_walk]
    # Hold out final contiguous 20% per subject as untouched outer test
    folds_5 = make_contiguous_block_folds(s_w, a_w, n_folds=5, purge_gap=0)
    tr_outer_idx = folds_5[-1][0]  # First 80% of every subject (final 20% fold 4 untouched)
    W_wi, a_wi, s_wi = W_w[tr_outer_idx], a_w[tr_outer_idx], s_w[tr_outer_idx]
    classes = np.unique(s_wi)
    c_map = {c: i for i, c in enumerate(classes)}
    y_wi = np.array([c_map[c] for c in s_wi], dtype=int)
    n_cls = len(classes)
    folds_in = make_contiguous_block_folds(s_wi, a_wi, n_folds=4, purge_gap=0)
    ws = {"gamma_sweep": {}, "alpha_sweep": {}, "beta_sweep": {}, "quality_sweep": {}}

    for g in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        m = eval_wisdm_inner_cv(W_wi, y_wi, folds_in, n_cls, gamma=g, alpha=0.35, beta=-6.0)
        ws["gamma_sweep"][str(g)] = m
        print(f"  [WISDM InVal] gamma={g:+4.1f} | Acc={m['accuracy']:6.2f}% | MacEER={m['eer_macro']:5.2f}%", flush=True)

    for a in [-0.5, 0.0, 0.35, 0.75, 1.25]:
        m = eval_wisdm_inner_cv(W_wi, y_wi, folds_in, n_cls, gamma=0.0, alpha=a, beta=-6.0)
        ws["alpha_sweep"][str(a)] = m
        print(f"  [WISDM InVal] alpha={a:+5.2f} | Acc={m['accuracy']:6.2f}% | MacEER={m['eer_macro']:5.2f}%", flush=True)

    for b in [-30.0, -20.0, -15.0, -6.0, 0.0, 6.0, 15.0, 20.0, 30.0]:
        m = eval_wisdm_inner_cv(W_wi, y_wi, folds_in, n_cls, gamma=0.0, alpha=0.35, beta=b)
        ws["beta_sweep"][str(b)] = m
        print(f"  [WISDM InVal] beta={b:+5.1f}  | Acc={m['accuracy']:6.2f}% | MacEER={m['eer_macro']:5.2f}%", flush=True)

    for mode, frac, tag in [
        ("blind", 1.0, "Blind_100%"),
        ("Q1_crest", 0.75, "Q1_Crest_75%"),
        ("Q1_crest", 0.50, "Q1_Crest_50%"),
        ("Q1_crest", 0.25, "Q1_Crest_25%"),
        ("Q4_cons", 0.75, "Q4_Cons_75%"),
        ("Q4_cons", 0.50, "Q4_Cons_50%"),
        ("Q4_cons", 0.25, "Q4_Cons_25%"),
    ]:
        m = eval_wisdm_inner_cv(W_wi, y_wi, folds_in, n_cls, gamma=0.0, alpha=0.35, beta=-6.0,
                                quality_mode=mode, keep_frac=frac)
        ws["quality_sweep"][tag] = m
        print(f"  [WISDM InVal] {tag:<13} | Acc={m['accuracy']:6.2f}% | MacEER={m['eer_macro']:5.2f}%", flush=True)

    out["wisdm_watch_inner_val"] = ws

    out_path = os.path.join(RESULTS_DIR, "00_validation_only_ablations_3domains.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] Validation-only ablations in {time.perf_counter() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
