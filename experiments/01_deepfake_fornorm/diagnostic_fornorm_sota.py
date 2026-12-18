"""
Fast 30-second diagnostic on cached official FoR-norm features:
  A. Late Score Fusion combining our strongest baseline HGB(MFCC) (9.54% Test EER)
     with HGB(Pre-Signal) and MLP(Pre-Signal), tuning weights strictly on validation.
  B. Count of non-MP3 WAV files in official training/fake and validation/fake.
"""

import glob
import os
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from presignal import evaluate_binary

RES_DIR = os.path.join(REPO_ROOT, "results")
FOR_ROOT = r"c:\EXP\26_TRANF\data\for_norm_official\for-norm"


def fuse_scores(va1, te1, va2, te2, y_va, y_te, name):
    # Z-score normalize using validation statistics only (zero leakage)
    va1_z = (va1 - np.mean(va1)) / (np.std(va1) + 1e-12)
    te1_z = (te1 - np.mean(va1)) / (np.std(va1) + 1e-12)
    va2_z = (va2 - np.mean(va2)) / (np.std(va2) + 1e-12)
    te2_z = (te2 - np.mean(va2)) / (np.std(va2) + 1e-12)

    best_w, best_eer = 0.5, 100.0
    for w in np.linspace(0.0, 1.0, 21):
        sc = (1.0 - w) * va1_z + w * va2_z
        vr = evaluate_binary(y_va, (sc >= 0.0).astype(int), sc)
        if vr["eer"] < best_eer:
            best_eer, best_w = vr["eer"], float(w)

    te_sc = (1.0 - best_w) * te1_z + best_w * te2_z
    tr_best = evaluate_binary(y_te, (te_sc >= 0.0).astype(int), te_sc)

    te_sc50 = 0.5 * te1_z + 0.5 * te2_z
    tr_50 = evaluate_binary(y_te, (te_sc50 >= 0.0).astype(int), te_sc50)

    print(
        f"  {name:38s} | w*={best_w:.2f} (Val EER={best_eer:.2f}%) -> "
        f"Test EER={tr_best['eer_str']}% AUC={tr_best['auc']:.2f}% Spec@95={tr_best['spec_at_95_sens_str']}%",
        flush=True,
    )
    print(
        f"  {name + ' (w=0.50 fixed)':38s} |                             -> "
        f"Test EER={tr_50['eer_str']}% AUC={tr_50['auc']:.2f}% Spec@95={tr_50['spec_at_95_sens_str']}%",
        flush=True,
    )


def main():
    # Check non-MP3 counts in training/fake and validation/fake
    for sp in ["training", "validation", "testing"]:
        fakes = glob.glob(os.path.join(FOR_ROOT, sp, "fake", "*.wav"))
        non_mp3 = [f for f in fakes if ".mp3" not in os.path.basename(f).lower()]
        print(f"[INFO] {sp:10s}/fake: {len(fakes)} total, {len(non_mp3)} non-MP3 ({100*len(non_mp3)/max(1,len(fakes)):.1f}%)", flush=True)

    tr = np.load(os.path.join(RES_DIR, "fornorm_training_features.npz"))
    va = np.load(os.path.join(RES_DIR, "fornorm_validation_features.npz"))
    te = np.load(os.path.join(RES_DIR, "fornorm_testing_features.npz"))

    Xm_tr, Xp_tr, y_tr = tr["X_mfcc"], tr["X_presig"], tr["y"]
    Xm_va, Xp_va, y_va = va["X_mfcc"], va["X_presig"], va["y"]
    Xm_te, Xp_te, y_te = te["X_mfcc"], te["X_presig"], te["y"]

    # Clean Pre-Signal (drop col 8 raw unnormalized entropy)
    keep = [i for i in range(130) if i != 8]
    l13 = [i for i in range(41) if i != 8] + list(range(100, 130))
    Xp_tr_c, Xp_va_c, Xp_te_c = Xp_tr[:, keep], Xp_va[:, keep], Xp_te[:, keep]
    Xp_tr_13, Xp_va_13, Xp_te_13 = Xp_tr[:, l13], Xp_va[:, l13], Xp_te[:, l13]

    print("\n=== Fitting models on ALL 53,866 official training files ===", flush=True)
    # 1. HGB MFCC
    hgb_m = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.06, random_state=42)
    hgb_m.fit(Xm_tr, y_tr)
    va_hm = hgb_m.decision_function(Xm_va)
    te_hm = hgb_m.decision_function(Xm_te)
    r_hm = evaluate_binary(y_te, (te_hm >= 0).astype(int), te_hm)
    print(f"  1. HGB(MFCC 120)                       | Test EER={r_hm['eer_str']}% AUC={r_hm['auc']:.2f}% Spec@95={r_hm['spec_at_95_sens_str']}%", flush=True)

    # 2. HGB PreSig All
    hgb_p = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.06, random_state=42)
    hgb_p.fit(Xp_tr_c, y_tr)
    va_hp = hgb_p.decision_function(Xp_va_c)
    te_hp = hgb_p.decision_function(Xp_te_c)
    r_hp = evaluate_binary(y_te, (te_hp >= 0).astype(int), te_hp)
    print(f"  2. HGB(PreSig 129)                     | Test EER={r_hp['eer_str']}% AUC={r_hp['auc']:.2f}% Spec@95={r_hp['spec_at_95_sens_str']}%", flush=True)

    # 3. MLP PreSig L1+L3 (strongest standalone PreSig on unseen test: 18.11% EER)
    sc13 = StandardScaler()
    mlp_13 = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-2, batch_size=256, max_iter=35, early_stopping=True, random_state=42)
    mlp_13.fit(sc13.fit_transform(Xp_tr_13), y_tr)
    va_m13 = np.log(np.clip(mlp_13.predict_proba(sc13.transform(Xp_va_13))[:, 1], 1e-6, 1 - 1e-6) / np.clip(mlp_13.predict_proba(sc13.transform(Xp_va_13))[:, 0], 1e-6, 1 - 1e-6))
    te_m13 = np.log(np.clip(mlp_13.predict_proba(sc13.transform(Xp_te_13))[:, 1], 1e-6, 1 - 1e-6) / np.clip(mlp_13.predict_proba(sc13.transform(Xp_te_13))[:, 0], 1e-6, 1 - 1e-6))
    r_m13 = evaluate_binary(y_te, (te_m13 >= 0).astype(int), te_m13)
    print(f"  3. MLP(PreSig L1+L3 70)                | Test EER={r_m13['eer_str']}% AUC={r_m13['auc']:.2f}% Spec@95={r_m13['spec_at_95_sens_str']}%", flush=True)

    # 4. MLP Early Fusion (249)
    sc_ef = StandardScaler()
    Xef_tr = np.hstack([Xm_tr, Xp_tr_c])
    Xef_va = np.hstack([Xm_va, Xp_va_c])
    Xef_te = np.hstack([Xm_te, Xp_te_c])
    mlp_ef = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-2, batch_size=256, max_iter=35, early_stopping=True, random_state=42)
    mlp_ef.fit(sc_ef.fit_transform(Xef_tr), y_tr)
    p_va = mlp_ef.predict_proba(sc_ef.transform(Xef_va))
    p_te = mlp_ef.predict_proba(sc_ef.transform(Xef_te))
    va_mef = np.log(np.clip(p_va[:, 1], 1e-6, 1 - 1e-6) / np.clip(p_va[:, 0], 1e-6, 1 - 1e-6))
    te_mef = np.log(np.clip(p_te[:, 1], 1e-6, 1 - 1e-6) / np.clip(p_te[:, 0], 1e-6, 1 - 1e-6))

    print("\n=== Late Score Fusions (weights tuned strictly on validation, zero leakage) ===", flush=True)
    fuse_scores(va_hm, te_hm, va_hp, te_hp, y_va, y_te, "HGB(MFCC) + HGB(PreSig)")
    fuse_scores(va_hm, te_hm, va_m13, te_m13, y_va, y_te, "HGB(MFCC) + MLP(PreSig L1+L3)")
    fuse_scores(va_hm, te_hm, va_mef, te_mef, y_va, y_te, "HGB(MFCC) + MLP(EarlyFusion)")


if __name__ == "__main__":
    main()
