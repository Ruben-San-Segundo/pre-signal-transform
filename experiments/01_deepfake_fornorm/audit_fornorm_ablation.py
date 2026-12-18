"""
Diagnostic ablation on cached official FoR-norm features:
  1. Checks the effect of removing the unnormalized raw entropy column (col 8)
     to guarantee zero utterance-length shortcut.
  2. Compares Level combinations (L1, L2, L3, L1+L3, All) and Fusion with MFCC
     on BOTH official validation (n=10,798) and official testing (n=4,634),
     using MLP and HistGradientBoosting (for direct comparison with Hamza 2022).
"""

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


def main():
    tr = np.load(os.path.join(RES_DIR, "fornorm_training_features.npz"))
    va = np.load(os.path.join(RES_DIR, "fornorm_validation_features.npz"))
    te = np.load(os.path.join(RES_DIR, "fornorm_testing_features.npz"))

    Xm_tr, Xp_tr, y_tr = tr["X_mfcc"], tr["X_presig"], tr["y"]
    Xm_va, Xp_va, y_va = va["X_mfcc"], va["X_presig"], va["y"]
    Xm_te, Xp_te, y_te = te["X_mfcc"], te["X_presig"], te["y"]

    # Column 8 was raw unnormalized entropy_focused; col 4 is delta_ent (log2(N) cancels!)
    l1_clean = [i for i in range(41) if i != 8]
    l2 = list(range(41, 100))
    l3 = list(range(100, 130))
    all_clean = l1_clean + l2 + l3
    l13_clean = l1_clean + l3

    sets = [
        ("1. MFCC Baseline (120)", Xm_tr, Xm_va, Xm_te),
        ("2. PreSig L1 clean (40)", Xp_tr[:, l1_clean], Xp_va[:, l1_clean], Xp_te[:, l1_clean]),
        ("3. PreSig L3 (30)", Xp_tr[:, l3], Xp_va[:, l3], Xp_te[:, l3]),
        ("4. PreSig L1+L3 clean (70)", Xp_tr[:, l13_clean], Xp_va[:, l13_clean], Xp_te[:, l13_clean]),
        ("5. PreSig All clean (129)", Xp_tr[:, all_clean], Xp_va[:, all_clean], Xp_te[:, all_clean]),
        (
            "6. Fusion MFCC + L1+L3 (190)",
            np.hstack([Xm_tr, Xp_tr[:, l13_clean]]),
            np.hstack([Xm_va, Xp_va[:, l13_clean]]),
            np.hstack([Xm_te, Xp_te[:, l13_clean]]),
        ),
        (
            "7. Fusion MFCC + All clean (249)",
            np.hstack([Xm_tr, Xp_tr[:, all_clean]]),
            np.hstack([Xm_va, Xp_va[:, all_clean]]),
            np.hstack([Xm_te, Xp_te[:, all_clean]]),
        ),
    ]

    print("=== A. MLP (256,128) — Zero Length Shortcut (col 8 removed) ===", flush=True)
    for name, Xtr, Xva, Xte in sets:
        sc = StandardScaler()
        Xtr_s, Xva_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xva), sc.transform(Xte)
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=1e-2,
            batch_size=256,
            max_iter=35,
            early_stopping=True,
            n_iter_no_change=6,
            random_state=42,
        )
        clf.fit(Xtr_s, y_tr)
        va_p = clf.predict_proba(Xva_s)[:, 1]
        te_p = clf.predict_proba(Xte_s)[:, 1]
        vr = evaluate_binary(y_va, (va_p >= 0.5).astype(int), va_p)
        tr_r = evaluate_binary(y_te, (te_p >= 0.5).astype(int), te_p)
        print(
            f"  {name:34s} | Val Acc={vr['accuracy']:5.2f}% EER={vr['eer']:4.2f}% | "
            f"Test EER={tr_r['eer_str']}% AUC={tr_r['auc']:5.2f}% Spec@95={tr_r['spec_at_95_sens_str']}%",
            flush=True,
        )

    print("\n=== B. HistGradientBoosting (Direct comparison with Hamza et al. IEEE Access 2022) ===", flush=True)
    for name, Xtr, Xva, Xte in [sets[0], sets[3], sets[4], sets[5], sets[6]]:
        clf = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.06, random_state=42)
        clf.fit(Xtr, y_tr)
        va_p = clf.predict_proba(Xva)[:, 1]
        te_p = clf.predict_proba(Xte)[:, 1]
        vr = evaluate_binary(y_va, (va_p >= 0.5).astype(int), va_p)
        tr_r = evaluate_binary(y_te, (te_p >= 0.5).astype(int), te_p)
        print(
            f"  {name:34s} | Val Acc={vr['accuracy']:5.2f}% EER={vr['eer']:4.2f}% | "
            f"Test EER={tr_r['eer_str']}% AUC={tr_r['auc']:5.2f}% Spec@95={tr_r['spec_at_95_sens_str']}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
