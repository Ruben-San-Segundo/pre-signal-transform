"""
Study 1 (Clean Uncompressed WAV Control): Official FoR-norm Benchmark.

Audits what happens when training strictly on the uncompressed (non-MP3) WAV
subset of official training (3,263 non-MP3 fake + 3,263 balanced real = 6,526)
and validating on non-MP3 validation (675 fake + 675 real = 1,350), then
evaluating ONCE on ALL 4,634 official testing files (100% non-MP3 WAVs).

Zero data leakage: strictly uses official training/validation/testing splits.
"""

import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.io import wavfile
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from presignal import SPEECH_CONFIG, evaluate_binary, extract_presignal_features
from run_fornorm_benchmark import extract_mfcc_baseline

FOR_ROOT = r"c:\EXP\26_TRANF\data\for_norm_official\for-norm"
RES_DIR = os.path.join(REPO_ROOT, "results")


def _worker(args):
    wav_path, label = args
    try:
        sr, audio = wavfile.read(wav_path)
        if audio.ndim > 1:
            audio = audio[:, 0]
        x = audio.astype(np.float64)
        peak = float(np.max(np.abs(x)))
        if peak > 1e-12:
            x = x / peak
        max_len = int(3.0 * sr)
        if len(x) > max_len:
            x = x[:max_len]
        if len(x) < 1600:
            x = np.pad(x, (0, 1600 - len(x)))
        mfcc = extract_mfcc_baseline(x, fs=sr, n_mfcc=20)
        presig = extract_presignal_features(x, SPEECH_CONFIG, refine_opt=True)
        return mfcc.astype(np.float32), presig.astype(np.float32), int(label), True
    except Exception:
        return np.zeros(120, dtype=np.float32), np.zeros(130, dtype=np.float32), int(label), False


def get_clean_wav_split(split_name: str, n_workers: int = 8):
    cache = os.path.join(RES_DIR, f"fornorm_cleanwav_{split_name}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X_mfcc"], d["X_presig"], d["y"]

    rng = np.random.default_rng(42)
    fakes_all = sorted(glob.glob(os.path.join(FOR_ROOT, split_name, "fake", "*.wav")))
    fakes_wav = [f for f in fakes_all if ".mp3" not in os.path.basename(f).lower()]
    reals_all = sorted(glob.glob(os.path.join(FOR_ROOT, split_name, "real", "*.wav")))
    idx = np.sort(rng.choice(len(reals_all), min(len(fakes_wav), len(reals_all)), replace=False))
    reals_sub = [reals_all[i] for i in idx]

    items = [(p, 0) for p in reals_sub] + [(p, 1) for p in fakes_wav]
    total = len(items)
    print(f"[EXTRACT CLEAN WAV] {split_name}: {total} files ({len(reals_sub)} real + {len(fakes_wav)} non-MP3 fake)...", flush=True)
    t0 = time.perf_counter()

    Xm = np.empty((total, 120), dtype=np.float32)
    Xp = np.empty((total, 130), dtype=np.float32)
    y = np.empty(total, dtype=np.int32)
    ok_m = np.ones(total, dtype=bool)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, (mv, pv, lab, ok) in enumerate(ex.map(_worker, items, chunksize=32)):
            Xm[i], Xp[i], y[i], ok_m[i] = mv, pv, lab, ok
            if (i + 1) % 2000 == 0 or (i + 1) == total:
                dt = time.perf_counter() - t0
                rate = (i + 1) / max(dt, 1e-6)
                eta = (total - i - 1) / max(rate, 1e-6)
                print(f"  [{split_name}] {i+1}/{total} ({100*(i+1)/total:.1f}%) | {rate:.1f} files/s | ETA {eta:.0f}s", flush=True)

    Xm, Xp, y = Xm[ok_m], Xp[ok_m], y[ok_m]
    np.savez_compressed(cache, X_mfcc=Xm, X_presig=Xp, y=y)
    print(f"[OK] Saved {split_name} ({len(y)} files) in {time.perf_counter()-t0:.1f}s", flush=True)
    return Xm, Xp, y


def main():
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    print("=== STUDY 1 (CLEAN NON-MP3 WAV TRAINING -> FULL OFFICIAL TEST n=4,634) ===", flush=True)

    Xm_tr, Xp_tr, y_tr = get_clean_wav_split("training", n_workers=n_workers)
    Xm_va, Xp_va, y_va = get_clean_wav_split("validation", n_workers=n_workers)

    # Load full official testing cache (all 4,634 files, 100% non-MP3 WAVs)
    te = np.load(os.path.join(RES_DIR, "fornorm_testing_features.npz"))
    Xm_te, Xp_te, y_te = te["X_mfcc"], te["X_presig"], te["y"]

    # Drop col 8 so training (normalized H) and testing cache (old H) match 100% identically
    keep = [i for i in range(130) if i != 8]
    Xp_tr, Xp_va, Xp_te = Xp_tr[:, keep], Xp_va[:, keep], Xp_te[:, keep]

    sets = [
        ("1. MFCC Baseline (120)", Xm_tr, Xm_va, Xm_te),
        ("2. PreSig All Clean (129)", Xp_tr, Xp_va, Xp_te),
        (
            "3. Early Fusion MFCC+PreSig (249)",
            np.hstack([Xm_tr, Xp_tr]),
            np.hstack([Xm_va, Xp_va]),
            np.hstack([Xm_te, Xp_te]),
        ),
    ]

    results = {"n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)), "svm": {}, "mlp": {}, "hgb": {}}

    for name, Xtr, Xva, Xte in sets:
        sc = StandardScaler()
        Xtr_s, Xva_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xva), sc.transform(Xte)

        # SVM-RBF
        best_s, best_eer = None, 100.0
        for C in [1.0, 3.0, 10.0]:
            clf = SVC(C=C, kernel="rbf", gamma="scale", random_state=42)
            clf.fit(Xtr_s, y_tr)
            vs = clf.decision_function(Xva_s)
            vr = evaluate_binary(y_va, (vs >= 0).astype(int), vs)
            if vr["eer"] < best_eer:
                best_eer, best_s = vr["eer"], clf
        ts = best_s.decision_function(Xte_s)
        rs = evaluate_binary(y_te, (ts >= 0).astype(int), ts)
        rs["val_eer"] = float(best_eer)
        results["svm"][name] = rs
        print(f"  [SVM {name:32s}] Val EER={best_eer:4.2f}% | Test Acc={rs['accuracy_str']}% | Test EER={rs['eer_str']}% | AUC={rs['auc']:.2f}% | Spec@95={rs['spec_at_95_sens_str']}%", flush=True)

        # MLP
        mlp = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-2, batch_size=128, max_iter=50, early_stopping=True, random_state=42)
        mlp.fit(Xtr_s, y_tr)
        vm = mlp.predict_proba(Xva_s)[:, 1]
        tm = mlp.predict_proba(Xte_s)[:, 1]
        rm = evaluate_binary(y_te, (tm >= 0.5).astype(int), tm)
        rm["val_eer"] = float(evaluate_binary(y_va, (vm >= 0.5).astype(int), vm)["eer"])
        results["mlp"][name] = rm
        print(f"  [MLP {name:32s}] Val EER={rm['val_eer']:4.2f}% | Test Acc={rm['accuracy_str']}% | Test EER={rm['eer_str']}% | AUC={rm['auc']:.2f}% | Spec@95={rm['spec_at_95_sens_str']}%", flush=True)

        # HGB
        hgb = HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.06, random_state=42)
        hgb.fit(Xtr, y_tr)
        vh = hgb.decision_function(Xva)
        th = hgb.decision_function(Xte)
        rh = evaluate_binary(y_te, (th >= 0).astype(int), th)
        rh["val_eer"] = float(evaluate_binary(y_va, (vh >= 0).astype(int), vh)["eer"])
        results["hgb"][name] = rh
        print(f"  [HGB {name:32s}] Val EER={rh['val_eer']:4.2f}% | Test Acc={rh['accuracy_str']}% | Test EER={rh['eer_str']}% | AUC={rh['auc']:.2f}% | Spec@95={rh['spec_at_95_sens_str']}%", flush=True)

    out_path = os.path.join(RES_DIR, "01_deepfake_fornorm_cleanwav_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
