"""
Full Official FoR-norm Speech Deepfake Benchmark — ALL 69,300 WAV Files (16 kHz):
  - Training:   53,868 WAVs (26,941 real, 26,927 fake)
  - Validation: 10,798 WAVs ( 5,400 real,  5,398 fake)
  - Testing:     4,634 WAVs ( 2,264 real,  2,370 fake)  [unseen TTS vocoders]

Compares:
  1. MFCC + Delta + Delta-Delta (120 dims)
  2. Linear Dispersive Pre-Signal (gamma=0.0, alpha=+0.35, beta=-15.0) (57 dims, zero eps!)
  3. Linear Dispersive Pre-Signal (gamma=0.0, alpha=+0.35, beta=-20.0) (57 dims, zero eps!)
  4. 50/50 Late Fusions (PreSignal + MFCC)
Using both Random Forest (300 trees) and HistGradientBoostingClassifier (zero test leakage).

License: Apache 2.0
"""

from concurrent.futures import ProcessPoolExecutor
import glob
import json
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
import time
import warnings

import numpy as np
from scipy.io import wavfile
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "00_transform_theory_diagnostics"))

from presignal import wald_ci_95
from run_ablation_vs_raw import FORNORM_DIR, bin_metrics
from run_presignal_vs_mfcc import extract_mfcc_delta_speech
from run_wide_parameter_sweeps import extract_clean_features

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
SEG_LEN = 24000
EPS_DUMMY = np.array([[[1e-5]]], dtype=np.float64)  # unused when gamma = 0.0


def _process_chunk(args):
    """Worker: read a chunk of WAVs and extract PreSig(-15), PreSig(-20), and MFCC+d+dd in one pass."""
    files_labels = args
    W_list, y_list = [], []
    for path, lbl in files_labels:
        try:
            _, audio = wavfile.read(path)
            if audio.ndim > 1:
                audio = audio[:, 0]
            x = audio.astype(np.float64)
            x = x / (np.max(np.abs(x)) + 1e-8)
            if len(x) >= SEG_LEN:
                st = (len(x) - SEG_LEN) // 2
                seg = x[st : st + SEG_LEN]
            else:
                seg = np.pad(x, (0, SEG_LEN - len(x)))
            W_list.append(seg[:, None])
            y_list.append(lbl)
        except Exception:
            continue
    if not W_list:
        return None
    W = np.array(W_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)
    X_p15 = extract_clean_features(W, 16000.0, 0.0, 0.35, -15.0, EPS_DUMMY, 2.5, 12).astype(np.float32)
    X_p20 = extract_clean_features(W, 16000.0, 0.0, 0.35, -20.0, EPS_DUMMY, 2.5, 12).astype(np.float32)
    X_mfcc = extract_mfcc_delta_speech(W, 16000.0).astype(np.float32)
    return y, X_p15, X_p20, X_mfcc


def extract_split_parallel(split: str, chunk_size: int = 256, n_workers: int = 8):
    t0 = time.perf_counter()
    items = []
    for cls_name, lbl in [("real", 0), ("fake", 1)]:
        files = sorted(glob.glob(os.path.join(FORNORM_DIR, split, cls_name, "*.wav")))
        items.extend((f, lbl) for f in files)
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    ys, p15s, p20s, mfccs = [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for done_i, res in enumerate(ex.map(_process_chunk, chunks), 1):
            if res is not None:
                y, x15, x20, xm = res
                ys.append(y); p15s.append(x15); p20s.append(x20); mfccs.append(xm)
            if done_i % 40 == 0 or done_i == len(chunks):
                print(f"  [{split:10s}] {min(done_i * chunk_size, len(items)):6d}/{len(items)} WAVs ({time.perf_counter()-t0:.1f}s)", flush=True)
    return np.concatenate(ys), np.vstack(p15s), np.vstack(p20s), np.vstack(mfccs)


def main():
    t0 = time.perf_counter()
    print("=== FULL FoR-norm OFFICIAL BENCHMARK (ALL 69,300 WAVs @ 16 kHz) ===", flush=True)
    y_tr, P15_tr, P20_tr, M_tr = extract_split_parallel("training")
    y_va, P15_va, P20_va, M_va = extract_split_parallel("validation")
    y_te, P15_te, P20_te, M_te = extract_split_parallel("testing")
    print(f"\nLoaded & extracted ALL {len(y_tr)+len(y_va)+len(y_te):,} WAVs in {time.perf_counter()-t0:.1f}s!", flush=True)

    results = {
        "counts": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
        "models": {},
    }

    feat_sets = [
        ("MFCC_d_dd",           M_tr,   M_va,   M_te),
        ("PreSig_0_035_m15",    P15_tr, P15_va, P15_te),
        ("PreSig_0_035_m20",    P20_tr, P20_va, P20_te),
        ("PreSig_m15_m20_cat",  np.hstack([P15_tr, P20_tr]), np.hstack([P15_va, P20_va]), np.hstack([P15_te, P20_te])),
    ]

    for clf_name in ("RF300", "HGB"):
        print(f"\n--- Classifier: {clf_name} ---", flush=True)
        probs = {}
        for name, Xtr, Xva, Xte in feat_sets:
            tc = time.perf_counter()
            if clf_name == "RF300":
                clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=8)
            else:
                clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=42)
            clf.fit(Xtr, y_tr)
            pv = clf.predict_proba(Xva)[:, 1]
            pt = clf.predict_proba(Xte)[:, 1]
            probs[name] = (pv, pt)
            mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
            mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
            key = f"{clf_name}_{name}"
            results["models"][key] = {"dims": int(Xtr.shape[1]), "val": mv, "test": mt}
            print(
                f"  {key:<28} ({Xtr.shape[1]:3d}d, {time.perf_counter()-tc:4.1f}s) | "
                f"Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | "
                f"AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:5.1f}%",
                flush=True,
            )

        for fname, a, b in [
            ("Fusion_m15+MFCC",    "PreSig_0_035_m15",   "MFCC_d_dd"),
            ("Fusion_m20+MFCC",    "PreSig_0_035_m20",   "MFCC_d_dd"),
            ("Fusion_m15m20+MFCC", "PreSig_m15_m20_cat", "MFCC_d_dd"),
        ]:
            pv = 0.5 * probs[a][0] + 0.5 * probs[b][0]
            pt = 0.5 * probs[a][1] + 0.5 * probs[b][1]
            mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
            mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
            key = f"{clf_name}_{fname}"
            results["models"][key] = {"val": mv, "test": mt}
            print(
                f"  {key:<28}               | "
                f"Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | "
                f"AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:5.1f}%",
                flush=True,
            )

    out_json = os.path.join(RESULTS_DIR, "01_fornorm_69300_full_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Full 69,300-audio FoR-norm results in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
