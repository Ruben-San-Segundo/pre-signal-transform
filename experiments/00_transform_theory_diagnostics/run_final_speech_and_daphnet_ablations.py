"""
Final Paper Ablation Tables — Domain 1 (FoR-norm ALL 69,300 WAVs) & Domain 2A (Daphnet FoG LOSO):
Completes all missing ablation controls on the exact unified RF-300 architecture (57 dims/ch):
  1. Speech FoR-norm (ALL 69,300 WAVs):
       - RAW (0, 0, 0) + Q1_Crest_Top50%          [proves transform gain over raw waveform]
       - No-Phase (0, +0.35, 0) + Q1_Crest_Top50% [proves quadratic phase beta=-15 gain]
       - Wrong-Sign (0, +0.35, +15) + Q1_Crest    [proves causal sign asymmetry on all 69.3k!]
       - Q4_Consensus_Top50% (0, +0.35, -15)      [completes Blind vs Q1_Crest vs Q4_Consensus]
  2. Parkinson Daphnet FoG (LOSO 8 patients, RF-300):
       - MFCC + Delta + Delta-Delta
       - RAW (0, 0, 0)
       - No-Phase (0, +0.35, 0)
       - Wrong-Sign (0, +0.35, +20)
       - PreSig (0, +0.35, -20) Blind
       - PreSig (0, +0.35, -20) + Q1_Crest_Top50%
       - PreSig (0, +0.35, -20) + Q4_Consensus_Top50%
       - Fusion 50/50 (PreSig Q4 + MFCC)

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
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))

from presignal import wald_ci_95
from run_ablation_vs_raw import FORNORM_DIR, bin_metrics
from run_daphnet_fog_loso import load_daphnet_fog, smooth_session_scores
from run_presignal_vs_mfcc import extract_mfcc_delta_inertial
from run_quality_gated_aggregation_3domains import extract_quality_filtered_features
from run_wide_parameter_sweeps import extract_clean_features

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
SEG_LEN = 24000
EPS_DUMMY = np.array([[[1e-5]]], dtype=np.float64)


def _extract_speech_chunk_abl(files_labels):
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
    # 4 ablation controls on ALL 69,300 WAVs in one single disk pass!
    X_raw = extract_clean_features(W, 16000.0, 0.0, 0.0, 0.0, EPS_DUMMY, 2.5, 12).astype(np.float32)
    X_b0 = extract_quality_filtered_features(W, 16000.0, 0.0, 2.5, 24, mode="Q1_crest", keep_frac=0.5).astype(np.float32)
    X_bp15 = extract_quality_filtered_features(W, 16000.0, +15.0, 2.5, 24, mode="Q1_crest", keep_frac=0.5).astype(np.float32)
    X_q4 = extract_quality_filtered_features(W, 16000.0, -15.0, 2.5, 24, mode="Q4_cons", keep_frac=0.5).astype(np.float32)
    return y, X_raw, X_b0, X_bp15, X_q4


def extract_speech_abl_split(split: str, chunk_size: int = 256, n_workers: int = 8):
    t0 = time.perf_counter()
    items = []
    for cls_name, lbl in [("real", 0), ("fake", 1)]:
        files = sorted(glob.glob(os.path.join(FORNORM_DIR, split, cls_name, "*.wav")))
        items.extend((f, lbl) for f in files)
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    ys, raws, b0s, bp15s, q4s = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for done_i, res in enumerate(ex.map(_extract_speech_chunk_abl, chunks), 1):
            if res is not None:
                y, xr, xb0, xbp, xq4 = res
                ys.append(y); raws.append(xr); b0s.append(xb0); bp15s.append(xbp); q4s.append(xq4)
            if done_i % 60 == 0 or done_i == len(chunks):
                print(f"  [{split:10s}] {min(done_i * chunk_size, len(items)):6d}/{len(items)} WAVs ({time.perf_counter()-t0:.1f}s)", flush=True)
    return np.concatenate(ys), np.vstack(raws), np.vstack(b0s), np.vstack(bp15s), np.vstack(q4s)


def main():
    t0 = time.perf_counter()
    results = {}

    # =========================================================================
    # 1. SPEECH FoR-norm (ALL 69,300 WAVs) — ABLATION CONTROLS (RF-300)
    # =========================================================================
    print("=== 1. SPEECH FoR-norm (ALL 69,300 WAVs) — ABLATION CONTROLS (RF-300) ===", flush=True)
    y_tr, R_tr, B0_tr, BP_tr, Q4_tr = extract_speech_abl_split("training")
    y_va, R_va, B0_va, BP_va, Q4_va = extract_speech_abl_split("validation")
    y_te, R_te, B0_te, BP_te, Q4_te = extract_speech_abl_split("testing")

    res_s = {}
    for name, Xtr, Xva, Xte in [
        ("RAW_0_0_0_Blind",          R_tr,  R_va,  R_te),
        ("NoPhase_0_035_0_Q1Crest",  B0_tr, B0_va, B0_te),
        ("WrongSign_0_035_p15_Q1",   BP_tr, BP_va, BP_te),
        ("PreSig_0_035_m15_Q4Cons",  Q4_tr, Q4_va, Q4_te),
    ]:
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=8).fit(Xtr, y_tr)
        mv = bin_metrics(y_va, rf.predict_proba(Xva)[:, 1])
        mt = bin_metrics(y_te, rf.predict_proba(Xte)[:, 1])
        mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
        res_s[name] = {"dims": int(Xtr.shape[1]), "val": mv, "test": mt}
        print(f"  {name:<26} ({Xtr.shape[1]:2d}d) | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:5.1f}%", flush=True)
    results["speech_69300_ablations"] = res_s

    # =========================================================================
    # 2. PARKINSON DAPHNET FoG (LOSO 8 PATIENTS, RF-300) — COMPLETE ABLATION
    # =========================================================================
    print("\n=== 2. PARKINSON DAPHNET FoG (LOSO 8 PATIENTS, RF-300) — COMPLETE ABLATION ===", flush=True)
    td = time.perf_counter()
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    splits_d = [(np.where(s_d != pid)[0], np.where(s_d == pid)[0]) for pid in patients]

    Xm_d = extract_mfcc_delta_inertial(W_d, fs=64.0, frame_s=1.0, n_ceps=10)
    mats_d = {
        "MFCC_d_dd":               Xm_d,
        "RAW_0_0_0":               extract_clean_features(W_d, 64.0, 0.0, 0.0, 0.0, EPS_DUMMY, 320.0, 4),
        "NoPhase_0_035_0":         extract_quality_filtered_features(W_d, 64.0, 0.0, 320.0, 8, mode="Q4_cons", keep_frac=0.5),
        "WrongSign_0_035_p20":     extract_quality_filtered_features(W_d, 64.0, +20.0, 320.0, 8, mode="Q4_cons", keep_frac=0.5),
        "PreSig_m20_Blind":        extract_quality_filtered_features(W_d, 64.0, -20.0, 320.0, 4, mode="blind"),
        "PreSig_m20_Q1Crest":      extract_quality_filtered_features(W_d, 64.0, -20.0, 320.0, 8, mode="Q1_crest", keep_frac=0.5),
        "PreSig_m20_Q4Cons":       extract_quality_filtered_features(W_d, 64.0, -20.0, 320.0, 8, mode="Q4_cons", keep_frac=0.5),
    }

    keys_d = list(mats_d.keys()) + ["Fusion_Q4Cons+MFCC"]
    d_m = {k: {"auc": [], "eer": [], "spec95": []} for k in keys_d}
    for tr, te in splits_d:
        p_fold = {}
        for k, Xmat in mats_d.items():
            rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=42, n_jobs=8).fit(Xmat[tr], y_d[tr])
            p_fold[k] = smooth_session_scores(rf.predict_proba(Xmat[te])[:, 1], sess_d[te], win=3)
        p_fold["Fusion_Q4Cons+MFCC"] = 0.5 * p_fold["PreSig_m20_Q4Cons"] + 0.5 * p_fold["MFCC_d_dd"]
        for k, pr in p_fold.items():
            m = bin_metrics(y_d[te], pr)
            for mk in m:
                d_m[k][mk].append(m[mk])

    res_d = {}
    for k in keys_d:
        r = {mk: float(np.mean(d_m[k][mk])) for mk in ["auc", "eer", "spec95"]}
        if k in mats_d:
            r["dims"] = int(mats_d[k].shape[1])
        res_d[k] = r
        dstr = f"({r['dims']:3d}d)" if "dims" in r else "      "
        print(f"  {k:<26} {dstr} | Mean LOSO AUC={r['auc']:.2f}% | EER={r['eer']:5.2f}% | Spec@95={r['spec95']:.2f}%", flush=True)
    results["daphnet_rf300_ablations"] = res_d
    print(f"  [Daphnet done in {time.perf_counter()-td:.1f}s]", flush=True)

    out_json = os.path.join(RESULTS_DIR, "00_final_speech69k_and_daphnet_ablations.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Final Speech & Daphnet ablations in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
