"""
Full 69,300-Audio FoR-norm Evaluation of In-Place Quality-Filtered Linear Pre-Signal (Q1_Crest_Top50%)
+ WISDM-19 Watch (Walking & Stairs, 10-fold 2.5s-Avg) Evaluation of Q4_Consensus_Top50%.

Zero data leakage, exact 57 dims/channel (no extra feature bloat), 100% linear dispersive operator
(gamma=0.0, alpha=+0.35, beta*).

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
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))

from presignal import evaluate_multiclass, wald_ci_95
from run_ablation_vs_raw import FORNORM_DIR, bin_metrics
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_presignal_vs_mfcc import extract_mfcc_delta_speech
from run_quality_gated_aggregation_3domains import extract_quality_filtered_features
from run_wisdm19_subwin_optionA import split_10s_to_subwins

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
SEG_LEN = 24000


def _process_speech_chunk(files_labels):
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
    X_q15 = extract_quality_filtered_features(W, 16000.0, -15.0, 2.5, 24, mode="Q1_crest", keep_frac=0.5).astype(np.float32)
    X_q20 = extract_quality_filtered_features(W, 16000.0, -20.0, 2.5, 24, mode="Q1_crest", keep_frac=0.5).astype(np.float32)
    X_mfcc = extract_mfcc_delta_speech(W, 16000.0).astype(np.float32)
    return y, X_q15, X_q20, X_mfcc


def extract_speech_split(split: str, chunk_size: int = 256, n_workers: int = 8):
    t0 = time.perf_counter()
    items = []
    for cls_name, lbl in [("real", 0), ("fake", 1)]:
        files = sorted(glob.glob(os.path.join(FORNORM_DIR, split, cls_name, "*.wav")))
        items.extend((f, lbl) for f in files)
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    ys, q15s, q20s, mfccs = [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for done_i, res in enumerate(ex.map(_process_speech_chunk, chunks), 1):
            if res is not None:
                y, x15, x20, xm = res
                ys.append(y); q15s.append(x15); q20s.append(x20); mfccs.append(xm)
            if done_i % 50 == 0 or done_i == len(chunks):
                print(f"  [{split:10s}] {min(done_i * chunk_size, len(items)):6d}/{len(items)} WAVs ({time.perf_counter()-t0:.1f}s)", flush=True)
    return np.concatenate(ys), np.vstack(q15s), np.vstack(q20s), np.vstack(mfccs)


def _eval_wisdm_fold(args):
    tr, te, X_sub, y_idx, n_sub = args
    X_tr = X_sub[tr].reshape(-1, X_sub.shape[2])
    y_tr = np.repeat(y_idx[tr], n_sub)
    X_te = X_sub[te].reshape(-1, X_sub.shape[2])
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1).fit(X_tr, y_tr)
    return te, np.mean(rf.predict_proba(X_te).reshape(len(te), n_sub, -1), axis=1)


def main():
    t0 = time.perf_counter()
    results = {}

    # 1. FULL FoR-norm 69,300 WAVs with Q1_Crest_Top50%
    print("=== 1. FULL FoR-norm (69,300 WAVs) — Q1_Crest_Top50% Linear Pre-Signal ===", flush=True)
    y_tr, Q15_tr, Q20_tr, M_tr = extract_speech_split("training")
    y_va, Q15_va, Q20_va, M_va = extract_speech_split("validation")
    y_te, Q15_te, Q20_te, M_te = extract_speech_split("testing")

    res_s = {}
    feat_sets = [
        ("MFCC_d_dd",          M_tr,   M_va,   M_te),
        ("Q1Crest_m15",        Q15_tr, Q15_va, Q15_te),
        ("Q1Crest_m20",        Q20_tr, Q20_va, Q20_te),
        ("Q1Crest_m15_m20",    np.hstack([Q15_tr, Q20_tr]), np.hstack([Q15_va, Q20_va]), np.hstack([Q15_te, Q20_te])),
    ]
    all_probs = {}
    for clf_name in ("RF300", "HGB"):
        print(f"\n  --- Classifier: {clf_name} ---", flush=True)
        probs = {}
        for name, Xtr, Xva, Xte in feat_sets:
            if clf_name == "RF300":
                clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=8)
            else:
                clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=42)
            clf.fit(Xtr, y_tr)
            pv, pt = clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1]
            probs[name] = (pv, pt)
            all_probs[f"{clf_name}_{name}"] = (pv, pt)
            mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
            mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
            res_s[f"{clf_name}_{name}"] = {"dims": int(Xtr.shape[1]), "val": mv, "test": mt}
            print(f"    {clf_name}_{name:<18} ({Xtr.shape[1]:3d}d) | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:5.1f}%", flush=True)

        for fname, a, b in [("Fusion_Q15+MFCC", "Q1Crest_m15", "MFCC_d_dd"), ("Fusion_Q1520+MFCC", "Q1Crest_m15_m20", "MFCC_d_dd")]:
            pv = 0.5 * probs[a][0] + 0.5 * probs[b][0]
            pt = 0.5 * probs[a][1] + 0.5 * probs[b][1]
            mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
            mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
            res_s[f"{clf_name}_{fname}"] = {"val": mv, "test": mt}
            print(f"    {clf_name}_{fname:<18}        | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:5.1f}%", flush=True)

    # Cross-family fusion: RF300(Q1Crest) + HGB(MFCC)
    pv = 0.5 * all_probs["RF300_Q1Crest_m15_m20"][0] + 0.5 * all_probs["HGB_MFCC_d_dd"][0]
    pt = 0.5 * all_probs["RF300_Q1Crest_m15_m20"][1] + 0.5 * all_probs["HGB_MFCC_d_dd"][1]
    mv, mt = bin_metrics(y_va, pv), bin_metrics(y_te, pt)
    mt["eer_ci95"] = wald_ci_95(mt["eer"], len(y_te))
    res_s["Fusion_RF_Q1Crest+HGB_MFCC"] = {"val": mv, "test": mt}
    print(f"    {'RF_Q1Crest + HGB_MFCC':<24}        | Val EER={mv['eer']:5.2f}% | Test EER={mt['eer']:5.2f} ± {mt['eer_ci95']:.2f}% | AUC={mt['auc']:.2f}% | Spec@95={mt['spec95']:5.1f}%", flush=True)
    results["fornorm_69300_q1crest"] = res_s

    # 2. WISDM-19 Watch (Walking & Stairs, 10-fold 2.5s-Avg) with Q4_Consensus_Top50%
    print("\n=== 2. WISDM-19 WATCH (10-FOLD 2.5s-AVG, RF-300) — Q4_Consensus_Top50% ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    res_w = {}
    n_sub = 7
    for aname, acode in [("walking_watch", 1), ("jogging_watch", 2), ("stairs_watch", 3)]:
        mw = aw == acode
        W_10s, y_subj, a_arr = Ww[mw], sw[mw], aw[mw]
        folds = make_contiguous_block_folds(y_subj, a_arr, n_folds=10, purge_gap=0)
        classes = np.unique(y_subj)
        c_map = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
        n_cls = len(classes)

        W_sub = split_10s_to_subwins(W_10s).reshape(-1, 50, W_10s.shape[2])
        X_sub = extract_quality_filtered_features(W_sub, 20.0, -6.0, 450.0, k_pool=8, mode="Q4_cons", keep_frac=0.5).astype(np.float32)
        X_sub = X_sub.reshape(len(y_idx), n_sub, -1)

        prob = np.zeros((len(y_idx), n_cls), dtype=np.float64)
        emask = np.zeros(len(y_idx), dtype=bool)
        with ProcessPoolExecutor(max_workers=5) as ex:
            for te, pr in ex.map(_eval_wisdm_fold, [(tr, te, X_sub, y_idx, n_sub) for tr, te in folds]):
                emask[te] = True
                prob[te] = pr
        r = evaluate_multiclass(y_idx[emask], np.argmax(prob[emask], axis=1), y_proba=prob[emask], classes=np.arange(n_cls))
        res_w[aname] = r
        print(f"  {aname:<16} (Q4_Cons) | Acc={r['accuracy_str']}% | EER={r['eer_str']}% | AUC={r['auc']:.2f}%", flush=True)
    results["wisdm_watch_q4cons"] = res_w

    out_json = os.path.join(RESULTS_DIR, "01_fornorm_69300_q1crest_and_wisdm_q4.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Results in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
