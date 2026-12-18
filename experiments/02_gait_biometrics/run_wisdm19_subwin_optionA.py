"""
Study 2 (Option A): WISDM-19 Exact 2.5s Sub-Window + 10s Score-Averaging Protocol.

Matches the exact evaluation structure of Gil-Martin et al. (2020/2022, Tables 22-23):
  - Recordings are partitioned into non-overlapping 10-second evaluation windows (200 samples @ 20 Hz)
    and split into 10 contiguous temporal folds per subject (STRICT ZERO LEAKAGE across folds).
  - Inside each 10s window, 7 overlapping 2.5s sub-windows (50 samples, 50% overlap = step 25)
    are extracted strictly within the parent 10s window (never crossing train/test boundaries).
  - Evaluates Pure Pre-Signal SVM-RBF:
      1. SubWin-2.5s Avg: trained on 7x sub-windows (2.5s), evaluated by averaging 7 scores per 10s window.
      2. Multi-Scale (2.5s Avg + 10s): unbiased 50/50 average of SubWin-2.5s Avg and Full-10s scores.

License: Apache 2.0
"""

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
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
    PUBLISHED_SOTA,
    RESULTS_DIR,
    load_wisdm19_10s,
    make_contiguous_block_folds,
)


def split_10s_to_subwins(W_10s: np.ndarray, sub_len: int = 50, step: int = 25) -> np.ndarray:
    """From (M, 200, C) build (M, 7, 50, C) strictly inside each 10s parent window."""
    starts = list(range(0, W_10s.shape[1] - sub_len + 1, step))
    return np.stack([W_10s[:, st : st + sub_len, :] for st in starts], axis=1)


def _eval_single_fold(args):
    """Worker: run one zero-leakage fold for SubWin-2.5s Avg and Full-10s Pure Pre-Signal."""
    tr, te, W_10s, y_idx, fs, C, k_max = args
    n_sub = 7

    # 1. Full 10s Pure Pre-Signal
    cal_10 = fit_inertial_calibration(W_10s[tr], fs=fs)
    X10_tr = extract_presignal_inertial_batch(W_10s[tr], fs=fs, calibration=cal_10)
    X10_te = extract_presignal_inertial_batch(W_10s[te], fs=fs, calibration=cal_10)

    sel10 = SelectKBest(f_classif, k=min(k_max, X10_tr.shape[1]))
    sc10 = StandardScaler()
    X10_tr_s = sc10.fit_transform(sel10.fit_transform(X10_tr, y_idx[tr]))
    X10_te_s = sc10.transform(sel10.transform(X10_te))
    clf10 = SVC(C=C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
    clf10.fit(X10_tr_s, y_idx[tr])
    d10 = clf10.decision_function(X10_te_s)
    d10 = d10 / (np.std(d10) + 1e-8)

    # 2. Sub-windows 2.5s (7 per 10s window, 50% overlap, strictly inside parent 10s window)
    W_sub_tr = split_10s_to_subwins(W_10s[tr]).reshape(-1, 50, W_10s.shape[2])
    y_sub_tr = np.repeat(y_idx[tr], n_sub)
    W_sub_te = split_10s_to_subwins(W_10s[te]).reshape(-1, 50, W_10s.shape[2])

    cal_25 = fit_inertial_calibration(W_sub_tr, fs=fs)
    X25_tr = extract_presignal_inertial_batch(W_sub_tr, fs=fs, calibration=cal_25)
    X25_te = extract_presignal_inertial_batch(W_sub_te, fs=fs, calibration=cal_25)

    sel25 = SelectKBest(f_classif, k=min(k_max, X25_tr.shape[1]))
    sc25 = StandardScaler()
    X25_tr_s = sc25.fit_transform(sel25.fit_transform(X25_tr, y_sub_tr))
    X25_te_s = sc25.transform(sel25.transform(X25_te))
    clf25 = SVC(C=C, kernel="rbf", gamma="scale", decision_function_shape="ovr")
    clf25.fit(X25_tr_s, y_sub_tr)
    d25_raw = clf25.decision_function(X25_te_s)
    d25 = np.mean(d25_raw.reshape(len(te), n_sub, -1), axis=1)
    d25 = d25 / (np.std(d25) + 1e-8)

    return te, d10, d25


def evaluate_subwin_cv(W_10s, y_subj, folds, fs=20.0, C=8.0, k_max=320, n_workers=5):
    classes = np.unique(y_subj)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in y_subj], dtype=int)
    n_cls = len(classes)

    N = len(y_idx)
    eval_mask = np.zeros(N, dtype=bool)
    dec_10 = np.zeros((N, n_cls), dtype=np.float64)
    dec_25 = np.zeros((N, n_cls), dtype=np.float64)

    tasks = [(tr, te, W_10s, y_idx, fs, C, k_max) for tr, te in folds]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for te, d10, d25 in ex.map(_eval_single_fold, tasks):
            eval_mask[te] = True
            dec_10[te] = d10
            dec_25[te] = d25

    y_ev = y_idx[eval_mask]
    cls_arr = np.arange(n_cls)
    out = {"n_samples": int(len(y_ev)), "n_subjects": int(n_cls)}
    for name, mat in [
        ("full_10s", dec_10[eval_mask]),
        ("subwin_2p5s_avg", dec_25[eval_mask]),
        ("multiscale_2p5_10s", 0.5 * dec_25[eval_mask] + 0.5 * dec_10[eval_mask]),
    ]:
        preds = np.argmax(mat, axis=1)
        out[name] = evaluate_multiclass(y_ev, preds, y_proba=mat, classes=cls_arr)
    return out


def pair_phone_watch(Wp, sp, Ww, sw):
    Wp_l, Ww_l, y_l, a_l = [], [], [], []
    for s in sorted(set(np.unique(sp)) & set(np.unique(sw))):
        ip = np.where(sp == s)[0]
        iw = np.where(sw == s)[0]
        L = min(len(ip), len(iw))
        if L < 10:
            continue
        Wp_l.append(Wp[ip[:L]])
        Ww_l.append(Ww[iw[:L]])
        y_l.append(np.full(L, s, dtype=int))
        a_l.append(np.ones(L, dtype=int))
    return np.concatenate([np.vstack(Wp_l), np.vstack(Ww_l)], axis=2), np.concatenate(y_l), np.concatenate(a_l)


def main():
    t0 = time.perf_counter()
    print("=== STUDY 2 (OPTION A): WISDM-19 2.5s SUB-WINDOW + 10s SCORE AVERAGING ===", flush=True)

    Wp, ap, sp = load_wisdm19_10s(device="phone", win_len=200)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)

    results = {}
    scenarios = []
    for act_id, aname in [(1, "walking"), (2, "jogging"), (3, "stairs")]:
        mp, mw = (ap == act_id), (aw == act_id)
        scenarios.append((f"wisdm19_{aname}_phone", f"{aname.title()} (Phone)", Wp[mp], sp[mp], ap[mp], 320))
        scenarios.append((f"wisdm19_{aname}_watch", f"{aname.title()} (Watch)", Ww[mw], sw[mw], aw[mw], 320))
        W_all, y_all, a_all = pair_phone_watch(Wp[mp], sp[mp], Ww[mw], sw[mw])
        scenarios.append((f"wisdm19_{aname}_all", f"{aname.title()} (All)", W_all, y_all, a_all, 500))

    for idx, (key, title, W_s, y_s, a_s, k_max) in enumerate(scenarios, 1):
        ts = time.perf_counter()
        folds = make_contiguous_block_folds(y_s, a_s, n_folds=10, purge_gap=0)
        res = evaluate_subwin_cv(W_s, y_s, folds, fs=20.0, C=8.0, k_max=k_max, n_workers=5)
        results[key] = res
        gm = PUBLISHED_SOTA[key]["gil_martin_2020"]
        r25 = res["subwin_2p5s_avg"]
        rms = res["multiscale_2p5_10s"]
        dt = time.perf_counter() - ts
        eta = (len(scenarios) - idx) * ((time.perf_counter() - t0) / idx)
        print(
            f"[{idx}/9] {title:<18} | 2.5s-Avg: {r25['accuracy_str']}% / EER {r25['eer_str']}% | "
            f"MultiScale(2.5+10s): {rms['accuracy_str']}% / EER {rms['eer_str']}% | "
            f"Gil-Martin CNN: {gm['acc']:.2f}% / EER {gm['eer']:.2f}%  ({dt:.1f}s, ETA {eta:.0f}s)",
            flush=True,
        )

    out_json = os.path.join(RESULTS_DIR, "02_wisdm19_subwin_optionA_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Option A results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
