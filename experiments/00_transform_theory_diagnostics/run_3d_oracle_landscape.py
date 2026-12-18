"""
3D Parameter Landscape & Oracle Ceiling Study for the Global Pre-Signal Transform T_{gamma,alpha,beta}
Across All 3 Domains:
  1. Speech Deepfake (FoR-norm official, 16 kHz, 4000 train -> 2000 test)
  2. Parkinson Daphnet FoG (64 Hz, strict LOSO 8 patients)
  3. Gait Biometrics (WISDM-19 Walking Watch, 51 subjects, 20 Hz, 5-fold contiguous CV)

Purpose (Diagnostic Upper Bound):
  Searches a full 3D coarse grid (5 x 5 x 5 = 125 points) over:
    gamma in [-1.0, -0.5, 0.0, +0.5, +1.0]
    alpha in [-0.75, 0.0, +0.35, +0.75, +1.50]
    beta  in [-12.0, -6.0, 0.0, +6.0, +12.0]
  followed by a local 3 x 3 x 3 = 27-point fine refinement around the best coarse basin,
  using the SAME fixed (gamma, alpha, beta) for both train and test.
  Finally re-verifies the Top-1 Oracle point with the exact benchmark RF & per-fold eps,
  and checks the best single UNIVERSAL (gamma, alpha, beta) across all 3 domains.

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
from run_presignal_vs_mfcc import extract_mfcc_delta_inertial, extract_mfcc_delta_speech
from run_transform_diagnostics import fit_eps_abs
from run_wide_parameter_sweeps import extract_clean_features

RESULTS_DIR = os.path.join(REPO_ROOT, "results")

G_COARSE = [-1.0, -0.5, 0.0, 0.5, 1.0]
A_COARSE = [-0.75, 0.0, 0.35, 0.75, 1.50]
B_COARSE = [-12.0, -6.0, 0.0, 6.0, 12.0]


def make_fine_grid(g0: float, a0: float, b0: float) -> list[tuple[float, float, float]]:
    gs = [round(g0 - 0.25, 3), round(g0, 3), round(g0 + 0.25, 3)]
    as_ = [round(a0 - 0.25, 3), round(a0, 3), round(a0 + 0.25, 3)]
    bs = [round(b0 - 3.0, 3), round(b0, 3), round(b0 + 3.0, 3)]
    return [(g, a, b) for g in gs for a in as_ for b in bs]


def main():
    t0 = time.perf_counter()
    coarse_pts = [(g, a, b) for g in G_COARSE for a in A_COARSE for b in B_COARSE]
    results = {}

    # =========================================================================
    # 1. SPEECH DEEPFAKE (FoR-norm, 4000 train -> 2000 test)
    # =========================================================================
    print("=== 1. SPEECH DEEPFAKE (FoR-norm) — 125 Coarse + 27 Fine 3D Grid ===", flush=True)
    ts = time.perf_counter()
    W_tr, y_tr = load_fornorm_subset("training", 2000)
    W_te, y_te = load_fornorm_subset("testing", 1000)
    eps_s = np.percentile(np.max(np.abs(np.fft.rfft(W_tr - np.mean(W_tr, axis=1, keepdims=True), axis=1)), axis=1, keepdims=True), 25.0, axis=0, keepdims=True) * 0.1 + 1e-5
    Xm_tr, Xm_te = extract_mfcc_delta_speech(W_tr, 16000.0), extract_mfcc_delta_speech(W_te, 16000.0)
    pm_s = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=8).fit(Xm_tr, y_tr).predict_proba(Xm_te)[:, 1]

    # Fast 125-point coarse scan on balanced 1000 train -> 1000 test (3x faster, preserves 3D landscape),
    # then full 4000 -> 2000 verification on Top-5 + 27-point local fine grid!
    idx_tr_fast = np.concatenate([np.where(y_tr == 0)[0][:500], np.where(y_tr == 1)[0][:500]])
    idx_te_fast = np.concatenate([np.where(y_te == 0)[0][:500], np.where(y_te == 1)[0][:500]])
    W_tr_f, y_tr_f = W_tr[idx_tr_fast], y_tr[idx_tr_fast]
    W_te_f, y_te_f = W_te[idx_te_fast], y_te[idx_te_fast]

    def eval_speech(g, a, b, n_trees=150, fast=False):
        if fast:
            Xtr = extract_clean_features(W_tr_f, 16000.0, g, a, b, eps_s, 2.5, 12)
            Xte = extract_clean_features(W_te_f, 16000.0, g, a, b, eps_s, 2.5, 12)
            rf = RandomForestClassifier(n_estimators=n_trees, random_state=42, n_jobs=8).fit(Xtr, y_tr_f)
            pr = rf.predict_proba(Xte)[:, 1]
            return bin_metrics(y_te_f, pr), pr
        Xtr = extract_clean_features(W_tr, 16000.0, g, a, b, eps_s, 2.5, 12)
        Xte = extract_clean_features(W_te, 16000.0, g, a, b, eps_s, 2.5, 12)
        rf = RandomForestClassifier(n_estimators=n_trees, random_state=42, n_jobs=8).fit(Xtr, y_tr)
        pr = rf.predict_proba(Xte)[:, 1]
        m = bin_metrics(y_te, pr)
        return m, pr

    s_grid = {}
    for idx, (g, a, b) in enumerate(coarse_pts):
        m, _ = eval_speech(g, a, b, n_trees=120, fast=True)
        s_grid[(g, a, b)] = m
        if (idx + 1) % 25 == 0:
            best_so_far = min(s_grid.items(), key=lambda kv: kv[1]["eer"])
            print(f"  [Speech {idx+1:3d}/125 | {time.perf_counter()-ts:5.1f}s] best so far: {best_so_far[0]} -> EER={best_so_far[1]['eer']:.2f}% AUC={best_so_far[1]['auc']:.2f}%", flush=True)

    best_c = min(s_grid.items(), key=lambda kv: kv[1]["eer"])[0]
    fine_s = {}
    for g, a, b in make_fine_grid(*best_c):
        m, _ = eval_speech(g, a, b, n_trees=120, fast=True)
        fine_s[(g, a, b)] = m
        s_grid[(g, a, b)] = m

    # Re-evaluate Top-5 candidates on FULL 4000 -> 2000 with 300 trees!
    cand_top5 = [th for th, _ in sorted(s_grid.items(), key=lambda kv: kv[1]["eer"])[:5]]
    full_top5_s = []
    best_th_s, m_best_s, pr_best_s = None, None, None
    for th in cand_top5:
        m_f, pr_f = eval_speech(*th, n_trees=300, fast=False)
        m_f["eer_ci95"] = wald_ci_95(m_f["eer"], len(y_te))
        full_top5_s.append((th, m_f))
        if m_best_s is None or m_f["eer"] < m_best_s["eer"]:
            best_th_s, m_best_s, pr_best_s = th, m_f, pr_f
    top5_s = sorted(full_top5_s, key=lambda kv: kv[1]["eer"])
    m_fus_s = bin_metrics(y_te, 0.5 * pr_best_s + 0.5 * pm_s)
    m_fus_s["eer_ci95"] = wald_ci_95(m_fus_s["eer"], len(y_te))

    print("  Top-5 Speech 3D Oracle (FULL 4000->2000, 300 trees):", flush=True)
    for th, m in top5_s:
        print(f"    theta={th} -> EER={m['eer']:5.2f}% | AUC={m['auc']:.2f}% | Spec@95={m['spec95']:.1f}%", flush=True)
    print(f"  >> VERIFIED ORACLE (300 trees) theta={best_th_s}: EER={m_best_s['eer']:.2f} ± {m_best_s['eer_ci95']:.2f}% | AUC={m_best_s['auc']:.2f}% | Spec@95={m_best_s['spec95']:.1f}%", flush=True)
    print(f"  >> ORACLE + MFCC (50/50): EER={m_fus_s['eer']:.2f} ± {m_fus_s['eer_ci95']:.2f}% | AUC={m_fus_s['auc']:.2f}% | Spec@95={m_fus_s['spec95']:.1f}%", flush=True)
    results["speech_fornorm"] = {
        "top5": [{"theta": list(th), **m} for th, m in top5_s],
        "verified_oracle": {"theta": list(best_th_s), **m_best_s},
        "verified_oracle_plus_mfcc": m_fus_s,
        "coarse_grid": {f"{g},{a},{b}": s_grid[(g, a, b)] for (g, a, b) in coarse_pts},
    }
    print(f"  [Speech done in {time.perf_counter() - ts:.1f}s]", flush=True)

    # =========================================================================
    # 2. PARKINSON DAPHNET FoG (64 Hz, STRICT LOSO 8 PATIENTS)
    # =========================================================================
    print("\n=== 2. PARKINSON DAPHNET FoG (LOSO 8 pat) — 125 Coarse + 27 Fine 3D Grid ===", flush=True)
    td = time.perf_counter()
    W_d, y_d, s_d, sess_d = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(s_d).tolist())
    eps_d_glob = fit_eps_abs(W_d)
    Xm_d = extract_mfcc_delta_inertial(W_d, fs=64.0, frame_s=1.0, n_ceps=10)
    splits_d = [(np.where(s_d != pid)[0], np.where(s_d == pid)[0]) for pid in patients]

    def eval_daphnet_fast(g, a, b, n_trees=120):
        Xd = extract_clean_features(W_d, 64.0, g, a, b, eps_d_glob, 320.0, 4)
        aucs, eers, s95s = [], [], []
        for tr, te in splits_d:
            rf = RandomForestClassifier(n_estimators=n_trees, class_weight="balanced_subsample", random_state=42, n_jobs=8).fit(Xd[tr], y_d[tr])
            pr = smooth_session_scores(rf.predict_proba(Xd[te])[:, 1], sess_d[te], win=3)
            m = bin_metrics(y_d[te], pr)
            aucs.append(m["auc"]); eers.append(m["eer"]); s95s.append(m["spec95"])
        return {"auc": float(np.mean(aucs)), "eer": float(np.mean(eers)), "spec95": float(np.mean(s95s))}

    d_grid = {}
    for idx, (g, a, b) in enumerate(coarse_pts):
        d_grid[(g, a, b)] = eval_daphnet_fast(g, a, b, n_trees=120)
        if (idx + 1) % 25 == 0:
            best_so_far = min(d_grid.items(), key=lambda kv: kv[1]["eer"])
            print(f"  [Daphnet {idx+1:3d}/125 | {time.perf_counter()-td:5.1f}s] best so far: {best_so_far[0]} -> EER={best_so_far[1]['eer']:.2f}% AUC={best_so_far[1]['auc']:.2f}%", flush=True)

    best_cd = min(d_grid.items(), key=lambda kv: kv[1]["eer"])[0]
    for g, a, b in make_fine_grid(*best_cd):
        if (g, a, b) not in d_grid:
            d_grid[(g, a, b)] = eval_daphnet_fast(g, a, b, n_trees=120)

    top5_d = sorted(d_grid.items(), key=lambda kv: kv[1]["eer"])[:5]
    best_th_d = top5_d[0][0]

    # Exact zero-leakage per-fold eps verification with 250 trees + Fusion with MFCC
    aucs_o, eers_o, s95_o = [], [], []
    aucs_f, eers_f, s95_f = [], [], []
    for tr, te in splits_d:
        eps_tr = fit_eps_abs(W_d[tr])
        Xp_tr = extract_clean_features(W_d[tr], 64.0, *best_th_d, eps_tr, 320.0, 4)
        Xp_te = extract_clean_features(W_d[te], 64.0, *best_th_d, eps_tr, 320.0, 4)
        rf_p = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=8).fit(Xp_tr, y_d[tr])
        rf_m = RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample", random_state=42, n_jobs=8).fit(Xm_d[tr], y_d[tr])
        pp = smooth_session_scores(rf_p.predict_proba(Xp_te)[:, 1], sess_d[te], win=3)
        pm = smooth_session_scores(rf_m.predict_proba(Xm_d[te])[:, 1], sess_d[te], win=3)
        mo = bin_metrics(y_d[te], pp)
        mf = bin_metrics(y_d[te], 0.5 * pp + 0.5 * pm)
        aucs_o.append(mo["auc"]); eers_o.append(mo["eer"]); s95_o.append(mo["spec95"])
        aucs_f.append(mf["auc"]); eers_f.append(mf["eer"]); s95_f.append(mf["spec95"])

    m_best_d = {"auc": float(np.mean(aucs_o)), "eer": float(np.mean(eers_o)), "spec95": float(np.mean(s95_o))}
    m_fus_d = {"auc": float(np.mean(aucs_f)), "eer": float(np.mean(eers_f)), "spec95": float(np.mean(s95_f))}
    print("  Top-5 Daphnet 3D Oracle (120 trees):", flush=True)
    for th, m in top5_d:
        print(f"    theta={th} -> EER={m['eer']:5.2f}% | AUC={m['auc']:.2f}% | Spec@95={m['spec95']:.2f}%", flush=True)
    print(f"  >> VERIFIED ORACLE (250 trees, per-fold eps) theta={best_th_d}: AUC={m_best_d['auc']:.2f}% | EER={m_best_d['eer']:.2f}% | Spec@95={m_best_d['spec95']:.2f}%", flush=True)
    print(f"  >> ORACLE + MFCC (50/50): AUC={m_fus_d['auc']:.2f}% | EER={m_fus_d['eer']:.2f}% | Spec@95={m_fus_d['spec95']:.2f}%", flush=True)
    results["daphnet_fog"] = {
        "top5": [{"theta": list(th), **m} for th, m in top5_d],
        "verified_oracle": {"theta": list(best_th_d), **m_best_d},
        "verified_oracle_plus_mfcc": m_fus_d,
        "coarse_grid": {f"{g},{a},{b}": d_grid[(g, a, b)] for (g, a, b) in coarse_pts},
    }
    print(f"  [Daphnet done in {time.perf_counter() - td:.1f}s]", flush=True)

    # =========================================================================
    # 3. GAIT BIOMETRICS (WISDM-19 Walking Watch, 51 subj, 5-fold CV)
    # =========================================================================
    print("\n=== 3. GAIT BIOMETRICS (WISDM-19 Watch) — 125 Coarse + 27 Fine 3D Grid ===", flush=True)
    tw = time.perf_counter()
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    m_w = aw == 1
    Ww, aw, sw = Ww[m_w], aw[m_w], sw[m_w]
    folds = make_contiguous_block_folds(sw, aw, n_folds=5, purge_gap=0)
    classes = np.unique(sw)
    c_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c_map[c] for c in sw], dtype=int)
    n_cls = len(classes)
    eps_w_glob = fit_eps_abs(Ww)
    Xm_w = extract_mfcc_delta_inertial(Ww, fs=20.0, frame_s=2.0, n_ceps=10)
    emask = np.zeros(len(y_idx), dtype=bool)
    for _, te in folds:
        emask[te] = True
    y_ev = y_idx[emask]

    def eval_wisdm_fast(g, a, b, n_trees=150):
        Xw = extract_clean_features(Ww, 20.0, g, a, b, eps_w_glob, 450.0, 6)
        pr_all = np.zeros((len(y_idx), n_cls))
        for tr, te in folds:
            rf = RandomForestClassifier(n_estimators=n_trees, random_state=42, n_jobs=8).fit(Xw[tr], y_idx[tr])
            pr_all[te] = rf.predict_proba(Xw[te])
        mat = pr_all[emask]
        r = evaluate_multiclass(y_ev, np.argmax(mat, axis=1), y_proba=mat, classes=np.arange(n_cls))
        return {"accuracy": float(r["accuracy"]), "eer": float(r["eer"]), "auc": float(r["auc"])}

    w_grid = {}
    for idx, (g, a, b) in enumerate(coarse_pts):
        w_grid[(g, a, b)] = eval_wisdm_fast(g, a, b, n_trees=150)
        if (idx + 1) % 25 == 0:
            best_so_far = max(w_grid.items(), key=lambda kv: kv[1]["accuracy"])
            print(f"  [WISDM {idx+1:3d}/125 | {time.perf_counter()-tw:5.1f}s] best so far: {best_so_far[0]} -> Acc={best_so_far[1]['accuracy']:.2f}% EER={best_so_far[1]['eer']:.2f}%", flush=True)

    best_cw = max(w_grid.items(), key=lambda kv: kv[1]["accuracy"])[0]
    for g, a, b in make_fine_grid(*best_cw):
        if (g, a, b) not in w_grid:
            w_grid[(g, a, b)] = eval_wisdm_fast(g, a, b, n_trees=150)

    top5_w = sorted(w_grid.items(), key=lambda kv: -kv[1]["accuracy"])[:5]
    best_th_w = top5_w[0][0]

    # Exact verification with 250 trees + per-fold eps + Fusion with MFCC
    po_w = np.zeros((len(y_idx), n_cls))
    pm_w = np.zeros((len(y_idx), n_cls))
    for tr, te in folds:
        eps_tr = fit_eps_abs(Ww[tr])
        Xp_tr = extract_clean_features(Ww[tr], 20.0, *best_th_w, eps_tr, 450.0, 6)
        Xp_te = extract_clean_features(Ww[te], 20.0, *best_th_w, eps_tr, 450.0, 6)
        po_w[te] = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=8).fit(Xp_tr, y_idx[tr]).predict_proba(Xp_te)
        pm_w[te] = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=8).fit(Xm_w[tr], y_idx[tr]).predict_proba(Xm_w[te])

    r_best_w = evaluate_multiclass(y_ev, np.argmax(po_w[emask], axis=1), y_proba=po_w[emask], classes=np.arange(n_cls))
    pf_w = 0.5 * po_w[emask] + 0.5 * pm_w[emask]
    r_fus_w = evaluate_multiclass(y_ev, np.argmax(pf_w, axis=1), y_proba=pf_w, classes=np.arange(n_cls))

    print("  Top-5 WISDM 3D Oracle (150 trees):", flush=True)
    for th, m in top5_w:
        print(f"    theta={th} -> Acc={m['accuracy']:5.2f}% | EER={m['eer']:.2f}% | AUC={m['auc']:.2f}%", flush=True)
    print(f"  >> VERIFIED ORACLE (250 trees, per-fold eps) theta={best_th_w}: Acc={r_best_w['accuracy_str']}% | EER={r_best_w['eer_str']}% | AUC={r_best_w['auc']:.2f}%", flush=True)
    print(f"  >> ORACLE + MFCC (50/50): Acc={r_fus_w['accuracy_str']}% | EER={r_fus_w['eer_str']}% | AUC={r_fus_w['auc']:.2f}%", flush=True)
    results["wisdm_watch"] = {
        "top5": [{"theta": list(th), **m} for th, m in top5_w],
        "verified_oracle": {"theta": list(best_th_w), **r_best_w},
        "verified_oracle_plus_mfcc": r_fus_w,
        "coarse_grid": {f"{g},{a},{b}": w_grid[(g, a, b)] for (g, a, b) in coarse_pts},
    }
    print(f"  [WISDM done in {time.perf_counter() - tw:.1f}s]", flush=True)

    # =========================================================================
    # 4. BEST SINGLE UNIVERSAL (gamma, alpha, beta) ACROSS ALL 3 DOMAINS
    # =========================================================================
    print("\n=== 4. BEST SINGLE UNIVERSAL (gamma, alpha, beta) ACROSS ALL 3 DOMAINS ===", flush=True)
    # Rank-average across the 125 coarse points
    s_ranks = {th: r for r, (th, _) in enumerate(sorted(((p, s_grid[p]["eer"]) for p in coarse_pts), key=lambda x: x[1]))}
    d_ranks = {th: r for r, (th, _) in enumerate(sorted(((p, d_grid[p]["eer"]) for p in coarse_pts), key=lambda x: x[1]))}
    w_ranks = {th: r for r, (th, _) in enumerate(sorted(((p, -w_grid[p]["accuracy"]) for p in coarse_pts), key=lambda x: x[1]))}
    univ = sorted(coarse_pts, key=lambda p: s_ranks[p] + d_ranks[p] + w_ranks[p])[:5]
    results["universal_top5"] = []
    for p in univ:
        entry = {
            "theta": list(p),
            "speech_eer": s_grid[p]["eer"],
            "daphnet_eer": d_grid[p]["eer"],
            "wisdm_acc": w_grid[p]["accuracy"],
            "mean_rank": (s_ranks[p] + d_ranks[p] + w_ranks[p]) / 3.0,
        }
        results["universal_top5"].append(entry)
        print(f"  theta={p} | Speech EER={s_grid[p]['eer']:5.2f}% | Daphnet EER={d_grid[p]['eer']:5.2f}% | WISDM Acc={w_grid[p]['accuracy']:5.2f}% (avg rank {entry['mean_rank']:.1f}/125)", flush=True)

    out_json = os.path.join(RESULTS_DIR, "00_3d_oracle_landscape.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] 3D Oracle Landscape results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
