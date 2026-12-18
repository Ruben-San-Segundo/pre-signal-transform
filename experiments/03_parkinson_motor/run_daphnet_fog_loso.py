"""
Study 3A: Parkinson's Disease Freezing of Gait (Daphnet FoG) — Strict LOSO Benchmark.

Evaluates Pure Pre-Signal + Traditional Classifiers (Random Forest & ExtraTrees)
against Deep Learning SOTA (San-Segundo et al., Electronics 2019, 1D-CNN:
Mean LOSO EER = 12.50%, Spec@95%Sens = 75.0%; Bachlin et al., IEEE TITB 2010).

Protocol (Strict Zero Leakage, Leave-One-Subject-Out):
  - Dataset: Daphnet FoG (64 Hz, 3x 3D Accelerometers: Ankle, Thigh, Trunk).
  - 8 patients with FoG episodes (S01, S02, S03, S05, S06, S07, S08, S09).
  - 4.0-second windows (256 samples @ 64 Hz, 50% overlap = 2.0 s step).
  - Pure Pre-Signal 3-level representation (extract_presignal_inertial_batch) +
    Pre-Signal Band-Split Singularity Ratios (Locomotor 0.5-3 Hz vs. Trembling 3-8 Hz
    computed directly on the whitened Pre-Signal spectrum P_{gamma,alpha}(w)).
  - Session-level temporal context [t-2..t+2] (strictly within each recording session).
  - Thermal-noise calibration (InertialCalibration) and classifiers fit STRICTLY
    on the 7 training patients in every LOSO fold.
  - Reports Mean LOSO (8 patients, matching San-Segundo 2019) and Pooled LOSO with 95% CI.

License: Apache 2.0
"""

import glob
import json
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)

from presignal import (
    compute_eer,
    compute_spec_at_sens,
    extract_presignal_inertial_batch,
    fit_inertial_calibration,
    wald_ci_95,
)

DAPHNET_DIR = r"c:\EXP\26_TRANF\data\parkinson\daphnet\dataset_fog_release\dataset"
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_daphnet_fog(win_len: int = 256, step: int = 128):
    """
    Load all Daphnet FoG sessions (64 Hz, 9 channels: Ankle, Thigh, Trunk 3D Acc).
    Returns windows W (M, win_len, 9), binary labels y (0=Normal, 1=FoG),
    patient IDs subj (1..10), and session IDs sess.
    """
    txt_files = sorted(glob.glob(os.path.join(DAPHNET_DIR, "S*R*.txt")))
    W_all, y_all, s_all, sess_all = [], [], [], []
    for sess_id, fpath in enumerate(txt_files):
        fname = os.path.basename(fpath)
        pid = int(fname[1:3])
        raw = np.loadtxt(fpath)
        sigs = raw[:, 1:10].astype(np.float64) / 1000.0  # mg -> g
        lbls = raw[:, 10].astype(int)

        for ini in range(0, len(lbls) - win_len + 1, step):
            seg_l = lbls[ini : ini + win_len]
            if np.mean(seg_l == 0) > 0.25:
                continue
            n_fog = np.sum(seg_l == 2)
            n_norm = np.sum(seg_l == 1)
            if n_fog + n_norm == 0:
                continue
            y_win = 1 if n_fog >= n_norm else 0
            W_all.append(sigs[ini : ini + win_len])
            y_all.append(y_win)
            s_all.append(pid)
            sess_all.append(sess_id)

    W = np.array(W_all, dtype=np.float64)
    y = np.array(y_all, dtype=int)
    s = np.array(s_all, dtype=int)
    sess = np.array(sess_all, dtype=int)

    # Keep only the 8 patients who exhibit FoG episodes (standard LOSO benchmark)
    fog_patients = [p for p in np.unique(s) if np.sum(y[s == p] == 1) > 0]
    mask = np.isin(s, fog_patients)
    return W[mask], y[mask], s[mask], sess[mask]


def extract_presignal_fog_band_features(W_raw: np.ndarray, fs: float, calibration) -> np.ndarray:
    """
    Pure Pre-Signal sub-band singularity decomposition:
    Applies the whitened fractional Pre-Signal (gamma=0.80, alpha=0.35) restricted
    to the locomotor band (0.5-3.0 Hz) vs. the FoG trembling band (3.0-8.0 Hz)
    and high-frequency band (8.0-16.0 Hz), extracting log-energy, kurtosis, crest
    factor, and the Pre-Signal Singularity Freeze Ratio per channel.
    """
    m1 = np.linalg.norm(W_raw[:, :, 0:3], axis=2, keepdims=True)
    m2 = np.linalg.norm(W_raw[:, :, 3:6], axis=2, keepdims=True)
    m3 = np.linalg.norm(W_raw[:, :, 6:9], axis=2, keepdims=True)
    W = np.concatenate([W_raw, m1, m2, m3], axis=2)
    M, N, C = W.shape
    W0 = W - np.mean(W, axis=1, keepdims=True)

    X = np.fft.rfft(W0, axis=1)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    wk = (2.0 * np.pi * freqs / fs)[None, :, None]
    mag = np.abs(X)
    max_per_win = np.max(mag, axis=1, keepdims=True)
    reg = calibration.eps_abs + 0.03 * max_per_win

    # Whitened fractional Pre-Signal spectrum
    P_spec = (X / ((mag + reg) ** 0.75)) * ((0.04 + 1j * wk) ** 0.30)

    m_loco = ((freqs >= 0.5) & (freqs < 3.0))[None, :, None]
    m_fog = ((freqs >= 3.0) & (freqs <= 8.0))[None, :, None]
    m_hi = ((freqs > 8.0) & (freqs <= 16.0))[None, :, None]

    blocks = []
    e_bands = []
    for mask in [m_loco, m_fog, m_hi]:
        p_b = np.fft.irfft(P_spec * mask, n=N, axis=1)
        p0 = p_b - np.mean(p_b, axis=1, keepdims=True)
        var = np.mean(p0 ** 2, axis=1) + 1e-10
        st = np.sqrt(var)
        e_log = np.log1p(st)
        kurt = np.log1p(np.maximum(0.0, np.mean(p0 ** 4, axis=1) / (var ** 2)))
        crest = np.max(np.abs(p0), axis=1) / st
        blocks.extend([e_log, kurt, crest])
        e_bands.append(var)

    # Pre-Signal Singularity Freeze Ratio: trembling (3-8 Hz) vs. locomotor (0.5-3 Hz)
    ps_freeze_ratio = np.log((e_bands[1] + 1e-8) / (e_bands[0] + 1e-8))
    ps_hi_ratio = np.log((e_bands[2] + 1e-8) / (e_bands[0] + 1e-8))
    blocks.extend([ps_freeze_ratio, ps_hi_ratio])

    # Also compute energy ratio on mild whitening (gamma=0.35) to preserve FoG burst amplitude
    P_mild = X / ((mag + reg) ** 0.35)
    e_loco_m = np.sum(np.abs(P_mild * m_loco) ** 2, axis=1) + 1e-8
    e_fog_m = np.sum(np.abs(P_mild * m_fog) ** 2, axis=1) + 1e-8
    e_hi_m = np.sum(np.abs(P_mild * m_hi) ** 2, axis=1) + 1e-8
    blocks.extend([
        np.log1p(e_loco_m),
        np.log1p(e_fog_m),
        np.log(e_fog_m / e_loco_m),
        np.log(e_hi_m / e_loco_m),
    ])

    return np.nan_to_num(np.hstack(blocks).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def add_session_context(X: np.ndarray, sess: np.ndarray, half_ctx: int = 2) -> np.ndarray:
    """
    Append local temporal context [t-half_ctx .. t+half_ctx] strictly within
    each continuous recording session (mean, std, and temporal delta).
    """
    M, D = X.shape
    ctx_mean = np.zeros_like(X)
    ctx_std = np.zeros_like(X)
    ctx_delta = np.zeros_like(X)

    for sid in np.unique(sess):
        idx = np.where(sess == sid)[0]
        Xs = X[idx]
        L = len(idx)
        for i in range(L):
            lo = max(0, i - half_ctx)
            hi = min(L, i + half_ctx + 1)
            seg = Xs[lo:hi]
            ctx_mean[idx[i]] = np.mean(seg, axis=0)
            ctx_std[idx[i]] = np.std(seg, axis=0)
            ctx_delta[idx[i]] = Xs[i] - ctx_mean[idx[i]]

    return np.hstack([X, ctx_mean, ctx_std, ctx_delta])


def smooth_session_scores(scores: np.ndarray, sess: np.ndarray, win: int = 3) -> np.ndarray:
    """Moving-average smoothing of predicted probabilities strictly within each session."""
    out = np.copy(scores)
    half = win // 2
    for sid in np.unique(sess):
        idx = np.where(sess == sid)[0]
        sc = scores[idx]
        L = len(idx)
        for i in range(L):
            out[idx[i]] = float(np.mean(sc[max(0, i - half) : min(L, i + half + 1)]))
    return out


def eval_patient_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    auc = float(roc_auc_score(y_true, scores) * 100.0)
    fpr, tpr, thrs = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]) * 100.0)
    thr = float(thrs[idx])
    spec95 = compute_spec_at_sens(y_true, scores, target_sens=0.95)
    spec90 = compute_spec_at_sens(y_true, scores, target_sens=0.90)
    preds = (scores >= thr).astype(int)
    f1 = float(f1_score(y_true, preds) * 100.0)
    return {"auc": auc, "eer": eer, "spec95": spec95, "spec90": spec90, "f1_at_eer": f1}


def _eval_loso_patient(args):
    test_pid, W, y, subj, sess, fs = args
    tr = np.where(subj != test_pid)[0]
    te = np.where(subj == test_pid)[0]

    # Strict zero-leakage calibration on the 7 training patients ONLY
    cal = fit_inertial_calibration(W[tr], fs=fs)

    X_base_tr = extract_presignal_inertial_batch(W[tr], fs=fs, calibration=cal)
    X_band_tr = extract_presignal_fog_band_features(W[tr], fs=fs, calibration=cal)
    X_tr_raw = np.hstack([X_base_tr, X_band_tr])

    X_base_te = extract_presignal_inertial_batch(W[te], fs=fs, calibration=cal)
    X_band_te = extract_presignal_fog_band_features(W[te], fs=fs, calibration=cal)
    X_te_raw = np.hstack([X_base_te, X_band_te])

    X_tr = add_session_context(X_tr_raw, sess[tr], half_ctx=2)
    X_te = add_session_context(X_te_raw, sess[te], half_ctx=2)

    # In-fold ANOVA selection (fit strictly on training patients) to remove redundant
    # high-dimensional context noise and speed up tree ensembles
    from sklearn.feature_selection import SelectKBest, f_classif
    sel = SelectKBest(f_classif, k=min(400, X_tr.shape[1]))
    X_tr_s = sel.fit_transform(X_tr, y[tr])
    X_te_s = sel.transform(X_te)

    # 1. Random Forest (traditional ensemble, balanced)
    rf = RandomForestClassifier(
        n_estimators=400, max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=1
    )
    rf.fit(X_tr_s, y[tr])
    p_rf = rf.predict_proba(X_te_s)[:, 1]
    p_rf_sm = smooth_session_scores(p_rf, sess[te], win=3)

    # 2. ExtraTrees (traditional randomized ensemble, balanced)
    et = ExtraTreesClassifier(
        n_estimators=400, max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=1
    )
    et.fit(X_tr_s, y[tr])
    p_et = et.predict_proba(X_te_s)[:, 1]
    p_et_sm = smooth_session_scores(p_et, sess[te], win=3)

    # 3. HistGradientBoosting (traditional GBDT, capped threads)
    hgb = HistGradientBoostingClassifier(
        max_iter=150, max_depth=5, learning_rate=0.05, class_weight="balanced", random_state=42
    )
    hgb.fit(X_tr_s, y[tr])
    p_hgb = hgb.predict_proba(X_te_s)[:, 1]
    p_hgb_sm = smooth_session_scores(p_hgb, sess[te], win=3)

    return int(test_pid), te, p_rf, p_rf_sm, p_et, p_et_sm, p_hgb, p_hgb_sm


def main():
    t0 = time.perf_counter()
    print("=== STUDY 3A: DAPHNET FREEZING OF GAIT (STRICT LOSO, 8 PATIENTS) ===", flush=True)
    W, y, subj, sess = load_daphnet_fog(win_len=256, step=128)
    patients = sorted(np.unique(subj).tolist())
    print(f"  Loaded {len(y)} windows ({np.sum(y == 1)} FoG, {np.sum(y == 0)} Normal) across {len(patients)} patients: {patients}", flush=True)

    N = len(y)
    scores = {k: np.zeros(N, dtype=np.float64) for k in ["rf", "rf_sm", "et", "et_sm", "hgb", "hgb_sm"]}
    per_patient = {k: {} for k in scores}

    tasks = [(pid, W, y, subj, sess, 64.0) for pid in patients]
    with ProcessPoolExecutor(max_workers=min(8, len(patients))) as ex:
        for pid, te, prf, prf_s, pet, pet_s, phgb, phgb_s in ex.map(_eval_loso_patient, tasks):
            for k, arr in [
                ("rf", prf), ("rf_sm", prf_s),
                ("et", pet), ("et_sm", pet_s),
                ("hgb", phgb), ("hgb_sm", phgb_s),
            ]:
                scores[k][te] = arr
                per_patient[k][str(pid)] = eval_patient_metrics(y[te], arr)
            print(
                f"  [Patient S{pid:02d}] n={len(te):4d} (FoG={np.sum(y[te]==1):3d}) | "
                f"RF-Sm: AUC={per_patient['rf_sm'][str(pid)]['auc']:.2f}%, EER={per_patient['rf_sm'][str(pid)]['eer']:.2f}%, Spec@95={per_patient['rf_sm'][str(pid)]['spec95']:.1f}% | "
                f"ET-Sm: AUC={per_patient['et_sm'][str(pid)]['auc']:.2f}%, EER={per_patient['et_sm'][str(pid)]['eer']:.2f}%",
                flush=True,
            )

    summary = {"published_sota": {"san_segundo_2019_cnn": {"eer": 12.50, "spec95": 75.0, "auc": 94.0}}, "models": {}}
    print("\n--- SUMMARY: MEAN LOSO (8 PATIENTS) & POOLED LOSO (95% CI) ---", flush=True)
    for k in ["rf", "rf_sm", "et", "et_sm", "hgb", "hgb_sm"]:
        aucs = [per_patient[k][str(p)]["auc"] for p in patients]
        eers = [per_patient[k][str(p)]["eer"] for p in patients]
        s95s = [per_patient[k][str(p)]["spec95"] for p in patients]
        s90s = [per_patient[k][str(p)]["spec90"] for p in patients]

        pooled = eval_patient_metrics(y, scores[k])
        pooled["eer_ci95"] = wald_ci_95(pooled["eer"], N)
        pooled["spec95_ci95"] = wald_ci_95(pooled["spec95"], int(np.sum(y == 0)))

        mean_loso = {
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)),
            "eer_mean": float(np.mean(eers)),
            "eer_std": float(np.std(eers)),
            "spec95_mean": float(np.mean(s95s)),
            "spec95_std": float(np.std(s95s)),
            "spec90_mean": float(np.mean(s90s)),
        }
        summary["models"][k] = {"mean_loso": mean_loso, "pooled": pooled, "per_patient": per_patient[k]}
        print(
            f"  {k:<8} | Mean LOSO (8 pat): AUC = {mean_loso['auc_mean']:.2f}%, EER = {mean_loso['eer_mean']:.2f}%, "
            f"Spec@95%Sens = {mean_loso['spec95_mean']:.2f}% | "
            f"Pooled: AUC = {pooled['auc']:.2f}%, EER = {pooled['eer']:.2f} ± {pooled['eer_ci95']:.2f}%",
            flush=True,
        )

    out_json = os.path.join(RESULTS_DIR, "03a_daphnet_fog_loso_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[SAVED] Daphnet LOSO results in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
