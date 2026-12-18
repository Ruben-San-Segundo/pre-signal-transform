"""
Fast 3-Domain Feature-Family Ablation (Global 14 vs Micro-Window 43 vs No-Phase 44 vs Full 57)
for Comment #39 (Manuel Gil). CPU-only, unified RF-300.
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
import numpy as np
from scipy.io import wavfile
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "03_parkinson_motor"))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "02_gait_biometrics"))

from presignal.linear import extract_linear_presignal_features
from presignal.metrics import compute_eer, evaluate_multiclass
from run_daphnet_fog_loso import load_daphnet_fog
from run_gait_sota_clean import load_wisdm19_10s, make_contiguous_block_folds
from run_wisdm19_subwin_optionA import split_10s_to_subwins


def slice_families(X, C):
    """
    Exact column slicing of extract_linear_presignal_features output (M, 57*C):
      [0 : 6C]       Global waveform & sparsity (6)
      [6C : 10C]     Micro-window impact & timing (4)
      [10C : 20C]    Micro-window time-domain DCT (10)
      [20C : 36C]    Micro-window log-magnitude spectrum (16)
      [36C : 49C]    Micro-window phase & PLV (13)
      [49C : 57C]    Global autocorrelation DCT (8)
    """
    idx_glob = np.r_[0 : 6 * C, 49 * C : 57 * C]
    idx_mw = np.r_[6 * C : 49 * C]
    idx_noph = np.r_[0 : 36 * C, 49 * C : 57 * C]
    return {
        "Global_14": X[:, idx_glob],
        "MicroWin_43": X[:, idx_mw],
        "NoPhase_44": X[:, idx_noph],
        "Full_57": X,
    }


def load_fornorm_subset(n_train=4000, n_test=2000, target_len=24000):
    base = r"c:\EXP\26_TRANF\data\for_norm_official\for-norm"
    if not os.path.isdir(base):
        base = r"c:\EXP\26_TRANF\data\for_norm_official"
    rng = np.random.default_rng(42)

    def _load_split(split_name, n_tot):
        n_half = n_tot // 2
        xs, ys = [], []
        for lbl, cls in [(0, "real"), (1, "fake")]:
            files = sorted(glob.glob(os.path.join(base, "**", split_name, cls, "*.wav"), recursive=True))
            if not files:
                files = sorted(glob.glob(os.path.join(base, split_name, cls, "*.wav")))
            pick = rng.choice(files, size=min(n_half, len(files)), replace=False)
            for fp in pick:
                try:
                    sr, a = wavfile.read(fp)
                    if a.ndim > 1:
                        a = a[:, 0]
                    a = a.astype(np.float64)
                    if len(a) >= target_len:
                        a = a[:target_len]
                    else:
                        a = np.pad(a, (0, target_len - len(a)))
                    xs.append(a)
                    ys.append(lbl)
                except Exception:
                    pass
        return np.array(xs, dtype=np.float64), np.array(ys, dtype=int)

    X_tr, y_tr = _load_split("training", n_train)
    X_te, y_te = _load_split("testing", n_test)
    return X_tr, y_tr, X_te, y_te


def smooth_session_probs(probs, sess, win=7):
    out = np.copy(probs)
    half = win // 2
    for sid in np.unique(sess):
        idx = np.where(sess == sid)[0]
        p = probs[idx]
        if len(p) > 1:
            pad = np.pad(p, (half, half), mode="edge")
            out[idx] = np.convolve(pad, np.ones(win) / win, mode="valid")[: len(p)]
    return out


if __name__ == "__main__":
    results = {}

    # 1. SPEECH: FoR-norm 4k/2k subset (beta=-15, CF 50%)
    print("=== 1. SPEECH (FoR-norm 4k/2k subset, beta=-15, CF 50%, RF-300) ===", flush=True)
    W_tr, y_tr, W_te, y_te = load_fornorm_subset(4000, 2000)
    F_tr = extract_linear_presignal_features(W_tr, fs=16000.0, beta=-15.0, half_w_ms=2.5, k_pool=24, quality_mode="CF", augment_3d_mag=False)
    F_te = extract_linear_presignal_features(W_te, fs=16000.0, beta=-15.0, half_w_ms=2.5, k_pool=24, quality_mode="CF", augment_3d_mag=False)
    fams_tr, fams_te = slice_families(F_tr, 1), slice_families(F_te, 1)
    results["speech_fornorm_4k2k"] = {}
    for name in ["Global_14", "MicroWin_43", "NoPhase_44", "Full_57"]:
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(fams_tr[name], y_tr)
        pr = rf.predict_proba(fams_te[name])[:, 1]
        eer = compute_eer(y_te, pr)
        auc = roc_auc_score(y_te, pr) * 100.0
        results["speech_fornorm_4k2k"][name] = {"eer": round(eer, 2), "auc": round(auc, 2)}
        print(f"  {name:14s} | EER: {eer:5.2f}% | AUC: {auc:5.2f}%", flush=True)

    # 2. PARKINSON: Daphnet FoG 8-patient LOSO (beta=-20, CS 50%, session smoothing win=7)
    print("\n=== 2. PARKINSON (Daphnet FoG 8-patient LOSO, beta=-20, CS 50%, RF-300) ===", flush=True)
    Wd, yd, sd, sessd = load_daphnet_fog()
    Fd = extract_linear_presignal_features(Wd, fs=64.0, beta=-20.0, half_w_ms=320.0, k_pool=8, quality_mode="CS", augment_3d_mag=True)
    fams_d = slice_families(Fd, 12)
    results["parkinson_daphnet_loso"] = {}
    for name in ["Global_14", "MicroWin_43", "NoPhase_44", "Full_57"]:
        Xd = fams_d[name]
        probs = np.zeros(len(yd), dtype=np.float64)
        for pid in np.unique(sd):
            tr, te = (sd != pid), (sd == pid)
            rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1).fit(Xd[tr], yd[tr])
            probs[te] = rf.predict_proba(Xd[te])[:, 1]
        probs_s = smooth_session_probs(probs, sessd, win=7)
        eer = compute_eer(yd, probs_s)
        auc = roc_auc_score(yd, probs_s) * 100.0
        results["parkinson_daphnet_loso"][name] = {"eer": round(eer, 2), "auc": round(auc, 2)}
        print(f"  {name:14s} | EER: {eer:5.2f}% | AUC: {auc:5.2f}%", flush=True)

    # 3. GAIT: WISDM-19 Walking Watch (51 subjects, 20 Hz, beta=-6.0, CS 50%, 5-fold contiguous CV)
    print("\n=== 3. GAIT (WISDM-19 Walking Watch, 51 subj, beta=-6.0, CS 50%, RF-300) ===", flush=True)
    Ww, aw, sw = load_wisdm19_10s(device="watch", win_len=200)
    u_acts = np.unique(aw)
    mask_walk = (aw == "walking") if "walking" in u_acts else (aw == u_acts[0])
    W10, a10, s10 = Ww[mask_walk], aw[mask_walk], sw[mask_walk]
    _, y_idx = np.unique(s10, return_inverse=True)
    folds = make_contiguous_block_folds(s10, a10, n_folds=5)
    W_sub = split_10s_to_subwins(W10, sub_len=50, step=50)
    M10, n_sub, N_sub, C_raw = W_sub.shape
    Fw = extract_linear_presignal_features(W_sub.reshape(-1, N_sub, C_raw), fs=20.0, beta=-6.0, half_w_ms=450.0, k_pool=8, quality_mode="CS", augment_3d_mag=True)
    fams_w = slice_families(Fw, 8)
    results["gait_wisdm_watch"] = {}
    for name in ["Global_14", "MicroWin_43", "NoPhase_44", "Full_57"]:
        Xw = fams_w[name].reshape(M10, n_sub, -1)
        probs = np.zeros((M10, len(np.unique(y_idx))), dtype=np.float64)
        for tr, te in folds:
            rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(Xw[tr].reshape(-1, Xw.shape[2]), np.repeat(y_idx[tr], n_sub))
            probs[te] = np.mean(rf.predict_proba(Xw[te].reshape(-1, Xw.shape[2])).reshape(len(te), n_sub, -1), axis=1)
        m = evaluate_multiclass(y_idx, np.argmax(probs, axis=1), probs)
        results["gait_wisdm_watch"][name] = {"acc": round(m["accuracy"], 2), "eer_macro": round(m["eer_macro"], 2)}
        print(f"  {name:14s} | Acc: {m['accuracy']:5.2f}% | Macro-EER: {m['eer_macro']:4.2f}%", flush=True)

    out_path = r"c:\EXP\26_TRANF\pre-signal-transform\results\00_feature_family_ablation_3domains.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {out_path}")
