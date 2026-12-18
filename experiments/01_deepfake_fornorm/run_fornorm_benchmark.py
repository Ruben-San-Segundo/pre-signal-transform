"""
Study 1: Audio Deepfake Detection on the Official FoR-norm Benchmark (16 kHz).

Strict Zero-Leakage Protocol:
  1. Official York University partitions are used untouched:
       - training   : 53,868 utterances (26,941 real + 26,927 fake)
       - validation : 10,798 utterances ( 5,400 real +  5,398 fake)
       - testing    :  4,634 utterances ( 2,264 real +  2,370 fake)
  2. File-level blind optimization of (gamma*, alpha*, beta*) runs strictly
     on each individual audio file without labels or cross-file information.
  3. StandardScaler is fit EXCLUSIVELY on training.
  4. Classifier hyperparameters (C, fusion weights) are selected EXCLUSIVELY
     on validation.
  5. The official testing partition (n = 4,634) is evaluated ONCE at the end
     with 95% binomial confidence intervals (+/- 1.96 * sqrt(p*(100-p)/n)).

License: Apache 2.0
"""

import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.fftpack import dct
from scipy.io import wavfile
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from presignal import SPEECH_CONFIG, evaluate_binary, extract_presignal_features

FOR_ROOT = r"c:\EXP\26_TRANF\data\for_norm_official\for-norm"
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def extract_mfcc_baseline(x: np.ndarray, fs: int = 16000, n_mfcc: int = 20) -> np.ndarray:
    """
    Standard acoustic speech forensics baseline:
    20 MFCCs + 20 Delta + 20 Delta-Delta -> mean & std = 120 features.
    Computed over 25 ms Hann windows with 10 ms hop and 40 Mel filters.
    """
    n_frame = int(round(0.025 * fs))  # 400
    hop = int(round(0.010 * fs))      # 160
    n_fft = 512

    if len(x) < n_frame:
        x = np.pad(x, (0, n_frame - len(x)))

    # Pre-emphasis
    x_pe = np.append(x[0], x[1:] - 0.97 * x[:-1])

    # Frame signal
    n_frames = 1 + (len(x_pe) - n_frame) // hop
    if n_frames > 300:
        idx = np.linspace(0, n_frames - 1, 300, dtype=int)
    else:
        idx = np.arange(n_frames, dtype=int)

    win = np.hanning(n_frame)
    frames = np.empty((len(idx), n_frame), dtype=np.float64)
    for i, fi in enumerate(idx):
        st = fi * hop
        frames[i] = x_pe[st : st + n_frame] * win

    pow_spec = (np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2) / float(n_fft)

    # 40-band Mel filterbank [0, fs/2]
    n_mels = 40
    low_mel = 0.0
    high_mel = 2595.0 * np.log10(1.0 + (fs / 2.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / float(fs)).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        if f_c > f_l:
            fbank[m - 1, f_l:f_c] = (np.arange(f_l, f_c) - f_l) / float(f_c - f_l)
        if f_r > f_c:
            fbank[m - 1, f_c:f_r] = (f_r - np.arange(f_c, f_r)) / float(f_r - f_c)

    mel_e = np.dot(pow_spec, fbank.T)
    log_mel = np.log(mel_e + 1e-10)
    mfccs = dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]

    if mfccs.shape[0] >= 3:
        d1 = np.gradient(mfccs, axis=0)
        d2 = np.gradient(d1, axis=0)
    else:
        d1 = np.zeros_like(mfccs)
        d2 = np.zeros_like(mfccs)

    feats = np.concatenate(
        [
            np.mean(mfccs, axis=0),
            np.std(mfccs, axis=0),
            np.mean(d1, axis=0),
            np.std(d1, axis=0),
            np.mean(d2, axis=0),
            np.std(d2, axis=0),
        ]
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _process_one_wav(args):
    """Worker function for parallel file-level feature extraction."""
    wav_path, label = args
    try:
        sr, audio = wavfile.read(wav_path)
        if audio.ndim > 1:
            audio = audio[:, 0]
        x = audio.astype(np.float64)
        peak = float(np.max(np.abs(x)))
        if peak > 1e-12:
            x = x / peak
        # Cap at 3.0 seconds for uniform file-level processing
        max_len = int(3.0 * sr)
        if len(x) > max_len:
            x = x[:max_len]
        if len(x) < 1600:
            x = np.pad(x, (0, 1600 - len(x)))

        mfcc = extract_mfcc_baseline(x, fs=sr, n_mfcc=20)
        presig = extract_presignal_features(x, SPEECH_CONFIG, refine_opt=True)
        return mfcc.astype(np.float32), presig.astype(np.float32), int(label), True
    except Exception:
        return (
            np.zeros(120, dtype=np.float32),
            np.zeros(130, dtype=np.float32),
            int(label),
            False,
        )


def collect_split_files(split_name: str):
    """Collect (wav_path, label) pairs where real=0, fake=1."""
    real_files = sorted(glob.glob(os.path.join(FOR_ROOT, split_name, "real", "*.wav")))
    fake_files = sorted(glob.glob(os.path.join(FOR_ROOT, split_name, "fake", "*.wav")))
    items = [(p, 0) for p in real_files] + [(p, 1) for p in fake_files]
    return items, len(real_files), len(fake_files)


def extract_or_load_split(split_name: str, n_workers: int = 8):
    """Extract features for an official FoR-norm split and cache to disk."""
    cache_path = os.path.join(RESULTS_DIR, f"fornorm_{split_name}_features.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        print(f"[CACHE] Loaded {split_name}: {len(d['y'])} files from {cache_path}", flush=True)
        return d["X_mfcc"], d["X_presig"], d["y"]

    items, n_real, n_fake = collect_split_files(split_name)
    total = len(items)
    print(
        f"[EXTRACT] {split_name}: {total} files ({n_real} real, {n_fake} fake) using {n_workers} workers...",
        flush=True,
    )
    t0 = time.perf_counter()

    X_mfcc = np.empty((total, 120), dtype=np.float32)
    X_presig = np.empty((total, 130), dtype=np.float32)
    y = np.empty(total, dtype=np.int32)
    valid_mask = np.ones(total, dtype=bool)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, (m_v, p_v, lab, ok) in enumerate(ex.map(_process_one_wav, items, chunksize=32)):
            X_mfcc[i] = m_v
            X_presig[i] = p_v
            y[i] = lab
            valid_mask[i] = ok
            if (i + 1) % 2500 == 0 or (i + 1) == total:
                elapsed = time.perf_counter() - t0
                rate = (i + 1) / max(elapsed, 1e-6)
                rem = (total - i - 1) / max(rate, 1e-6)
                print(
                    f"  [{split_name}] {i+1}/{total} ({100*(i+1)/total:.1f}%) | "
                    f"{rate:.1f} files/s | ETA {rem:.0f}s",
                    flush=True,
                )

    n_bad = int(np.sum(~valid_mask))
    if n_bad > 0:
        print(f"  [WARN] Skipped {n_bad} unreadable files in {split_name}.", flush=True)
        X_mfcc = X_mfcc[valid_mask]
        X_presig = X_presig[valid_mask]
        y = y[valid_mask]

    np.savez_compressed(cache_path, X_mfcc=X_mfcc, X_presig=X_presig, y=y)
    print(
        f"[OK] Saved {split_name} ({len(y)} files) in {time.perf_counter()-t0:.1f}s -> {cache_path}",
        flush=True,
    )
    return X_mfcc, X_presig, y


def train_and_eval_mlp(X_tr, y_tr, X_va, y_va, X_te, y_te, name: str):
    """
    Zero-leakage MLP evaluation trained on ALL 53,868 official training files.
    StandardScaler fit ONLY on training; alpha selected ONLY on validation.
    """
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    best_eer = 100.0
    best_model = None
    best_alpha = 1e-3
    for alpha in [1e-4, 1e-3, 1e-2]:
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            alpha=alpha,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=40,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=6,
            random_state=42,
        )
        clf.fit(X_tr_s, y_tr)
        va_prob = clf.predict_proba(X_va_s)[:, 1]
        va_pred = (va_prob >= 0.5).astype(int)
        va_res = evaluate_binary(y_va, va_pred, va_prob)
        if va_res["eer"] < best_eer:
            best_eer = va_res["eer"]
            best_model = clf
            best_alpha = alpha

    va_prob = best_model.predict_proba(X_va_s)[:, 1]
    te_prob = best_model.predict_proba(X_te_s)[:, 1]
    te_pred = (te_prob >= 0.5).astype(int)
    te_res = evaluate_binary(y_te, te_pred, te_prob)
    print(
        f"  [MLP {name:28s}] alpha={best_alpha:<6g} | Val EER={best_eer:5.2f}% | "
        f"Test Acc={te_res['accuracy_str']}% | Test EER={te_res['eer_str']}% | "
        f"AUC={te_res['auc']:.2f}% | Spec@95={te_res['spec_at_95_sens_str']}%",
        flush=True,
    )
    return te_res, va_prob, te_prob, best_alpha


def train_and_eval_svm(X_tr, y_tr, X_va, y_va, X_te, y_te, name: str, max_svm_train: int = 16000):
    """
    Zero-leakage RBF-SVM evaluation (stratified balanced subset of training
    for tractable O(N^2) kernel SVM; scaler fit ONLY on training; C selected
    ONLY on validation; evaluated ONCE on full official testing n=4,634).
    """
    rng = np.random.default_rng(42)
    idx0 = np.where(y_tr == 0)[0]
    idx1 = np.where(y_tr == 1)[0]
    n_each = min(max_svm_train // 2, len(idx0), len(idx1))
    sel = np.concatenate([rng.choice(idx0, n_each, replace=False), rng.choice(idx1, n_each, replace=False)])
    rng.shuffle(sel)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr[sel])
    y_tr_s = y_tr[sel]
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    best_eer = 100.0
    best_model = None
    best_C = 3.0
    for C in [1.0, 3.0, 10.0]:
        clf = SVC(C=C, kernel="rbf", gamma="scale", cache_size=1000, random_state=42)
        clf.fit(X_tr_s, y_tr_s)
        va_sc = clf.decision_function(X_va_s)
        va_pred = (va_sc >= 0.0).astype(int)
        va_res = evaluate_binary(y_va, va_pred, va_sc)
        if va_res["eer"] < best_eer:
            best_eer = va_res["eer"]
            best_model = clf
            best_C = C

    va_sc = best_model.decision_function(X_va_s)
    te_sc = best_model.decision_function(X_te_s)
    te_pred = (te_sc >= 0.0).astype(int)
    te_res = evaluate_binary(y_te, te_pred, te_sc)
    print(
        f"  [SVM {name:28s}] C={best_C:<5g} | Val EER={best_eer:5.2f}% | "
        f"Test Acc={te_res['accuracy_str']}% | Test EER={te_res['eer_str']}% | "
        f"AUC={te_res['auc']:.2f}% | Spec@95={te_res['spec_at_95_sens_str']}%",
        flush=True,
    )
    return te_res, va_sc, te_sc, best_C


def late_score_fusion(va_s1, te_s1, va_s2, te_s2, y_va, y_te, label: str):
    """Tune late fusion weight w strictly on validation, evaluate ONCE on test."""
    # Standardize scores using validation statistics
    m1, s1 = float(np.mean(va_s1)), float(np.std(va_s1)) + 1e-12
    m2, s2 = float(np.mean(va_s2)), float(np.std(va_s2)) + 1e-12
    va1 = (va_s1 - m1) / s1
    te1 = (te_s1 - m1) / s1
    va2 = (va_s2 - m2) / s2
    te2 = (te_s2 - m2) / s2

    best_w = 0.5
    best_eer = 100.0
    for w in np.linspace(0.0, 1.0, 21):
        sc = (1.0 - w) * va1 + w * va2
        res = evaluate_binary(y_va, (sc >= 0.0).astype(int), sc)
        if res["eer"] < best_eer:
            best_eer = res["eer"]
            best_w = float(w)

    te_sc = (1.0 - best_w) * te1 + best_w * te2
    te_res = evaluate_binary(y_te, (te_sc >= 0.0).astype(int), te_sc)
    te_res["fusion_weight_presig"] = best_w
    print(
        f"  [{label:32s}] w_pre={best_w:.2f} | Val EER={best_eer:5.2f}% | "
        f"Test Acc={te_res['accuracy_str']}% | Test EER={te_res['eer_str']}% | "
        f"AUC={te_res['auc']:.2f}% | Spec@95={te_res['spec_at_95_sens_str']}%",
        flush=True,
    )
    return te_res


def main():
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    print("=== STUDY 1: OFFICIAL FoR-norm DEEPFAKE BENCHMARK (ZERO-LEAKAGE) ===", flush=True)

    # Extract in order: testing -> validation -> training
    Xm_te, Xp_te, y_te = extract_or_load_split("testing", n_workers=n_workers)
    Xm_va, Xp_va, y_va = extract_or_load_split("validation", n_workers=n_workers)
    Xm_tr, Xp_tr, y_tr = extract_or_load_split("training", n_workers=n_workers)

    # Feature slices corresponding to the 3 unified levels:
    # Level 1: [0:41], Level 2: [41:100], Level 3: [100:130]
    configs = [
        ("1. MFCC Baseline (120)", Xm_tr, Xm_va, Xm_te),
        ("2. Pre-Signal Level 1 (41)", Xp_tr[:, :41], Xp_va[:, :41], Xp_te[:, :41]),
        ("3. Pre-Signal Level 2 (59)", Xp_tr[:, 41:100], Xp_va[:, 41:100], Xp_te[:, 41:100]),
        ("4. Pre-Signal Level 3 (30)", Xp_tr[:, 100:130], Xp_va[:, 100:130], Xp_te[:, 100:130]),
        ("5. Pre-Signal All 3 Levels (130)", Xp_tr, Xp_va, Xp_te),
        (
            "6. Early Fusion MFCC+PreSig (250)",
            np.hstack([Xm_tr, Xp_tr]),
            np.hstack([Xm_va, Xp_va]),
            np.hstack([Xm_te, Xp_te]),
        ),
    ]

    results = {
        "dataset": "FoR-norm (Official York University Splits)",
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test": int(len(y_te)),
        "mlp_full_train": {},
        "svm_rbf": {},
    }

    print("\n--- A. MLP Classifier (Trained on ALL 53,868 Official Training Files) ---", flush=True)
    mlp_scores = {}
    for name, Xtr, Xva, Xte in configs:
        res, va_p, te_p, best_a = train_and_eval_mlp(Xtr, y_tr, Xva, y_va, Xte, y_te, name)
        res["best_alpha"] = best_a
        results["mlp_full_train"][name] = res
        mlp_scores[name] = (va_p, te_p)

    results["mlp_full_train"]["7. Late Score Fusion (MFCC+PreSig)"] = late_score_fusion(
        mlp_scores["1. MFCC Baseline (120)"][0],
        mlp_scores["1. MFCC Baseline (120)"][1],
        mlp_scores["5. Pre-Signal All 3 Levels (130)"][0],
        mlp_scores["5. Pre-Signal All 3 Levels (130)"][1],
        y_va,
        y_te,
        "MLP 7. Late Fusion (MFCC+Pre)",
    )

    print("\n--- B. RBF-SVM Classifier (Balanced 16,000 Training Subset -> Full Official Test) ---", flush=True)
    svm_scores = {}
    for name, Xtr, Xva, Xte in configs:
        res, va_s, te_s, best_c = train_and_eval_svm(Xtr, y_tr, Xva, y_va, Xte, y_te, name)
        res["best_C"] = best_c
        results["svm_rbf"][name] = res
        svm_scores[name] = (va_s, te_s)

    results["svm_rbf"]["7. Late Score Fusion (MFCC+PreSig)"] = late_score_fusion(
        svm_scores["1. MFCC Baseline (120)"][0],
        svm_scores["1. MFCC Baseline (120)"][1],
        svm_scores["5. Pre-Signal All 3 Levels (130)"][0],
        svm_scores["5. Pre-Signal All 3 Levels (130)"][1],
        y_va,
        y_te,
        "SVM 7. Late Fusion (MFCC+Pre)",
    )

    out_json = os.path.join(RESULTS_DIR, "01_deepfake_fornorm_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Complete Study 1 results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
