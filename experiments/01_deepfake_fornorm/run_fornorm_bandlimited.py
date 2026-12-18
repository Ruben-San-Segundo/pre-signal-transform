"""
Study 1 (Band-Limited Control, < 5.5 kHz): Official FoR-norm Deepfake Benchmark.

Eliminates the documented MP3 high-frequency shortcut (> 6 kHz present in ~90%
of training/validation fake files vs. 0% of testing fake files) by applying an
identical zero-phase 6th-order Butterworth low-pass filter at 5.5 kHz to ALL splits.

Strict Zero-Leakage Protocol:
  - training   : 10,000 stratified balanced files (5,000 real + 5,000 fake)
  - validation :  4,000 stratified balanced files (2,000 real + 2,000 fake)
  - testing    :  4,634 ALL official testing files (2,264 real + 2,370 fake)
  - Length-invariant normalized entropy H_norm in [0, 1] (no duration shortcut).
  - StandardScaler fit ONLY on training; hyperparameters tuned ONLY on validation;
    testing evaluated ONCE at the end with 95% confidence intervals.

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
from scipy.signal import butter, sosfiltfilt
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from presignal import SPEECH_CONFIG, evaluate_binary, extract_presignal_features

FOR_ROOT = r"c:\EXP\26_TRANF\data\for_norm_official\for-norm"
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

CUTOFF_HZ = 5500.0
SOS_LPF = butter(6, CUTOFF_HZ / 8000.0, btype="low", output="sos")


def extract_mfcc_bandlimited(x: np.ndarray, fs: int = 16000, n_mfcc: int = 20, fmax: float = 5500.0) -> np.ndarray:
    """Standard 120-dim MFCC (+Delta +Delta2, mean & std) restricted to [0, fmax]."""
    n_frame = int(round(0.025 * fs))
    hop = int(round(0.010 * fs))
    n_fft = 512

    if len(x) < n_frame:
        x = np.pad(x, (0, n_frame - len(x)))

    x_pe = np.append(x[0], x[1:] - 0.97 * x[:-1])
    n_frames = 1 + (len(x_pe) - n_frame) // hop
    if n_frames > 250:
        idx = np.linspace(0, n_frames - 1, 250, dtype=int)
    else:
        idx = np.arange(n_frames, dtype=int)

    win = np.hanning(n_frame)
    frames = np.empty((len(idx), n_frame), dtype=np.float64)
    for i, fi in enumerate(idx):
        st = fi * hop
        frames[i] = x_pe[st : st + n_frame] * win

    pow_spec = (np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2) / float(n_fft)

    n_mels = 40
    high_mel = 2595.0 * np.log10(1.0 + fmax / 700.0)
    mel_pts = np.linspace(0.0, high_mel, n_mels + 2)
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


def _process_one(args):
    wav_path, label = args
    try:
        sr, audio = wavfile.read(wav_path)
        if audio.ndim > 1:
            audio = audio[:, 0]
        x = audio.astype(np.float64)
        peak = float(np.max(np.abs(x)))
        if peak > 1e-12:
            x = x / peak
        # Cap at 2.0s for uniform duration across real & fake
        max_len = int(2.0 * sr)
        if len(x) > max_len:
            x = x[:max_len]
        if len(x) < 1600:
            x = np.pad(x, (0, 1600 - len(x)))

        # Zero-phase 5.5 kHz low-pass filter (eliminates >6 kHz MP3 shortcut)
        x_lp = sosfiltfilt(SOS_LPF, x)
        x_lp = x_lp / (np.max(np.abs(x_lp)) + 1e-12)

        mfcc = extract_mfcc_bandlimited(x_lp, fs=sr, n_mfcc=20, fmax=CUTOFF_HZ)
        presig = extract_presignal_features(x_lp, SPEECH_CONFIG, refine_opt=True)
        return mfcc.astype(np.float32), presig.astype(np.float32), int(label), True
    except Exception:
        return (
            np.zeros(120, dtype=np.float32),
            np.zeros(130, dtype=np.float32),
            int(label),
            False,
        )


def sample_split(split_name: str, max_per_class=None):
    rng = np.random.default_rng(42)
    reals = sorted(glob.glob(os.path.join(FOR_ROOT, split_name, "real", "*.wav")))
    fakes = sorted(glob.glob(os.path.join(FOR_ROOT, split_name, "fake", "*.wav")))
    if max_per_class is not None:
        if len(reals) > max_per_class:
            idx = np.sort(rng.choice(len(reals), max_per_class, replace=False))
            reals = [reals[i] for i in idx]
        if len(fakes) > max_per_class:
            idx = np.sort(rng.choice(len(fakes), max_per_class, replace=False))
            fakes = [fakes[i] for i in idx]
    return [(p, 0) for p in reals] + [(p, 1) for p in fakes]


def extract_split(split_name: str, max_per_class, n_workers: int = 8):
    tag = "full" if max_per_class is None else f"{2*max_per_class}"
    cache = os.path.join(RESULTS_DIR, f"fornorm_lp5500_{split_name}_{tag}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[CACHE] {split_name}: {len(d['y'])} files loaded.", flush=True)
        return d["X_mfcc"], d["X_presig"], d["y"]

    items = sample_split(split_name, max_per_class=max_per_class)
    total = len(items)
    print(f"[EXTRACT <5.5kHz] {split_name}: {total} files using {n_workers} workers...", flush=True)
    t0 = time.perf_counter()
    Xm = np.empty((total, 120), dtype=np.float32)
    Xp = np.empty((total, 130), dtype=np.float32)
    y = np.empty(total, dtype=np.int32)
    ok_mask = np.ones(total, dtype=bool)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, (mv, pv, lab, ok) in enumerate(ex.map(_process_one, items, chunksize=32)):
            Xm[i], Xp[i], y[i], ok_mask[i] = mv, pv, lab, ok
            if (i + 1) % 2000 == 0 or (i + 1) == total:
                dt = time.perf_counter() - t0
                rate = (i + 1) / max(dt, 1e-6)
                eta = (total - i - 1) / max(rate, 1e-6)
                print(
                    f"  [{split_name}] {i+1}/{total} ({100*(i+1)/total:.1f}%) | {rate:.1f} files/s | ETA {eta:.0f}s",
                    flush=True,
                )

    Xm, Xp, y = Xm[ok_mask], Xp[ok_mask], y[ok_mask]
    np.savez_compressed(cache, X_mfcc=Xm, X_presig=Xp, y=y)
    print(f"[OK] Saved {split_name} ({len(y)} files) in {time.perf_counter()-t0:.1f}s", flush=True)
    return Xm, Xp, y


def eval_models(X_tr, y_tr, X_va, y_va, X_te, y_te, name: str):
    sc = StandardScaler()
    Xtr_s, Xva_s, Xte_s = sc.fit_transform(X_tr), sc.transform(X_va), sc.transform(X_te)

    # 1. MLP
    best_mlp, best_eer_m = None, 100.0
    for alpha in [1e-3, 1e-2]:
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 128), alpha=alpha, batch_size=256,
            max_iter=40, early_stopping=True, n_iter_no_change=6, random_state=42
        )
        clf.fit(Xtr_s, y_tr)
        vp = clf.predict_proba(Xva_s)[:, 1]
        vr = evaluate_binary(y_va, (vp >= 0.5).astype(int), vp)
        if vr["eer"] < best_eer_m:
            best_eer_m, best_mlp = vr["eer"], clf

    vp_m = best_mlp.predict_proba(Xva_s)[:, 1]
    tp_m = best_mlp.predict_proba(Xte_s)[:, 1]
    res_m = evaluate_binary(y_te, (tp_m >= 0.5).astype(int), tp_m)
    res_m["val_eer"] = float(best_eer_m)

    # 2. RBF-SVM (all 10,000 balanced training files)
    best_svm, best_eer_s = None, 100.0
    for C in [1.0, 3.0, 10.0]:
        clf = SVC(C=C, kernel="rbf", gamma="scale", cache_size=1000, random_state=42)
        clf.fit(Xtr_s, y_tr)
        vs = clf.decision_function(Xva_s)
        vr = evaluate_binary(y_va, (vs >= 0.0).astype(int), vs)
        if vr["eer"] < best_eer_s:
            best_eer_s, best_svm = vr["eer"], clf

    vs_s = best_svm.decision_function(Xva_s)
    ts_s = best_svm.decision_function(Xte_s)
    res_s = evaluate_binary(y_te, (ts_s >= 0.0).astype(int), ts_s)
    res_s["val_eer"] = float(best_eer_s)

    print(
        f"  [MLP {name:28s}] Val EER={best_eer_m:5.2f}% | Test Acc={res_m['accuracy_str']}% | "
        f"Test EER={res_m['eer_str']}% | AUC={res_m['auc']:.2f}% | Spec@95={res_m['spec_at_95_sens_str']}%",
        flush=True,
    )
    print(
        f"  [SVM {name:28s}] Val EER={best_eer_s:5.2f}% | Test Acc={res_s['accuracy_str']}% | "
        f"Test EER={res_s['eer_str']}% | AUC={res_s['auc']:.2f}% | Spec@95={res_s['spec_at_95_sens_str']}%",
        flush=True,
    )
    return res_m, res_s, (vp_m, tp_m), (vs_s, ts_s)


def main():
    n_workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    print("=== STUDY 1 (BAND-LIMITED < 5.5 kHz): ANTI-MP3-SHORTCUT BENCHMARK ===", flush=True)

    Xm_te, Xp_te, y_te = extract_split("testing", max_per_class=None, n_workers=n_workers)
    Xm_va, Xp_va, y_va = extract_split("validation", max_per_class=2000, n_workers=n_workers)
    Xm_tr, Xp_tr, y_tr = extract_split("training", max_per_class=5000, n_workers=n_workers)

    configs = [
        ("1. MFCC <5.5kHz (120)", Xm_tr, Xm_va, Xm_te),
        ("2. PreSig L1 (41)", Xp_tr[:, :41], Xp_va[:, :41], Xp_te[:, :41]),
        ("3. PreSig L2 (59)", Xp_tr[:, 41:100], Xp_va[:, 41:100], Xp_te[:, 41:100]),
        ("4. PreSig L3 (30)", Xp_tr[:, 100:130], Xp_va[:, 100:130], Xp_te[:, 100:130]),
        ("5. PreSig All 3 Levels (130)", Xp_tr, Xp_va, Xp_te),
        (
            "6. Early Fusion MFCC+Pre (250)",
            np.hstack([Xm_tr, Xp_tr]),
            np.hstack([Xm_va, Xp_va]),
            np.hstack([Xm_te, Xp_te]),
        ),
    ]

    out = {"cutoff_hz": CUTOFF_HZ, "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)), "mlp": {}, "svm": {}}
    for name, Xtr, Xva, Xte in configs:
        rm, rs, _, _ = eval_models(Xtr, y_tr, Xva, y_va, Xte, y_te, name)
        out["mlp"][name] = rm
        out["svm"][name] = rs

    out_path = os.path.join(RESULTS_DIR, "01_deepfake_fornorm_5500hz_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
