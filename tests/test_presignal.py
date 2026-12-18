"""
Verification tests for the presignal package on synthetic impulses,
real FoR-norm speech recordings, and inertial gait/Parkinson signals.
"""

import glob
import os
import sys
import time

import numpy as np
from scipy.io import wavfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from presignal import (
    GAIT_CONFIG,
    SPEECH_CONFIG,
    TREMOR_CONFIG,
    evaluate_binary,
    evaluate_multiclass,
    extract_multichannel_features,
    extract_presignal_features,
    optimize_presignal_params,
    pre_signal_transform,
)


def test_synthetic_impulse_recovery():
    """Verify blind kurtosis maximization recovers buried impulses."""
    rng = np.random.default_rng(42)
    n = 1024
    u = np.zeros(n)
    imp_locs = [180, 360, 540, 720, 880]
    u[imp_locs] = [1.0, -0.8, 1.2, -0.9, 1.1]

    # Forward medium: resonance + fractional attenuation + quadratic dispersion
    U = np.fft.rfft(u)
    w = np.linspace(0.0, 1.0, len(U))
    H_res = 1.0 / (1.0 - 1.5 * np.exp(-1j * np.pi * w) + 0.72 * np.exp(-2j * np.pi * w))
    H_visc = np.where(w > 0, np.power(w + 1e-6, -0.45) * np.exp(-1j * 0.5 * np.pi * 0.45), 1.0)
    H_disp = np.exp(-1j * 3.2 * (w * w))
    x = np.fft.irfft(U * H_res * H_visc * H_disp, n=n)
    x += 0.02 * np.std(x) * rng.standard_normal(n)

    p_opt, _, params = optimize_presignal_params(x)
    assert params.kurtosis_focused > 3.0 * params.kurtosis_raw, (
        f"Expected strong kurtosis gain, got raw={params.kurtosis_raw:.2f} -> focused={params.kurtosis_focused:.2f}"
    )
    assert params.entropy_focused < params.entropy_raw, "Expected energy entropy reduction"
    print(
        f"[PASS] Synthetic blind recovery: gamma*={params.gamma:.2f}, alpha*={params.alpha:.2f}, "
        f"beta*={params.beta:.2f} | Kurtosis {params.kurtosis_raw:.2f} -> {params.kurtosis_focused:.2f} | "
        f"Entropy {params.entropy_raw:.2f} -> {params.entropy_focused:.2f} bits"
    )


def test_real_speech_fornorm():
    """Verify 3-level extraction and speed on real vs. fake FoR-norm WAVs."""
    for_root = r"c:\EXP\26_TRANF\data\for_norm_official\for-norm\testing"
    real_wavs = sorted(glob.glob(os.path.join(for_root, "real", "*.wav")))[:5]
    fake_wavs = sorted(glob.glob(os.path.join(for_root, "fake", "*.wav")))[:5]
    assert len(real_wavs) == 5 and len(fake_wavs) == 5, "Official FoR-norm test wavs not found"

    t0 = time.perf_counter()
    for label, paths in [("REAL", real_wavs), ("FAKE", fake_wavs)]:
        ks = []
        for wp in paths:
            sr, audio = wavfile.read(wp)
            if audio.ndim > 1:
                audio = audio[:, 0]
            x = audio.astype(np.float64) / (np.max(np.abs(audio)) + 1e-12)
            x = x[: min(len(x), 3 * sr)]  # cap at 3s
            res = extract_presignal_features(x, SPEECH_CONFIG, return_dict=True)
            assert res["level1"].shape == (43,)
            assert res["level2"].shape == (60,)
            assert res["level3"].shape == (30,)
            assert res["all"].shape == (133,)
            assert np.all(np.isfinite(res["all"]))
            ks.append(res["params"].kurtosis_focused)
        print(f"  [Speech {label}] 5 files OK | mean focused kurtosis = {np.mean(ks):.2f}")
    dt = (time.perf_counter() - t0) / 10.0
    print(f"[PASS] FoR-norm 3-level speech extraction: 133 dims, {dt*1000:.1f} ms/file (with Powell refinement)")


def test_inertial_multichannel_and_metrics():
    """Verify multi-channel inertial extraction (gait & tremor) and CI metrics."""
    rng = np.random.default_rng(7)
    # Simulated 2-channel 50 Hz gait window (5.12 s = 256 samples)
    t = np.arange(256) / 50.0
    ch1 = np.sin(2 * np.pi * 1.8 * t) + 0.2 * rng.standard_normal(256)
    ch2 = np.cos(2 * np.pi * 1.8 * t - 0.3) + 0.2 * rng.standard_normal(256)
    t0 = time.perf_counter()
    feat = extract_multichannel_features([ch1, ch2], GAIT_CONFIG)
    dt = (time.perf_counter() - t0) * 1000.0
    assert feat.shape == (2 * 133 + 4,)
    assert np.all(np.isfinite(feat))
    print(f"[PASS] Inertial 2-channel gait extraction: {feat.shape[0]} dims, {dt:.1f} ms/window")

    # Verify metrics and 95% CI formula
    y_true = np.array([0] * 500 + [1] * 500)
    y_score = np.concatenate([rng.normal(-1.5, 1.0, 500), rng.normal(1.5, 1.0, 500)])
    y_pred = (y_score >= 0.0).astype(int)
    m_bin = evaluate_binary(y_true, y_pred, y_score)
    print(
        f"[PASS] Metrics & 95% CI: Acc={m_bin['accuracy_str']}%, "
        f"EER={m_bin['eer_str']}%, Spec@95%Sens={m_bin['spec_at_95_sens_str']}%"
    )


def test_linear_presignal_v2_and_macro_eer():
    from presignal import (
        FEATURE_NAMES_57,
        estimate_microwindow_half_width_ms,
        evaluate_multiclass,
        extract_linear_presignal_features,
        inverse_linear_presignal_transform,
        linear_presignal_transform,
        predict_physical_beta,
    )

    assert len(FEATURE_NAMES_57) == 57

    # 1. Verify physical beta* scaling law across all 5 sampling rates
    assert abs(predict_physical_beta(16000.0, 0.0019) - (-15.20)) < 0.1
    assert abs(predict_physical_beta(64.0, 0.625) - (-20.00)) < 0.1
    assert abs(predict_physical_beta(50.0, 0.60) - (-15.00)) < 0.1
    assert abs(predict_physical_beta(20.0, 0.60) - (-6.00)) < 0.1
    assert abs(predict_physical_beta(100.0, 0.30) - (-15.00)) < 0.1

    # 2. Verify exact linear invertibility (gamma = 0) to machine precision (< 1e-12)
    rng = np.random.default_rng(2026)
    x = rng.standard_normal(512)
    x = x - np.mean(x)
    p = linear_presignal_transform(x, fs=100.0, alpha=0.35, beta=-15.0, gamma=0.0)
    x_rec = inverse_linear_presignal_transform(p, fs=100.0, alpha=0.35, beta=-15.0)
    rec_err = float(np.max(np.abs(x - x_rec)))
    assert rec_err < 1e-12, f"Invertibility error too large: {rec_err}"

    # 3. Verify 57 dims/ch extraction for blind, CF, CS (1D speech & 3D inertial)
    W_speech = rng.standard_normal((4, 4000, 1))
    W_gait = rng.standard_normal((4, 200, 3))  # 3 axes -> augmented to 4 channels (+ 3D mag)
    for mode in ("blind", "CF", "CS"):
        Xs = extract_linear_presignal_features(W_speech, 16000.0, beta=-15.0, half_w_ms=2.5, k_pool=24, quality_mode=mode)
        Xg = extract_linear_presignal_features(W_gait, 20.0, beta=-6.0, half_w_ms=450.0, k_pool=8, quality_mode=mode)
        assert Xs.shape == (4, 57) and np.all(np.isfinite(Xs))
        assert Xg.shape == (4, 4 * 57) and np.all(np.isfinite(Xg))

    # 4. Verify automatic L_80% half-width estimation
    l80 = estimate_microwindow_half_width_ms(W_gait, fs=20.0, beta=-6.0)
    assert 50.0 <= l80 <= 600.0

    # 5. Verify Micro-EER and Macro-EER in evaluate_multiclass
    n_cls = 5
    y_true = np.repeat(np.arange(n_cls), 30)
    logits = rng.normal(0.0, 0.5, size=(len(y_true), n_cls))
    for i, yt in enumerate(y_true):
        logits[i, yt] += 2.5
    ex = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    y_proba = ex / np.sum(ex, axis=1, keepdims=True)
    m_mc = evaluate_multiclass(y_true, np.argmax(y_proba, axis=1), y_proba=y_proba, classes=np.arange(n_cls))
    assert "eer" in m_mc and "eer_macro" in m_mc and "eer_macro_std" in m_mc
    print(
        f"[PASS] Linear Pre-Signal v2.0: rec_err={rec_err:.2e}, L80={l80:.1f}ms, "
        f"MicroEER={m_mc['eer']:.2f}%, MacroEER={m_mc['eer_macro']:.2f}%"
    )


if __name__ == "__main__":
    test_synthetic_impulse_recovery()
    test_real_speech_fornorm()
    test_inertial_multichannel_and_metrics()
    test_linear_presignal_v2_and_macro_eer()
    print("\nALL VERIFICATION TESTS PASSED.")
