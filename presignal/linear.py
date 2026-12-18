"""
Unified Pre-Signal Transform & In-Place Quality-Gated Feature Extraction.

Mathematical Formulation
------------------------
Given a discrete signal x[n] of length N with sampling rate f_s and spectrum X(w),
the generalized Pre-Signal operator is:

    P_{gamma, alpha, beta}(w) = X(w) / (|X(w)| + eps)^gamma * (0.04 + j*w)^alpha * exp(j * beta * pi * w_norm^2)

where w_norm = f / (f_s / 2) in [0, 1] is normalized frequency and w = pi * w_norm in [0, pi].
Setting gamma = 0 yields the **Pre-Signal Transform** — a linear,
exactly invertible, epsilon-free operator that preserves full spectral envelope information
while de-dispersing causal physical filter phase (beta < 0) and applying mild causal
fractional differentiation (alpha = +0.35):

    P_{alpha, beta}(w) = X(w) * (0.04 + j*w)^alpha * exp(j * beta * pi * w_norm^2).

Physical Scaling Law for beta*
------------------------------
The maximum group-delay shift induced at Nyquist (w_norm = 1) is:

    Delta_t_max = 2 * |beta| / f_s   [seconds]

Matching Delta_t_max to the characteristic physical event/cycle duration tau_event
predicts the optimal dispersion parameter from first principles:

    beta* = -0.5 * f_s * tau_event

Examples verified across 5 sampling rates:
  - Speech glottal impulse (f_s = 16 kHz, tau ~ 1.9 ms):  beta* = -15.2  (empirical: -15)
  - Gait step @ 64 Hz  (f_s = 64 Hz,  tau ~ 625 ms):      beta* = -20.0  (empirical: -20)
  - Gait step @ 50 Hz  (f_s = 50 Hz,  tau ~ 600 ms):      beta* = -15.0  (empirical: -15)
  - Gait step @ 20 Hz  (f_s = 20 Hz,  tau ~ 600 ms):      beta* =  -6.0  (empirical:  -6)
  - PD wrist tremor @ 100 Hz (f_s = 100 Hz, tau ~ 300 ms): beta* = -15.0 (empirical: -15)

License: Apache 2.0
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.fft import dct as fft_dct


FEATURE_NAMES_57: List[str] = (
    [
        "mean_dc",
        "log_energy",
        "skewness",
        "log_kurtosis",
        "crest_factor",
        "top10_energy_conc",
        "impact_energy",
        "shimmer",
        "jitter",
        "pre_post_asymmetry",
    ]
    + [f"mw_mean_dct_{i}" for i in range(6)]
    + [f"mw_std_dct_{i}" for i in range(4)]
    + [f"mw_logmag_mean_{i}" for i in range(8)]
    + [f"mw_logmag_std_{i}" for i in range(8)]
    + [f"mw_plv_{i}" for i in range(5)]
    + [f"mw_cos_phase_{i}" for i in range(4)]
    + [f"mw_sin_phase_{i}" for i in range(1, 5)]
    + [f"global_autocorr_dct_{i}" for i in range(8)]
)


@dataclass(frozen=True)
class LinearPreSignalPreset:
    """Domain preset for the unified Linear Dispersive Pre-Signal pipeline."""
    name: str
    fs: float
    event_duration_s: float
    alpha: float = 0.35
    gamma: float = 0.0
    beta: float = -15.0
    half_w_ms: float = 2.5
    k_pool: int = 24
    quality_mode: str = "CF"
    keep_frac: float = 0.50


SPEECH_LINEAR_PRESET = LinearPreSignalPreset(
    name="speech_16khz",
    fs=16000.0,
    event_duration_s=0.0019,
    beta=-15.0,
    half_w_ms=2.5,
    k_pool=24,
    quality_mode="CF",
    keep_frac=0.50,
)

DAPHNET_LINEAR_PRESET = LinearPreSignalPreset(
    name="parkinson_daphnet_64hz",
    fs=64.0,
    event_duration_s=0.625,
    beta=-20.0,
    half_w_ms=320.0,
    k_pool=8,
    quality_mode="CS",
    keep_frac=0.50,
)

PADS_LINEAR_PRESET = LinearPreSignalPreset(
    name="parkinson_pads_100hz",
    fs=100.0,
    event_duration_s=0.30,
    beta=-15.0,
    half_w_ms=250.0,
    k_pool=12,
    quality_mode="CS",
    keep_frac=0.50,
)

GAIT_20HZ_LINEAR_PRESET = LinearPreSignalPreset(
    name="gait_20hz",
    fs=20.0,
    event_duration_s=0.60,
    beta=-6.0,
    half_w_ms=450.0,
    k_pool=8,
    quality_mode="CS",
    keep_frac=0.50,
)

GAIT_50HZ_LINEAR_PRESET = LinearPreSignalPreset(
    name="gait_50hz",
    fs=50.0,
    event_duration_s=0.60,
    beta=-15.0,
    half_w_ms=350.0,
    k_pool=8,
    quality_mode="CS",
    keep_frac=0.50,
)


def predict_physical_beta(fs: float, event_duration_s: float) -> float:
    """
    Predict the optimal causal de-dispersion parameter beta* from sampling rate f_s
    and physical origin event / cycle duration tau_event (in seconds):

        Delta_t_max = 2 * |beta| / f_s  =>  beta* = -0.5 * f_s * tau_event

    Verified across 5 sampling rates:
      - Speech glottal impulse (16 kHz, 1.9 ms):    beta* = -15.2 (empirical: -15)
      - Gait step @ 64 Hz  (64 Hz, 625 ms):         beta* = -20.0 (empirical: -20)
      - Gait step @ 50 Hz  (50 Hz, 600 ms):         beta* = -15.0 (empirical: -15)
      - Gait step @ 20 Hz  (20 Hz, 600 ms):         beta* =  -6.0 (empirical:  -6)
      - PD wrist tremor @ 100 Hz (100 Hz, 300 ms):  beta* = -15.0 (empirical: -15)
    """
    return float(-0.5 * float(fs) * float(event_duration_s))


def augment_3d_magnitudes(W: np.ndarray) -> np.ndarray:
    """
    For multi-axis inertial arrays W of shape (M, N, C) where C >= 3 and C % 3 == 0,
    append the rotation-invariant 3D Euclidean magnitude sqrt(x^2 + y^2 + z^2)
    for each triaxial sensor group.
    """
    if W.ndim != 3:
        raise ValueError(f"Expected 3D array (M, N, C), got shape {W.shape}")
    C = W.shape[2]
    if C < 3 or (C % 3) != 0:
        return W
    mags = [
        np.sqrt(np.sum(W[:, :, i : i + 3] ** 2, axis=2, keepdims=True))
        for i in range(0, C, 3)
    ]
    return np.concatenate([W] + mags, axis=2)


def linear_presignal_transform(
    x: np.ndarray,
    fs: float,
    alpha: float = 0.35,
    beta: float = -15.0,
    gamma: float = 0.0,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Apply the (Linear) Dispersive Pre-Signal Transform along the time axis.

    Parameters
    ----------
    x : np.ndarray
        Input signal(s) of shape (N,) [1D] or (M, N, C) [batched multi-channel].
    fs : float
        Sampling rate in Hz.
    alpha : float, default=0.35
        Fractional derivative order (transient emphasis).
    beta : float, default=-15.0
        Quadratic phase dispersion parameter (beta < 0 de-disperses causal filters).
    gamma : float, default=0.0
        Optional magnitude whitening exponent. At gamma=0.0 (default), the operator
        is 100% linear, epsilon-free, and exactly invertible for zero-mean signals.
    eps : float, default=1e-5
        Stabilizer used only when gamma != 0.0.

    Returns
    -------
    p : np.ndarray
        Transformed pre-signal with the same shape as x.
    """
    arr = np.asarray(x, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :, None]
    elif arr.ndim == 2:
        arr = arr[:, :, None]

    M, N, C = arr.shape
    x0 = arr - np.mean(arr, axis=1, keepdims=True)
    Xf = np.fft.rfft(x0, axis=1)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    w_norm = freqs / (fs / 2.0 + 1e-12)  # [0, 1]
    omega = np.pi * w_norm

    # Exact causal fractional derivative (0.04 + j*omega)^alpha and quadratic dispersion exp(j*beta*pi*w_norm^2)
    frac_op = np.power(0.04 + 1j * omega, alpha)
    phase = beta * np.pi * (w_norm ** 2)
    disp_op = np.exp(1j * phase)
    H_1d = frac_op * disp_op
    # Keep Nyquist bin purely real for even N to guarantee exact real-signal invertibility.
    if N % 2 == 0:
        H_1d[-1] = np.abs(H_1d[-1])
    H = H_1d[None, :, None]

    if gamma != 0.0:
        mag = np.abs(Xf)
        max_m = np.max(mag, axis=1, keepdims=True) + 1e-9
        mag_rel = (mag + eps + 0.03 * max_m) / max_m
        inv_w = np.clip(np.power(mag_rel, -gamma), 1e-6, 1e6)
        Pf = Xf * inv_w * H
    else:
        Pf = Xf * H

    p = np.fft.irfft(Pf, n=N, axis=1)
    if was_1d:
        return p[0, :, 0]
    if x.ndim == 2:
        return p[:, :, 0]
    return p


def inverse_linear_presignal_transform(
    p: np.ndarray,
    fs: float,
    alpha: float = 0.35,
    beta: float = -15.0,
) -> np.ndarray:
    """
    Exact analytical inverse of the Linear Dispersive Pre-Signal Transform (gamma = 0)
    for zero-mean signals:

        X(w) = P(w) * (0.04 + j*omega)^{-alpha} * exp(-j * beta * pi * w_norm^2).
    """
    arr = np.asarray(p, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :, None]
    elif arr.ndim == 2:
        arr = arr[:, :, None]

    M, N, C = arr.shape
    Pf = np.fft.rfft(arr, axis=1)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    w_norm = freqs / (fs / 2.0 + 1e-12)
    omega = np.pi * w_norm

    frac_op = np.power(0.04 + 1j * omega, alpha)
    disp_op = np.exp(1j * beta * np.pi * (w_norm ** 2))
    H_1d = frac_op * disp_op
    if N % 2 == 0:
        H_1d[-1] = np.abs(H_1d[-1])
    inv_H = np.zeros_like(H_1d, dtype=np.complex128)
    inv_H[1:] = 1.0 / H_1d[1:]
    Xf = Pf * inv_H[None, :, None]
    x_rec = np.fft.irfft(Xf, n=N, axis=1)
    if was_1d:
        return x_rec[0, :, 0]
    if p.ndim == 2:
        return x_rec[:, :, 0]
    return x_rec


def estimate_microwindow_half_width_ms(
    W_train: np.ndarray,
    fs: float,
    beta: float,
    alpha: float = 0.35,
    energy_frac: float = 0.80,
    max_half_ms: float = 600.0,
) -> float:
    """
    Automatically estimate the micro-window half-width L_{80%} (in ms) strictly on
    training signals as the symmetric radius around detected peaks capturing
    `energy_frac` (default 80%) of the local energy envelope.
    """
    W = np.asarray(W_train, dtype=np.float64)
    if W.ndim == 2:
        W = W[:, :, None]
    P = linear_presignal_transform(W, fs=fs, alpha=alpha, beta=beta, gamma=0.0)
    M, N, C = P.shape
    max_r = max(4, min(N // 4, int(round(fs * max_half_ms / 1000.0))))
    P_pad = np.pad(P ** 2, ((0, 0), (max_r, max_r), (0, 0)), mode="constant")
    pk = np.argmax(np.abs(P), axis=1)  # (M, C)

    radii = []
    for i in range(min(M, 500)):
        for c in range(C):
            center = pk[i, c] + max_r
            e_win = P_pad[i, center - max_r : center + max_r + 1, c]
            tot = float(np.sum(e_win)) + 1e-12
            cum = float(e_win[max_r])
            r_found = max_r
            for r in range(1, max_r + 1):
                cum += float(e_win[max_r - r] + e_win[max_r + r])
                if cum / tot >= energy_frac:
                    r_found = r
                    break
            radii.append(r_found)
    med_r = float(np.median(radii))
    return float(1000.0 * med_r / fs)


def extract_linear_presignal_features(
    W_raw: np.ndarray,
    fs: float,
    beta: float,
    alpha: float = 0.35,
    gamma: float = 0.0,
    half_w_ms: float = 2.5,
    k_pool: int = 24,
    quality_mode: str = "CF",
    keep_frac: float = 0.50,
    augment_3d_mag: bool = True,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Extract the unified 57-feature-per-channel Pre-Signal representation with
    in-place quality-gated micro-window aggregation.

    Parameters
    ----------
    W_raw : np.ndarray
        Input signals of shape (M, N, C) or (M, N) or (N,).
    fs : float
        Sampling rate in Hz.
    beta : float
        Quadratic phase dispersion parameter (use predict_physical_beta(fs, tau_event)).
    alpha : float, default=0.35
        Fractional derivative order.
    gamma : float, default=0.0
        Optional magnitude whitening exponent (0.0 = linear & invertible).
    half_w_ms : float, default=2.5
        Micro-window half-width in milliseconds.
    k_pool : int, default=24
        Number of candidate peak segments extracted per channel.
    quality_mode : {'blind', 'CF', 'CS', 'Q1_crest', 'Q4_cons'}, default='CF'
        In-place micro-window selection criterion:
          - 'blind': average all k_pool micro-windows (no filtering)
          - 'CF' (alias 'Q1_crest'): Crest-Factor selection; keep top `keep_frac` most
            impulsive micro-windows |m[0]|/RMS(m) (ideal for intermittent/speech signals)
          - 'CS' (alias 'Q4_cons'): Consensus selection; keep top `keep_frac` most
            morphologically consistent micro-windows (ideal for quasi-periodic inertial signals)
    keep_frac : float, default=0.50
        Fraction of candidate micro-windows retained in-place (default Top-50%).
    augment_3d_mag : bool, default=True
        If True and C >= 3 (multiple of 3), append 3D Euclidean magnitude channels.

    Returns
    -------
    X : np.ndarray of shape (M, 57 * C_eff)
        Feature matrix (or 1D vector of length 57 * C_eff if input was 1D).
    """
    arr = np.asarray(W_raw, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :, None]
    elif arr.ndim == 2:
        arr = arr[:, :, None]

    W = augment_3d_magnitudes(arr) if augment_3d_mag else arr
    M, N, C = W.shape
    P = linear_presignal_transform(W, fs=fs, alpha=alpha, beta=beta, gamma=gamma, eps=eps)
    P0 = P - np.mean(P, axis=1, keepdims=True)

    # --- 14 Global signal statistics (6 waveform + 8 autocorrelation DCT) ---
    mean_dc = np.mean(W, axis=1)
    var = np.mean(P0 ** 2, axis=1) + 1e-10
    st = np.sqrt(var)
    energy_p = np.log1p(st)
    skew = np.mean(P0 ** 3, axis=1) / (var ** 1.5)
    kurt = np.log1p(np.maximum(0.0, np.mean(P0 ** 4, axis=1) / (var ** 2)))
    crest = np.max(np.abs(P0), axis=1) / st
    e_sorted = np.sort(P0 ** 2, axis=1)[:, ::-1, :]
    conc = np.sum(e_sorted[:, : max(1, N // 10), :], axis=1) / (np.sum(e_sorted, axis=1) + 1e-10)

    P_f = np.fft.rfft(P0, axis=1)
    ac = np.fft.irfft(np.abs(P_f) ** 2, n=N, axis=1)
    ac_n = ac / (ac[:, 0:1, :] + 1e-8)
    ac_dct = fft_dct(ac_n[:, 1 : N // 2, :], type=2, norm="ortho", axis=1)[:, :8, :].reshape(M, -1)

    # --- 43 Quality-gated micro-window features ---
    abs_P = np.abs(P0)
    seg_splits = np.array_split(np.arange(N), k_pool)
    peak_idx = np.stack([seg[0] + np.argmax(abs_P[:, seg, :], axis=1) for seg in seg_splits], axis=2)

    half_w = max(2, min(N // 2 - 2, int(round(fs * half_w_ms / 1000.0))))
    L_win = 2 * half_w + 1
    P_pad = np.pad(P0, ((0, 0), (half_w, half_w), (0, 0)), mode="constant")

    m_grid = np.arange(M)[:, None, None, None]
    c_grid = np.arange(C)[None, :, None, None]
    offsets = np.arange(L_win)[None, None, None, :]
    snippets = P_pad[m_grid, peak_idx[:, :, :, None] + offsets, c_grid]
    snippets = snippets * np.where(snippets[:, :, :, half_w : half_w + 1] >= 0, 1.0, -1.0)

    sn_rms = np.sqrt(np.mean(snippets ** 2, axis=3)) + 1e-9
    local_crest = np.abs(snippets[:, :, :, half_w]) / sn_rms

    win_tap = np.hanning(L_win)[None, None, None, :]
    sn_w = snippets * win_tap
    norms = np.linalg.norm(sn_w, axis=3, keepdims=True) + 1e-8
    sn_norm = sn_w / norms

    k_keep = max(2, min(k_pool, int(round(k_pool * keep_frac))))
    if quality_mode == "blind":
        sel = np.ones((M, C, k_pool), dtype=np.float64)
    elif quality_mode in ("CF", "Q1_crest"):
        top_idx = np.argsort(local_crest, axis=2)[:, :, -k_keep:]
        sel = np.zeros((M, C, k_pool), dtype=np.float64)
        np.put_along_axis(sel, top_idx, 1.0, axis=2)
    elif quality_mode in ("CS", "Q4_cons"):
        init_mean = np.mean(sn_norm, axis=2, keepdims=True)
        init_mean /= np.linalg.norm(init_mean, axis=3, keepdims=True) + 1e-9
        cons = np.sum(sn_norm * init_mean, axis=3)
        top_idx = np.argsort(cons, axis=2)[:, :, -k_keep:]
        sel = np.zeros((M, C, k_pool), dtype=np.float64)
        np.put_along_axis(sel, top_idx, 1.0, axis=2)
    else:
        raise ValueError(f"Unknown quality_mode={quality_mode!r}. Expected 'blind', 'CF', or 'CS'.")

    w = sel / (np.sum(sel, axis=2, keepdims=True) + 1e-12)
    mean_snip = np.sum(sn_norm * w[:, :, :, None], axis=2)
    std_snip = np.sqrt(np.sum(w[:, :, :, None] * ((sn_norm - mean_snip[:, :, None, :]) ** 2), axis=2) + 1e-12)

    n0 = norms[:, :, :, 0]
    m_n0 = np.sum(n0 * w, axis=2)
    s_n0 = np.sqrt(np.sum(w * ((n0 - m_n0[:, :, None]) ** 2), axis=2) + 1e-12)
    impact_energy = np.log1p(m_n0)
    shimmer = s_n0 / (m_n0 + 1e-8)

    jitter = np.zeros((M, C), dtype=np.float64)
    for i in range(M):
        for c in range(C):
            pks = peak_idx[i, c, sel[i, c] > 0.5]
            if len(pks) > 2:
                iv = np.diff(np.sort(pks)).astype(np.float64)
                jitter[i, c] = np.std(iv) / (np.mean(iv) + 1e-6)

    pre_e = np.sum(mean_snip[:, :, :half_w] ** 2, axis=2)
    post_e = np.sum(mean_snip[:, :, half_w + 1 :] ** 2, axis=2)
    asym = (post_e - pre_e) / (post_e + pre_e + 1e-6)

    snip_dct = fft_dct(mean_snip, type=2, norm="ortho", axis=2)[:, :, : min(6, L_win)].reshape(M, -1)
    std_dct = fft_dct(std_snip, type=2, norm="ortho", axis=2)[:, :, : min(4, L_win)].reshape(M, -1)

    n_fft = max(16, 1 << int(np.ceil(np.log2(L_win))))
    padded = np.zeros((M, C, k_pool, n_fft), dtype=np.float64)
    padded[:, :, :, : half_w + 1] = sn_norm[:, :, :, half_w:]
    padded[:, :, :, n_fft - half_w :] = sn_norm[:, :, :, :half_w]

    W_fft = np.fft.rfft(padded, n=n_fft, axis=3)
    mag_w = np.abs(W_fft) + 1e-6
    log_mag = np.log1p(mag_w / 1e-3)
    unit_ph = W_fft / mag_w

    idx_b = np.linspace(0, W_fft.shape[3] - 1, min(8, W_fft.shape[3])).astype(int)
    lm_b = log_mag[:, :, :, idx_b]
    mean_lm_3 = np.sum(lm_b * w[:, :, :, None], axis=2)
    std_lm_3 = np.sqrt(np.sum(w[:, :, :, None] * ((lm_b - mean_lm_3[:, :, None, :]) ** 2), axis=2) + 1e-12)
    mean_lm = mean_lm_3.reshape(M, -1)
    std_lm = std_lm_3.reshape(M, -1)

    mean_ph = np.sum(unit_ph[:, :, :, idx_b] * w[:, :, :, None], axis=2)
    plv = np.abs(mean_ph[:, :, : min(5, len(idx_b))]).reshape(M, -1)
    cos_ph = np.real(mean_ph[:, :, : min(4, len(idx_b))]).reshape(M, -1)
    sin_ph = np.imag(mean_ph[:, :, 1 : min(5, len(idx_b))]).reshape(M, -1)

    X_out = np.hstack([
        mean_dc, energy_p, skew, kurt, crest, conc,
        impact_energy, shimmer, jitter, asym,
        snip_dct, std_dct, mean_lm, std_lm, plv, cos_ph, sin_ph, ac_dct,
    ])
    X_out = np.nan_to_num(X_out.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X_out[0] if was_1d else X_out
