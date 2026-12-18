"""
Unified 3-Level Feature Extraction from the Pre-Signal Transform.

This module implements a domain-agnostic, hierarchical feature representation
structured into three physical levels:

  Level 1 (Full-Signal / File-Level, 41 features):
      Blindly estimated medium parameters (gamma*, alpha*, beta*), focusing
      gains (Delta Kurtosis, Delta Entropy), global concentration statistics,
      local focal curvature, and global Modified Group Delay (MGD).

  Level 2 (Micro-Window Singularity Level, 59 features):
      Peak-locked micro-windows w_k[m] centered at each detected singularity
      t_k = 0: time-domain silhouette DCT (mean and cycle-to-cycle std),
      impact morphology (pre-dip, central spike, rebound, asymmetry), and
      Zero-Phase Singularity Silhouette Spectrum W_k(w) (shift-invariant
      mean log-magnitude, spectral variability, slope, centroid, flatness).

  Level 3 (Inter-Micro-Window & Cross-Channel Level, 30 + 4*P features):
      Inter-pulse Phase Locking Value PLV(w), even/odd phase symmetry,
      inter-singularity dynamics (F0 rate, jitter, shimmer, peak SNR),
      Pre-Signal autocorrelation symmetry ratio R_pp[tau1]/R_pp[tau2], and
      cross-channel Phase Pre-Signal (PHAT) coupling for multi-sensor setups.

Only the physical time scales (micro-window half-width, minimum inter-peak
spacing, and autocorrelation lag range) adapt to the sampling rate and physics
of the domain (speech vs. gait vs. tremor).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.fftpack import dct
from scipy.signal import find_peaks

from .transform import (
    PreSignalParams,
    cross_channel_phat,
    optimize_presignal_params,
    pre_signal_transform,
    signal_energy_entropy,
    signal_kurtosis,
)


@dataclass(frozen=True)
class DomainConfig:
    """Physical time-scale constants for a signal domain."""

    name: str
    fs: float
    micro_half_ms: float
    min_peak_dist_ms: float
    local_frame_ms: float
    mgd_frame_ms: float
    autocorr_min_s: float
    autocorr_max_s: float
    max_peaks: int = 80
    gamma_bounds: Tuple[float, float] = (0.45, 0.94)
    alpha_bounds: Tuple[float, float] = (-0.35, 0.75)
    beta_bounds: Tuple[float, float] = (-5.0, 5.0)
    eps_rel: float = 0.05
    eps_floor: float = 1e-6


SPEECH_CONFIG = DomainConfig(
    name="speech",
    fs=16000.0,
    micro_half_ms=1.5,       # +/- 1.5 ms around glottal closure instant
    min_peak_dist_ms=2.5,    # F0 <= 400 Hz
    local_frame_ms=50.0,     # 50 ms short-time kurtosis frames
    mgd_frame_ms=25.0,       # 25 ms MGD phase frames
    autocorr_min_s=0.0025,   # 400 Hz upper pitch bound
    autocorr_max_s=0.0160,   # 62.5 Hz lower pitch bound
    max_peaks=120,
)

GAIT_CONFIG = DomainConfig(
    name="gait",
    fs=50.0,
    micro_half_ms=140.0,     # +/- 140 ms around heel-strike shock
    min_peak_dist_ms=280.0,  # <= 3.5 steps/s
    local_frame_ms=1000.0,   # 1.0 s local kurtosis frames
    mgd_frame_ms=1280.0,     # 1.28 s MGD frames
    autocorr_min_s=0.30,     # 1 step ~0.45-0.65 s
    autocorr_max_s=1.50,     # 1 stride ~0.90-1.30 s
    max_peaks=24,
    eps_floor=1e-3,
)

TREMOR_CONFIG = DomainConfig(
    name="tremor",
    fs=100.0,
    micro_half_ms=120.0,     # +/- 120 ms around tremor / impact cycle
    min_peak_dist_ms=110.0,  # <= 9 Hz resting/postural tremor
    local_frame_ms=1000.0,   # 1.0 s local kurtosis frames
    mgd_frame_ms=1000.0,     # 1.0 s MGD frames
    autocorr_min_s=0.11,     # ~3-9 Hz tremor period
    autocorr_max_s=0.60,
    max_peaks=60,
    eps_floor=1e-3,
)


def _bin_array(arr: np.ndarray, n_bins: int) -> np.ndarray:
    """Average-pool a 1D array into exactly n_bins uniform bins."""
    if arr.size == 0:
        return np.zeros(n_bins, dtype=np.float64)
    if arr.size < n_bins:
        return np.interp(
            np.linspace(0.0, 1.0, n_bins),
            np.linspace(0.0, 1.0, arr.size),
            arr,
        )
    edges = np.linspace(0, arr.size, n_bins + 1, dtype=int)
    out = np.empty(n_bins, dtype=np.float64)
    for i in range(n_bins):
        seg = arr[edges[i] : max(edges[i] + 1, edges[i + 1])]
        out[i] = float(np.mean(seg))
    return out


def _safe_dct(vec: np.ndarray, n_coeffs: int) -> np.ndarray:
    """Compute orthonormal DCT-II truncated or zero-padded to n_coeffs."""
    if vec.size == 0:
        return np.zeros(n_coeffs, dtype=np.float64)
    c = dct(vec, type=2, norm="ortho")
    if c.size >= n_coeffs:
        return c[:n_coeffs]
    out = np.zeros(n_coeffs, dtype=np.float64)
    out[: c.size] = c
    return out


def _skewness(x: np.ndarray) -> float:
    x_c = x - np.mean(x)
    s = np.std(x_c)
    if s < 1e-12:
        return 0.0
    return float(np.mean((x_c / s) ** 3))


def _crest_factor(x: np.ndarray) -> float:
    s = np.std(x)
    if s < 1e-12:
        return 0.0
    return float(np.max(np.abs(x)) / s)


def _compute_mgd_stats(x: np.ndarray, fs: float, frame_ms: float, n_ceps: int = 8) -> np.ndarray:
    """
    Compute Modified Group Delay (MGD) phase DCT statistics across short frames:
    returns [mean (n_ceps), std (n_ceps), delta_std (n_ceps)] -> 3 * n_ceps values.
    """
    n_frame = max(32, int(round(fs * frame_ms / 1000.0)))
    n_frame = min(n_frame, len(x))
    hop = max(16, n_frame // 2)
    n_fft = 1 << int(np.ceil(np.log2(max(64, n_frame))))

    win = np.hanning(n_frame)
    n_idx = np.arange(n_frame, dtype=np.float64)

    frames_dct = []
    if len(x) <= n_frame:
        starts = [0]
    else:
        starts = list(range(0, len(x) - n_frame + 1, hop))
        if len(starts) > 80:
            sel = np.linspace(0, len(starts) - 1, 80, dtype=int)
            starts = [starts[i] for i in sel]

    for st in starts:
        seg = x[st : st + n_frame]
        if len(seg) < n_frame:
            seg = np.pad(seg, (0, n_frame - len(seg)))
        seg = (seg - np.mean(seg)) * win
        if np.std(seg) < 1e-12:
            continue
        X = np.fft.rfft(seg, n=n_fft)
        Y = np.fft.rfft(seg * n_idx, n=n_fft)
        # Cepstrally smoothed magnitude envelope to stabilize denominator
        log_mag = np.log(np.abs(X) + 1e-10)
        ceps = np.fft.irfft(log_mag)
        lifter = np.zeros_like(ceps)
        q = min(12, len(ceps) // 4)
        lifter[:q] = 1.0
        if q > 1:
            lifter[-q + 1 :] = 1.0
        smooth_mag = np.exp(np.fft.rfft(ceps * lifter, n=len(ceps)).real)[: len(X)]
        denom = np.power(smooth_mag + 1e-8, 2.0 * 0.6)
        tau = (X.real * Y.real + X.imag * Y.imag) / denom
        tau = np.sign(tau) * np.power(np.abs(tau) + 1e-12, 0.4)
        frames_dct.append(_safe_dct(tau, n_ceps))

    if not frames_dct:
        return np.zeros(3 * n_ceps, dtype=np.float64)

    mat = np.vstack(frames_dct)
    mean_v = np.mean(mat, axis=0)
    std_v = np.std(mat, axis=0)
    if mat.shape[0] > 1:
        delta_std = np.std(np.diff(mat, axis=0), axis=0)
    else:
        delta_std = np.zeros(n_ceps, dtype=np.float64)
    return np.concatenate([mean_v, std_v, delta_std])


def _extract_level1(
    x: np.ndarray,
    p_opt: np.ndarray,
    params: PreSignalParams,
    cfg: DomainConfig,
) -> np.ndarray:
    """Level 1 (Full-Signal / File-Level, 41 features)."""
    delta_log_kurt = np.log1p(max(0.0, params.kurtosis_focused)) - np.log1p(
        max(0.0, params.kurtosis_raw)
    )
    delta_ent = params.entropy_focused - params.entropy_raw

    # Local short-time kurtosis across sub-frames
    n_loc = max(16, int(round(cfg.fs * cfg.local_frame_ms / 1000.0)))
    hop = max(8, n_loc // 2)
    loc_k = []
    if len(p_opt) >= n_loc:
        for st in range(0, len(p_opt) - n_loc + 1, hop):
            loc_k.append(np.log1p(max(0.0, signal_kurtosis(p_opt[st : st + n_loc]))))
    if not loc_k:
        loc_k = [np.log1p(max(0.0, params.kurtosis_focused))]

    # Local focal curvature around (gamma*, alpha*, beta*)
    a_lo = float(np.clip(params.alpha - 0.30, cfg.alpha_bounds[0], cfg.alpha_bounds[1]))
    a_hi = float(np.clip(params.alpha + 0.30, cfg.alpha_bounds[0], cfg.alpha_bounds[1]))
    p_lo = pre_signal_transform(
        x, gamma=params.gamma, alpha=a_lo, beta=params.beta, eps_rel=cfg.eps_rel, eps_floor=cfg.eps_floor
    )
    p_hi = pre_signal_transform(
        x, gamma=params.gamma, alpha=a_hi, beta=params.beta, eps_rel=cfg.eps_rel, eps_floor=cfg.eps_floor
    )
    p_ph = pre_signal_transform(
        x, gamma=0.92, alpha=0.0, beta=0.0, eps_rel=cfg.eps_rel, eps_floor=cfg.eps_floor
    )

    curv_feats = np.array(
        [
            np.log1p(max(0.0, signal_kurtosis(p_lo))),
            _crest_factor(p_lo),
            np.log1p(max(0.0, signal_kurtosis(p_hi))),
            _crest_factor(p_hi),
            np.log1p(max(0.0, signal_kurtosis(p_ph))),
            _crest_factor(p_ph),
        ],
        dtype=np.float64,
    )

    mgd_feats = _compute_mgd_stats(x, cfg.fs, cfg.mgd_frame_ms, n_ceps=8)

    head = np.array(
        [
            float(np.mean(x)),
            float(np.std(x)),
            params.gamma,
            params.alpha,
            params.beta,
            delta_log_kurt,
            delta_ent,
            np.log1p(max(0.0, params.kurtosis_focused)),
            _skewness(p_opt),
            _crest_factor(p_opt),
            params.entropy_focused,
            float(np.mean(loc_k)),
            float(np.std(loc_k)),
        ],
        dtype=np.float64,
    )
    return np.concatenate([head, curv_feats, mgd_feats])


def _detect_singularities(
    p_opt: np.ndarray, cfg: DomainConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Detect singularity impact peaks t_k in p_opt and extract polarity-aligned
    Hann-windowed micro-windows w_k[m] centered at t_k = 0.
    """
    half_m = max(4, int(round(cfg.fs * cfg.micro_half_ms / 1000.0)))
    min_dist = max(2, int(round(cfg.fs * cfg.min_peak_dist_ms / 1000.0)))

    n = len(p_opt)
    if n < 2 * half_m + 3:
        return np.array([], dtype=int), np.empty((0, 2 * half_m + 1)), np.array([]), half_m

    abs_p = np.abs(p_opt)
    # Exclude edges where full micro-window cannot fit
    interior = abs_p[half_m : n - half_m]
    med = float(np.median(interior))
    mad = float(np.median(np.abs(interior - med))) + 1e-12
    height_thr = med + 1.5 * mad

    peaks_rel, props = find_peaks(interior, distance=min_dist, height=height_thr)
    if len(peaks_rel) < 2:
        peaks_rel, props = find_peaks(interior, distance=min_dist)

    if len(peaks_rel) == 0:
        return np.array([], dtype=int), np.empty((0, 2 * half_m + 1)), np.array([]), half_m

    # Keep top max_peaks by amplitude, then sort chronologically
    if len(peaks_rel) > cfg.max_peaks:
        heights = interior[peaks_rel]
        top_idx = np.argsort(heights)[-cfg.max_peaks :]
        peaks_rel = np.sort(peaks_rel[top_idx])

    peak_idx = peaks_rel + half_m
    win = np.hanning(2 * half_m + 1)
    windows = []
    amps = []
    for tk in peak_idx:
        seg = p_opt[tk - half_m : tk + half_m + 1].copy()
        sign = 1.0 if p_opt[tk] >= 0.0 else -1.0
        seg = seg * sign
        rms = float(np.sqrt(np.mean(seg * seg))) + 1e-12
        windows.append((seg / rms) * win)
        amps.append(float(abs_p[tk]))

    return peak_idx, np.vstack(windows), np.array(amps, dtype=np.float64), half_m


def _extract_level2_and_3(
    p_opt: np.ndarray,
    P_opt: np.ndarray,
    cfg: DomainConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract Level 2 (Micro-Window Singularity, 59 features) and
    Level 3 (Inter-Micro-Window Relational, 30 features).
    """
    peak_idx, windows, amps, half_m = _detect_singularities(p_opt, cfg)

    if windows.shape[0] == 0:
        return np.zeros(60, dtype=np.float64), np.zeros(30, dtype=np.float64)

    # --- LEVEL 2A: Time-Domain Singularity Silhouette ---
    mean_sil = np.mean(windows, axis=0)
    std_sil = np.std(windows, axis=0) if windows.shape[0] > 1 else np.zeros_like(mean_sil)

    dct_mean = _safe_dct(mean_sil, 12)
    dct_std = _safe_dct(std_sil, 10)

    c_idx = half_m
    pre_seg = mean_sil[:c_idx]
    post_seg = mean_sil[c_idx + 1 :]
    e_pre = float(np.sum(pre_seg * pre_seg)) + 1e-12
    e_post = float(np.sum(post_seg * post_seg)) + 1e-12

    peak_central = float(mean_sil[c_idx])
    pre_dip = float(np.min(pre_seg)) if pre_seg.size > 0 else 0.0
    post_drop = float(np.min(post_seg)) if post_seg.size > 0 else 0.0
    rebound = float(np.max(post_seg[max(1, len(post_seg) // 4) :])) if post_seg.size > 2 else 0.0
    asym_ratio = float(np.log(e_post / e_pre))
    impact_energy = float(np.log1p(np.mean(amps) / (cfg.eps_floor + 1e-7)))

    morph = np.array(
        [peak_central, pre_dip, post_drop, rebound, asym_ratio, impact_energy], dtype=np.float64
    )

    # --- LEVEL 2B: Zero-Phase Singularity Silhouette Spectrum W_k(w) ---
    # Circular shift so t_k (index half_m) is placed at index 0 (zero-phase center)
    win_len = windows.shape[1]
    n_fft = max(64, 1 << int(np.ceil(np.log2(win_len))))
    # Place right half at [0:half_m+1] and left half at [n_fft-half_m:n_fft]
    zp_buf = np.zeros((windows.shape[0], n_fft), dtype=np.float64)
    zp_buf[:, : half_m + 1] = windows[:, half_m:]
    zp_buf[:, n_fft - half_m :] = windows[:, :half_m]

    W = np.fft.rfft(zp_buf, axis=1)
    # Exclude DC bin (0)
    W_ac = W[:, 1:]
    log_mag = np.log(np.abs(W_ac) + 1e-10)
    mu_mag_raw = np.mean(log_mag, axis=0)
    sd_mag_raw = np.std(log_mag, axis=0) if windows.shape[0] > 1 else np.zeros_like(mu_mag_raw)

    mu_mag_16 = _bin_array(mu_mag_raw, 16)
    sd_mag_12 = _bin_array(sd_mag_raw, 12)

    # Spectral slope, centroid, flatness, high/low ratio
    freqs_norm = np.linspace(0.0, 1.0, mu_mag_raw.size)
    lin_mag = np.exp(mu_mag_raw)
    lin_sum = float(np.sum(lin_mag)) + 1e-12
    spec_slope = float(np.polyfit(freqs_norm, mu_mag_raw, 1)[0]) if mu_mag_raw.size > 2 else 0.0
    spec_centroid = float(np.sum(freqs_norm * lin_mag) / lin_sum)
    spec_flatness = float(np.exp(np.mean(mu_mag_raw)) / (np.mean(lin_mag) + 1e-12))
    mid = max(1, mu_mag_raw.size // 2)
    spec_hl_ratio = float(np.mean(mu_mag_raw[mid:]) - np.mean(mu_mag_raw[:mid]))

    spec_summary = np.array([spec_slope, spec_centroid, spec_flatness, spec_hl_ratio], dtype=np.float64)

    level2 = np.concatenate([dct_mean, dct_std, morph, mu_mag_16, sd_mag_12, spec_summary])

    # --- LEVEL 3A: Inter-Singularity Phase Locking Value PLV(w) ---
    phases = np.angle(W_ac)
    unit_phasors = np.exp(1j * phases)
    mean_phasor = np.mean(unit_phasors, axis=0)
    plv_raw = np.abs(mean_phasor)

    plv_12 = _bin_array(plv_raw, 12)
    plv_stats = np.array([float(np.mean(plv_raw)), float(np.std(plv_raw))], dtype=np.float64)

    cos_phi = mean_phasor.real
    sin_phi = mean_phasor.imag
    phase_sym = np.array(
        [
            float(np.mean(cos_phi)),
            float(np.mean(cos_phi[mid:])),
            float(np.mean(sin_phi)),
            float(np.mean(sin_phi[mid:])),
        ],
        dtype=np.float64,
    )

    # --- LEVEL 3B: Inter-Singularity Rhythm & Dynamics (F0, Jitter, Shimmer) ---
    if len(peak_idx) >= 2:
        dt = np.diff(peak_idx) / cfg.fs
        valid_dt = dt[dt > 1e-6]
        if valid_dt.size > 0:
            rates = 1.0 / valid_dt
            f0_mean = float(np.mean(rates))
            f0_std = float(np.std(rates))
            f0_iqr = float(np.percentile(rates, 75) - np.percentile(rates, 25))
            jitter = float(np.std(valid_dt) / (np.mean(valid_dt) + 1e-12))
        else:
            f0_mean = f0_std = f0_iqr = jitter = 0.0
    else:
        f0_mean = f0_std = f0_iqr = jitter = 0.0

    shimmer = float(np.std(amps) / (np.mean(amps) + 1e-12)) if amps.size > 1 else 0.0
    bg_rms = float(np.sqrt(np.mean(p_opt * p_opt))) + 1e-12
    peak_snr = float(np.mean(amps) / bg_rms)

    rhythm = np.array([f0_mean, f0_std, f0_iqr, jitter, shimmer, peak_snr], dtype=np.float64)

    # --- LEVEL 3C: Step-to-Stride / Period Autocorrelation R_pp[tau] ---
    r_pp = np.fft.irfft(np.abs(P_opt) ** 2, n=len(p_opt))
    r0 = float(r_pp[0]) + 1e-12
    r_norm = r_pp / r0

    lag_min = max(2, int(round(cfg.autocorr_min_s * cfg.fs)))
    lag_max = min(len(r_norm) // 2, int(round(cfg.autocorr_max_s * cfg.fs)))
    if lag_max > lag_min + 2:
        seg_r = r_norm[lag_min:lag_max]
        # First dominant peak tau1 in the lower half of the lag window
        search_end = max(lag_min + 2, min(lag_max, int(round(0.65 * (lag_min + lag_max)))))
        tau1_rel = int(np.argmax(r_norm[lag_min:search_end]))
        tau1_idx = lag_min + tau1_rel
        peak_tau1 = float(r_norm[tau1_idx])

        # Second harmonic peak tau2 around 2 * tau1 (+/- 20%)
        t2_lo = max(tau1_idx + 1, int(round(1.80 * tau1_idx)))
        t2_hi = min(len(r_norm) - 1, int(round(2.20 * tau1_idx)) + 1)
        if t2_hi > t2_lo:
            peak_tau2 = float(np.max(r_norm[t2_lo:t2_hi]))
        else:
            peak_tau2 = peak_tau1

        sym_ratio = float(peak_tau1 / (abs(peak_tau2) + 1e-6))
        sym_ratio = float(np.clip(sym_ratio, -2.0, 2.0))
        ac_dct = _safe_dct(seg_r, 3)
    else:
        peak_tau1 = peak_tau2 = sym_ratio = 0.0
        ac_dct = np.zeros(3, dtype=np.float64)

    autocorr_feats = np.concatenate([[peak_tau1, peak_tau2, sym_ratio], ac_dct])

    level3 = np.concatenate([plv_12, plv_stats, phase_sym, rhythm, autocorr_feats])
    return level2, level3


def extract_presignal_features(
    x: np.ndarray,
    cfg: DomainConfig,
    refine_opt: bool = True,
    return_dict: bool = False,
    fixed_params: Optional[PreSignalParams] = None,
):
    """
    Extract the unified 133-dimensional 3-level Pre-Signal feature vector
    from a single 1D signal using blind file-level parameter optimization.

    Parameters
    ----------
    x : np.ndarray
        1D input signal (either a full recording or a window belonging to a recording).
    cfg : DomainConfig
        Physical domain time scales (SPEECH_CONFIG, GAIT_CONFIG, or TREMOR_CONFIG).
    refine_opt : bool
        Whether to run Stage-2 Powell refinement after the Stage-1 coarse grid
        (ignored when fixed_params is provided).
    return_dict : bool
        If True, returns a dictionary with keys 'level1', 'level2', 'level3',
        'all', and 'params'. Otherwise returns the concatenated 1D array.
    fixed_params : Optional[PreSignalParams]
        If provided, uses these file-level (gamma*, alpha*, beta*) parameters
        instead of re-optimizing on short windows, preserving phase consistency
        across all windows of the same recording.
    """
    if fixed_params is None:
        p_opt, P_opt, params = optimize_presignal_params(
            x,
            gamma_bounds=cfg.gamma_bounds,
            alpha_bounds=cfg.alpha_bounds,
            beta_bounds=cfg.beta_bounds,
            eps_rel=cfg.eps_rel,
            eps_floor=cfg.eps_floor,
            refine=refine_opt,
        )
        # Canonical focused Pre-Signal for Level 2 & 3 when parameters vary per file
        p_l23, P_l23 = pre_signal_transform(
            x,
            gamma=0.85,
            alpha=0.40,
            beta=0.0,
            eps_rel=cfg.eps_rel,
            eps_floor=cfg.eps_floor,
            return_spectrum=True,
        )
    else:
        p_opt, P_opt = pre_signal_transform(
            x,
            gamma=fixed_params.gamma,
            alpha=fixed_params.alpha,
            beta=fixed_params.beta,
            eps_rel=cfg.eps_rel,
            eps_floor=cfg.eps_floor,
            return_spectrum=True,
        )
        params = PreSignalParams(
            gamma=fixed_params.gamma,
            alpha=fixed_params.alpha,
            beta=fixed_params.beta,
            kurtosis_raw=signal_kurtosis(x),
            kurtosis_focused=signal_kurtosis(p_opt),
            entropy_raw=signal_energy_entropy(x),
            entropy_focused=signal_energy_entropy(p_opt),
        )
        # File-level fixed parameters are already phase-consistent across all
        # windows of the recording, so Level 2 & 3 operate directly on p_opt.
        p_l23, P_l23 = p_opt, P_opt

    l1 = _extract_level1(x, p_opt, params, cfg)
    l2, l3 = _extract_level2_and_3(p_l23, P_l23, cfg)

    all_feats = np.nan_to_num(
        np.concatenate([l1, l2, l3]), nan=0.0, posinf=0.0, neginf=0.0
    )

    if return_dict:
        return {
            "level1": np.nan_to_num(l1, nan=0.0, posinf=0.0, neginf=0.0),
            "level2": np.nan_to_num(l2, nan=0.0, posinf=0.0, neginf=0.0),
            "level3": np.nan_to_num(l3, nan=0.0, posinf=0.0, neginf=0.0),
            "all": all_feats,
            "params": params,
        }
    return all_feats


def extract_multichannel_features(
    channels: List[np.ndarray],
    cfg: DomainConfig,
    pairs: Optional[List[Tuple[int, int]]] = None,
    refine_opt: bool = True,
    fixed_params_list: Optional[List[PreSignalParams]] = None,
) -> np.ndarray:
    """
    Extract unified 3-level Pre-Signal features across multiple synchronized
    channels (e.g., Acc + Gyro, or Ankle + Thigh + Trunk), plus 4 Level-3
    Cross-Channel Phase Pre-Signal (PHAT) coupling features per channel pair.
    """
    if fixed_params_list is not None:
        per_ch = [
            extract_presignal_features(ch, cfg, refine_opt=False, fixed_params=fp)
            for ch, fp in zip(channels, fixed_params_list)
        ]
    else:
        per_ch = [extract_presignal_features(ch, cfg, refine_opt=refine_opt) for ch in channels]

    if pairs is None:
        pairs = [(i, j) for i in range(len(channels)) for j in range(i + 1, len(channels))]

    phat_feats = []
    for i, j in pairs:
        c_ij = cross_channel_phat(
            channels[i], channels[j], gamma=0.85, eps_rel=cfg.eps_rel, eps_floor=cfg.eps_floor
        )
        mid = len(c_ij) // 2
        max_lag = max(2, int(round(0.25 * cfg.fs)))
        lo = max(0, mid - max_lag)
        hi = min(len(c_ij), mid + max_lag + 1)
        seg = c_ij[lo:hi]
        abs_seg = np.abs(seg)
        pk_rel = int(np.argmax(abs_seg))
        c0 = float(c_ij[mid])
        pk_val = float(seg[pk_rel])
        pk_lag_s = float((lo + pk_rel - mid) / cfg.fs)
        c_kurt = float(np.log1p(max(0.0, signal_kurtosis(c_ij))))
        phat_feats.extend([c0, pk_val, pk_lag_s, c_kurt])

    out = np.concatenate(per_ch + ([np.array(phat_feats, dtype=np.float64)] if phat_feats else []))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# =============================================================================
# MULTI-SCALE COHERENT FRACTIONAL PRE-SIGNAL EXTRACTOR (BATCH 3D VECTORIZED)
# =============================================================================

FRACTIONAL_ORDERS_DEFAULT: Tuple[Tuple[float, float], ...] = (
    (0.70, 0.0),
    (0.85, 0.4),
    (0.85, 0.8),
    (0.80, -0.4),
)


@dataclass
class InertialCalibration:
    """
    Thermal-noise floor statistics calibrated strictly on the training fold
    (zero leakage) to prevent static/low-energy windows from amplifying sensor noise.
    """

    eps_abs: np.ndarray            # (1, 1, C_aug)
    var_floors: List[np.ndarray]   # list of (1, C_aug) per fractional order
    p_std_floor: np.ndarray        # (1, C_aug)
    ac_eps_abs: np.ndarray         # (1, 1, C_aug)


def _augment_3d_magnitudes(W_raw: np.ndarray) -> np.ndarray:
    """Append Euclidean 3D norm for each consecutive 3-axis sensor triplet."""
    _, _, C = W_raw.shape
    extras = []
    for s in range(0, C - 2, 3):
        mag = np.sqrt(W_raw[:, :, s] ** 2 + W_raw[:, :, s + 1] ** 2 + W_raw[:, :, s + 2] ** 2)
        extras.append(mag[:, :, None])
    return np.concatenate([W_raw] + extras, axis=2) if extras else W_raw


def fit_inertial_calibration(
    W_train: np.ndarray,
    fs: float,
    orders: Tuple[Tuple[float, float], ...] = FRACTIONAL_ORDERS_DEFAULT,
    eps_quantile: float = 25.0,
) -> InertialCalibration:
    """
    Calibrate sensor thermal-noise floors strictly on training windows W_train (M, N, C).
    """
    W = _augment_3d_magnitudes(W_train)
    _, N, _ = W.shape
    W0 = W - np.mean(W, axis=1, keepdims=True)

    X = np.fft.rfft(W0, axis=1)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    wk = (2.0 * np.pi * freqs / fs)[None, :, None]
    mag = np.abs(X)

    max_per_win = np.max(mag, axis=1, keepdims=True)
    eps_abs = np.percentile(max_per_win, eps_quantile, axis=0, keepdims=True) * 0.35 + 1e-5
    ac_eps_abs = np.percentile(max_per_win, 20.0, axis=0, keepdims=True) * 0.30 + 1e-5
    reg = eps_abs + 0.03 * max_per_win

    var_floors = []
    p_std_floor = None
    for idx_o, (gamma, alpha) in enumerate(orders):
        phat = X / ((mag + reg) ** gamma)
        op_frac = (0.04 + 1j * wk) ** alpha
        P = np.fft.irfft(phat * op_frac, n=N, axis=1)
        P0 = P - np.mean(P, axis=1, keepdims=True)
        var = np.mean(P0 ** 2, axis=1)
        vf = np.percentile(var, 20.0, axis=0, keepdims=True) * 0.25 + 1e-8
        var_floors.append(vf)
        if idx_o == 1 or (gamma == 0.85 and alpha == 0.4):
            p_std_floor = np.percentile(np.std(P, axis=1, keepdims=True), 20.0, axis=0) + 1e-6

    if p_std_floor is None:
        p_std_floor = np.sqrt(var_floors[0]) + 1e-6

    return InertialCalibration(
        eps_abs=eps_abs,
        var_floors=var_floors,
        p_std_floor=p_std_floor,
        ac_eps_abs=ac_eps_abs,
    )


def _extract_silhouette_batch(
    P_wave: np.ndarray,
    eps_floor: np.ndarray,
    half_w: int = 6,
    n_fft: int = 16,
    k_peaks: int = 4,
) -> np.ndarray:
    """
    Level 2 & Level 3A (Singularity Silhouette & Inter-Impact Phase Locking):
    Extracts k_peaks polarity-aligned micro-windows across k_peaks temporal segments,
    preserving physical impact energy relative to thermal-noise floor eps_floor,
    and computes Zero-Phase FFT log-magnitude, variability, PLV, and cos/sin phase symmetry.
    """
    from scipy.fft import dct as fft_dct

    M, N, C = P_wave.shape
    L_win = 2 * half_w + 1
    P_pad = np.pad(P_wave, ((0, 0), (half_w, half_w), (0, 0)), mode="constant")

    abs_P = np.abs(P_wave)
    seg_splits = np.array_split(np.arange(N), k_peaks)
    peak_indices = [seg[0] + np.argmax(abs_P[:, seg, :], axis=1) for seg in seg_splits]
    peak_indices = np.stack(peak_indices, axis=2)  # (M, C, k_peaks)

    m_grid = np.arange(M)[:, None, None, None]
    c_grid = np.arange(C)[None, :, None, None]
    offsets = np.arange(L_win)[None, None, None, :]
    sample_idx = peak_indices[:, :, :, None] + offsets

    snippets = P_pad[m_grid, sample_idx, c_grid]
    center_sign = np.where(snippets[:, :, :, half_w : half_w + 1] >= 0, 1.0, -1.0)
    snippets = snippets * center_sign

    win_tap = np.hanning(L_win)[None, None, None, :]
    sn_w = snippets * win_tap

    norms = np.linalg.norm(sn_w, axis=3, keepdims=True)
    ef = eps_floor.reshape(1, C, 1, 1)
    phys_scale = norms / (norms + ef * 2.5 + 1e-7)
    sn_norm = (sn_w / (norms + 1e-7)) * phys_scale

    # Time-domain silhouette & physical impact energy
    mean_snip = np.mean(sn_norm, axis=2)  # (M, C, L_win)
    impact_energy = np.log1p(np.mean(norms[:, :, :, 0], axis=2) / (eps_floor.reshape(1, C) + 1e-7))
    pre_e = np.sum(mean_snip[:, :, :half_w] ** 2, axis=2)
    post_e = np.sum(mean_snip[:, :, half_w + 1 :] ** 2, axis=2)
    asym_time = (post_e - pre_e) / (post_e + pre_e + 1e-5)
    snip_dct = fft_dct(mean_snip, type=2, norm="ortho", axis=2)[:, :, :4].reshape(M, -1)

    # Zero-Phase FFT of each micro-window centered at t_k = 0
    padded = np.zeros((M, C, k_peaks, n_fft), dtype=np.float64)
    padded[:, :, :, : half_w + 1] = sn_norm[:, :, :, half_w:]
    padded[:, :, :, n_fft - half_w :] = sn_norm[:, :, :, :half_w]

    W_fft = np.fft.rfft(padded, n=n_fft, axis=3)
    mag_w = np.abs(W_fft) + 1e-6
    log_mag = np.log1p(mag_w / 1e-3)
    unit_phasor = (W_fft / mag_w) * phys_scale

    idx_b = np.linspace(0, W_fft.shape[3] - 1, 5).astype(int)
    mean_lm = np.mean(log_mag[:, :, :, idx_b], axis=2).reshape(M, -1)
    std_lm = np.std(log_mag[:, :, :, idx_b], axis=2).reshape(M, -1)

    mean_phasor = np.mean(unit_phasor[:, :, :, idx_b], axis=2)
    plv = np.abs(mean_phasor[:, :, :3]).reshape(M, -1)
    cos_ph = np.real(mean_phasor[:, :, :3]).reshape(M, -1)
    sin_ph = np.imag(mean_phasor[:, :, 1:4]).reshape(M, -1)

    return np.hstack([impact_energy, snip_dct, asym_time, mean_lm, std_lm, plv, cos_ph, sin_ph])


def extract_presignal_inertial_batch(
    W_raw: np.ndarray,
    fs: float,
    calibration: Optional[InertialCalibration] = None,
    orders: Tuple[Tuple[float, float], ...] = FRACTIONAL_ORDERS_DEFAULT,
    include_bilateral_autocorr: bool = True,
    step_lag_range_s: Tuple[float, float] = (0.32, 0.75),
    stride_lag_max_s: float = 1.45,
) -> np.ndarray:
    """
    Vectorized 3-level Pure Pre-Signal feature extractor for multi-channel inertial
    windows W_raw of shape (M, N, C) using a coherent fixed family of fractional
    orders (gamma, alpha) with beta = 0 (phase-consistent across train and test):

      Level 1 (Full-Window Multi-Scale Pre-Signal):
        - Basal DC level + 4 fractional orders (energy, skew, kurt, crest, top-10% conc)
        - Regularized Modified Group Delay (MGD, 5 DCT coeffs)
      Level 2 (Micro-Window Singularity Silhouette):
        - K impact micro-windows with physical thermal-noise gating, silhouette DCT,
          pre/post asymmetry, and Zero-Phase FFT log-magnitude mean & variability
      Level 3 (Inter-Impact Phase, Bilateral Step/Stride Autocorrelation, Cross-PHAT):
        - Inter-impact PLV and even/odd phase symmetry (cos/sin)
        - Bilateral step (odd/contralateral tau1) vs. stride (even/ipsilateral tau2)
          autocorrelation on whitened Pre-Signal (gamma=0.80, alpha=0, beta=0) + 8 DCT
        - Cross-Channel Phase Pre-Signal (PHAT, gamma=0.85) intra- and cross-sensor
    """
    from scipy.fft import dct as fft_dct

    if calibration is None:
        calibration = fit_inertial_calibration(W_raw, fs=fs, orders=orders)

    W = _augment_3d_magnitudes(W_raw)
    M, N, C = W.shape

    mean_dc = np.mean(W, axis=1)
    W0 = W - mean_dc[:, None, :]

    X = np.fft.rfft(W0, axis=1)
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    wk = (2.0 * np.pi * freqs / fs)[None, :, None]
    mag = np.abs(X)

    max_per_win = np.max(mag, axis=1, keepdims=True)
    reg = calibration.eps_abs + 0.03 * max_per_win

    blocks = [mean_dc]
    p_principal = None

    # --- LEVEL 1: Coherent Multi-Scale Fractional Pre-Signal Family ---
    for idx_o, (gamma, alpha) in enumerate(orders):
        phat = X / ((mag + reg) ** gamma)
        op_frac = (0.04 + 1j * wk) ** alpha
        P = np.fft.irfft(phat * op_frac, n=N, axis=1)
        if idx_o == 1 or (gamma == 0.85 and alpha == 0.4):
            p_principal = P.copy()

        P0 = P - np.mean(P, axis=1, keepdims=True)
        var = np.mean(P0 ** 2, axis=1)
        st = np.sqrt(var) + 1e-8
        energy_p = np.log1p(st)
        var_reg = var + calibration.var_floors[idx_o]
        skew = np.mean(P0 ** 3, axis=1) / (var_reg ** 1.5)
        kurt = np.log1p(np.maximum(0.0, np.mean(P0 ** 4, axis=1) / (var_reg ** 2)))
        crest = np.max(np.abs(P0), axis=1) / np.sqrt(var_reg)

        e_sorted = np.sort(P0 ** 2, axis=1)[:, ::-1, :]
        k_top = max(1, N // 10)
        conc = np.sum(e_sorted[:, :k_top, :], axis=1) / (
            np.sum(e_sorted, axis=1) + var_reg * N * 0.1
        )
        blocks.extend([energy_p, skew, kurt, crest, conc])

    # Regularized Modified Group Delay (MGD)
    n_idx = np.arange(N)[None, :, None]
    win = np.hanning(N)[None, :, None]
    X_w = np.fft.rfft(W0 * win, axis=1)
    Y_w = np.fft.rfft(W0 * n_idx * win, axis=1)
    denom = (np.abs(X_w) + calibration.eps_abs) ** 1.3
    tau_p = (np.real(X_w) * np.real(Y_w) + np.imag(X_w) * np.imag(Y_w)) / denom
    mgd_dct = fft_dct(tau_p, type=2, norm="ortho", axis=1)[:, :5, :].reshape(M, -1)
    blocks.append(mgd_dct)

    # --- LEVEL 2 & LEVEL 3A: Micro-Window Singularity Silhouette & PLV ---
    half_w = max(3, min(8, int(fs * 0.14)))
    k_pks = max(4, min(12, N // 32))
    sil_feats = _extract_silhouette_batch(
        p_principal, calibration.p_std_floor, half_w=half_w, n_fft=16, k_peaks=k_pks
    )
    blocks.append(sil_feats)

    # --- LEVEL 3B: Cross-Channel Phase Pre-Signal (PHAT) ---
    C_orig = W_raw.shape[2]
    pairs = []
    for s in range(0, C_orig - 2, 3):
        pairs.extend([(s, s + 1), (s, s + 2), (s + 1, s + 2)])
    if C_orig >= 6:
        for ax in range(3):
            pairs.append((ax, 3 + ax))
    if C_orig >= 9:
        for ax in range(3):
            pairs.append((ax, 6 + ax))

    for i, j in pairs:
        cross = X[:, :, i] * np.conj(X[:, :, j])
        cmag = np.abs(cross)
        c_eps = np.sqrt(calibration.eps_abs[:, :, i] * calibration.eps_abs[:, :, j])
        creg = c_eps + 0.04 * np.max(cmag, axis=1, keepdims=True)
        c_wave = np.fft.irfft(cross / ((cmag + creg) ** 0.85), n=N, axis=1)
        c_std = np.std(c_wave, axis=1) + c_eps[:, 0] + 1e-7
        c0 = (c_wave[:, 0] / c_std)[:, None]
        c_peak = (np.max(np.abs(c_wave), axis=1) / c_std)[:, None]
        c_kurt = np.log1p(np.mean(c_wave ** 4, axis=1) / (c_std ** 4))[:, None]
        blocks.extend([c0, c_peak, c_kurt])

    # --- LEVEL 3C: Bilateral Step (Odd) vs. Stride (Even) Pre-Signal Autocorrelation ---
    if include_bilateral_autocorr:
        ac_reg = calibration.ac_eps_abs + 0.03 * max_per_win
        phat_ac = X / ((mag + ac_reg) ** 0.80)
        ac_p = np.fft.irfft(np.abs(phat_ac) ** 2, n=N, axis=1)
        ac_norm = ac_p / (ac_p[:, 0:1, :] + 1e-8)

        lag_step_lo = max(2, int(fs * step_lag_range_s[0]))
        lag_step_hi = min(N // 2 - 2, int(fs * step_lag_range_s[1]))
        lag_stride_hi = min(N // 2, int(fs * stride_lag_max_s))

        if lag_step_hi > lag_step_lo and lag_stride_hi > lag_step_hi:
            ac_step = ac_norm[:, lag_step_lo:lag_step_hi, :]
            ac_stride = ac_norm[:, lag_step_hi:lag_stride_hi, :]
            peak_step = np.max(ac_step, axis=1)
            lag_step = (lag_step_lo + np.argmax(ac_step, axis=1)) / float(fs)
            peak_stride = np.max(ac_stride, axis=1)
            bilateral_sym = peak_step / (np.abs(peak_stride) + 0.1)
        else:
            peak_step = np.zeros((M, C))
            lag_step = np.zeros((M, C))
            peak_stride = np.zeros((M, C))
            bilateral_sym = np.zeros((M, C))

        ac_half = ac_norm[:, 1 : min(N // 2, int(fs * (stride_lag_max_s + 0.05)) + 2), :]
        ac_dct = fft_dct(ac_half, type=2, norm="ortho", axis=1)[:, :8, :].reshape(M, -1)
        blocks.extend([peak_step, lag_step, peak_stride, bilateral_sym, ac_dct])

    X_out = np.hstack(blocks)
    return np.nan_to_num(X_out.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
