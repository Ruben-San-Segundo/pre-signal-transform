"""
Core Pre-Signal Transform and Blind File-Level Parameter Optimization.

Mathematical definition (normalized digital frequency w_tilde in [0, 1]):

    P_{gamma, alpha, beta}(w_tilde) =
        [ X(w_tilde) / (|X(w_tilde)| + eps_abs)^gamma ]
        * (i * w_tilde)^alpha
        * exp(+i * beta * w_tilde^2)

    p(t) = F^{-1}{ P_{gamma, alpha, beta}(w_tilde) }

Physical meaning of the three medium-inversion operators:
  1. |X(w)|^{-gamma} : Phase whitening / cavity resonance suppression.
  2. (i*w)^alpha     : Causal fractional derivative reversing viscous friction.
  3. exp(+i*beta*w^2): Quadratic group-delay dispersion compensation (inertia).
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.optimize import minimize


@dataclass
class PreSignalParams:
    """Estimated or fixed medium-inversion parameters for a signal."""

    gamma: float
    alpha: float
    beta: float
    kurtosis_raw: float = 0.0
    kurtosis_focused: float = 0.0
    entropy_raw: float = 0.0
    entropy_focused: float = 0.0


def signal_kurtosis(x: np.ndarray) -> float:
    """Compute Pearson kurtosis E[(x - mu)^4] / sigma^4 (3.0 for Gaussian)."""
    x_c = x - np.mean(x)
    var = np.mean(x_c * x_c)
    if var < 1e-18:
        return 3.0
    m4 = np.mean((x_c * x_c) ** 2)
    return float(m4 / (var * var))


def signal_energy_entropy(x: np.ndarray) -> float:
    """
    Compute length-invariant normalized Shannon entropy in [0, 1] of
    instantaneous energy x^2:  H_norm = -sum(p log2 p) / log2(N).
    """
    n = x.shape[0]
    if n <= 1:
        return 0.0
    e = x * x
    total = np.sum(e)
    if total < 1e-18:
        return 0.0
    prob = e / total
    prob = prob[prob > 1e-15]
    h = float(-np.sum(prob * np.log2(prob)))
    return float(h / np.log2(float(n)))


def _apply_spectral_operator(
    X: np.ndarray,
    mag: np.ndarray,
    w_norm: np.ndarray,
    n_samples: int,
    gamma: float,
    alpha: float,
    beta: float,
    eps_abs: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Internal vectorized spectral operator returning (p_time, P_freq)."""
    # 1. Regularized spectral whitening: X(w) / (|X(w)| + eps_abs)^gamma
    denom = np.power(mag + eps_abs, gamma)
    P = X / denom

    # 2. Causal fractional derivative: (i * w_norm)^alpha = w_norm^alpha * exp(i * alpha * pi / 2)
    #    Zero out DC bin (w_norm == 0) to eliminate static baseline / gravity offset.
    frac_mag = np.zeros_like(w_norm)
    pos = w_norm > 0.0
    if alpha != 0.0:
        frac_mag[pos] = np.power(w_norm[pos], alpha)
        frac_phase = np.exp(1j * (0.5 * np.pi * alpha))
        P = P * (frac_mag * frac_phase)
    else:
        P = P.copy()
        P[0] = 0.0

    # 3. Quadratic phase dispersion compensation: exp(+i * beta * w_norm^2)
    if beta != 0.0:
        P = P * np.exp(1j * beta * (w_norm * w_norm))

    p = np.fft.irfft(P, n=n_samples)
    return p, P


def pre_signal_transform(
    x: np.ndarray,
    gamma: float = 0.85,
    alpha: float = 0.20,
    beta: float = 0.0,
    eps_rel: float = 0.05,
    eps_floor: float = 1e-6,
    return_spectrum: bool = False,
):
    """
    Compute the Generalized Pre-Signal Transform p(t) = T^{-1}_{gamma,alpha,beta}{x(t)}.

    Parameters
    ----------
    x : np.ndarray
        1D real-valued input signal of length N.
    gamma : float
        Spectral whitening exponent in [0, 1].
    alpha : float
        Fractional differentiation order (causal viscoelastic compensation).
    beta : float
        Quadratic dispersion compensation coefficient (radians at Nyquist).
    eps_rel : float
        Relative regularization factor scaled by spectral RMS.
    eps_floor : float
        Absolute physical noise floor preventing thermal noise blow-up on
        silent or static segments.
    return_spectrum : bool
        If True, returns (p, P) where P is the one-sided RFFT of p.

    Returns
    -------
    p : np.ndarray (or tuple (p, P) if return_spectrum=True)
        Focused Pre-Signal in the time domain (same length as x).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 8:
        zeros = np.zeros(n, dtype=np.float64)
        return (zeros, np.fft.rfft(zeros)) if return_spectrum else zeros

    x_zm = x - np.mean(x)
    X = np.fft.rfft(x_zm)
    mag = np.abs(X)
    rms_spec = float(np.sqrt(np.mean(mag * mag)))
    eps_abs = max(eps_floor, eps_rel * rms_spec)

    w_norm = np.linspace(0.0, 1.0, X.shape[0], dtype=np.float64)
    p, P = _apply_spectral_operator(X, mag, w_norm, n, gamma, alpha, beta, eps_abs)

    if return_spectrum:
        return p, P
    return p


def optimize_presignal_params(
    x: np.ndarray,
    gamma_bounds: Tuple[float, float] = (0.45, 0.94),
    alpha_bounds: Tuple[float, float] = (-0.35, 0.75),
    beta_bounds: Tuple[float, float] = (-5.0, 5.0),
    eps_rel: float = 0.05,
    eps_floor: float = 1e-6,
    refine: bool = True,
    max_iter: int = 25,
) -> Tuple[np.ndarray, np.ndarray, PreSignalParams]:
    """
    Blind, unsupervised file-level optimization of (gamma, alpha, beta).

    Maximizes the regularized log-kurtosis of the Pre-Signal in two stages:
      Stage 1: Coarse 3D grid search over (gamma, alpha, beta) to escape
               local phase minima in beta.
      Stage 2: Derivative-free bounded Powell refinement around the coarse peak.

    Because X(w) = RFFT{x} is computed once, each candidate evaluation requires
    only O(N log N) operations.

    Parameters
    ----------
    x : np.ndarray
        1D input signal (one recording or analysis window).
    gamma_bounds, alpha_bounds, beta_bounds : tuple of (float, float)
        Physically meaningful search ranges for the three operators.
    eps_rel, eps_floor : float
        Noise-floor regularization parameters.
    refine : bool
        If True, runs Stage-2 bounded Powell refinement after the coarse grid.
    max_iter : int
        Maximum function evaluations for Stage-2 Powell refinement.

    Returns
    -------
    p_opt : np.ndarray
        Focused Pre-Signal at (gamma*, alpha*, beta*).
    P_opt : np.ndarray
        One-sided RFFT spectrum of p_opt.
    params : PreSignalParams
        Optimal hyperparameters and concentration metrics (kurtosis, entropy).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    x_zm = x - np.mean(x)

    kurt_raw = signal_kurtosis(x_zm)
    ent_raw = signal_energy_entropy(x_zm)

    # Guard against near-silent / static segments
    if np.std(x_zm) < eps_floor:
        zeros = np.zeros(n, dtype=np.float64)
        params = PreSignalParams(
            gamma=0.75,
            alpha=0.0,
            beta=0.0,
            kurtosis_raw=kurt_raw,
            kurtosis_focused=kurt_raw,
            entropy_raw=ent_raw,
            entropy_focused=ent_raw,
        )
        return zeros, np.fft.rfft(zeros), params

    X = np.fft.rfft(x_zm)
    mag = np.abs(X)
    rms_spec = float(np.sqrt(np.mean(mag * mag)))
    eps_abs = max(eps_floor, eps_rel * rms_spec)
    w_norm = np.linspace(0.0, 1.0, X.shape[0], dtype=np.float64)

    # Trim edge artifacts (2% on each side) when evaluating concentration
    trim = max(2, int(0.02 * n))
    sl = slice(trim, n - trim) if n > 20 else slice(None)

    def objective(theta: np.ndarray) -> float:
        g = float(np.clip(theta[0], gamma_bounds[0], gamma_bounds[1]))
        a = float(np.clip(theta[1], alpha_bounds[0], alpha_bounds[1]))
        b = float(np.clip(theta[2], beta_bounds[0], beta_bounds[1]))
        p_cand, _ = _apply_spectral_operator(X, mag, w_norm, n, g, a, b, eps_abs)
        k_val = signal_kurtosis(p_cand[sl])
        # Mild quadratic prior on extreme alpha/beta to avoid high-freq noise spikes
        reg = 0.03 * (a * a) + 0.002 * (b * b)
        return -(np.log1p(max(0.0, k_val)) - reg)

    # Stage 1: Coarse 3D grid (3 x 3 x 5 = 45 points)
    g_grid = np.linspace(gamma_bounds[0], gamma_bounds[1], 3)
    a_grid = np.linspace(alpha_bounds[0], alpha_bounds[1], 3)
    b_grid = np.linspace(beta_bounds[0], beta_bounds[1], 5)

    best_val = np.inf
    best_theta = np.array([0.80, 0.20, 0.0], dtype=np.float64)
    for g in g_grid:
        for a in a_grid:
            for b in b_grid:
                val = objective((g, a, b))
                if val < best_val:
                    best_val = val
                    best_theta = np.array([g, a, b], dtype=np.float64)

    # Stage 2: Derivative-free Powell refinement
    if refine:
        res = minimize(
            objective,
            best_theta,
            method="Powell",
            bounds=[gamma_bounds, alpha_bounds, beta_bounds],
            options={"maxfev": max_iter, "xtol": 2e-2, "ftol": 2e-2},
        )
        if res.fun < best_val:
            best_theta = np.array(
                [
                    np.clip(res.x[0], gamma_bounds[0], gamma_bounds[1]),
                    np.clip(res.x[1], alpha_bounds[0], alpha_bounds[1]),
                    np.clip(res.x[2], beta_bounds[0], beta_bounds[1]),
                ],
                dtype=np.float64,
            )

    g_opt, a_opt, b_opt = float(best_theta[0]), float(best_theta[1]), float(best_theta[2])
    p_opt, P_opt = _apply_spectral_operator(X, mag, w_norm, n, g_opt, a_opt, b_opt, eps_abs)

    params = PreSignalParams(
        gamma=g_opt,
        alpha=a_opt,
        beta=b_opt,
        kurtosis_raw=kurt_raw,
        kurtosis_focused=signal_kurtosis(p_opt[sl]),
        entropy_raw=ent_raw,
        entropy_focused=signal_energy_entropy(p_opt[sl]),
    )
    return p_opt, P_opt, params


def cross_channel_phat(
    x1: np.ndarray,
    x2: np.ndarray,
    gamma: float = 0.85,
    eps_rel: float = 0.05,
    eps_floor: float = 1e-6,
) -> np.ndarray:
    """
    Compute the Cross-Channel Phase Pre-Signal (generalized GCC-PHAT):

        c_{12}(tau) = F^{-1}{ X1(w) * conj(X2(w)) / (|X1(w)||X2(w)| + eps_abs)^gamma }

    Returned centered at zero lag (fftshift), so index N//2 corresponds to tau = 0.
    """
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    n = min(x1.shape[0], x2.shape[0])
    X1 = np.fft.rfft(x1[:n] - np.mean(x1[:n]))
    X2 = np.fft.rfft(x2[:n] - np.mean(x2[:n]))
    cross = X1 * np.conj(X2)
    mag = np.abs(cross)
    rms = float(np.sqrt(np.mean(mag * mag)))
    eps_abs = max(eps_floor, eps_rel * rms)
    C = cross / np.power(mag + eps_abs, gamma)
    C[0] = 0.0
    c = np.fft.irfft(C, n=n)
    return np.fft.fftshift(c)
