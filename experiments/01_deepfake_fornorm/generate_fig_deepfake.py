"""
Generate minimalist IEEE-style publication figure for Study 1 (FoR-norm Deepfake):
  (a) Observed 40 ms voiced waveform x(t) (Real vs. Synthetic)
  (b) Focused Pre-Signal p*(t) on the same 40 ms segment
  (c) Peak-aligned +/-1.5 ms singularity silhouette (mean +/- 1 std over 200 test files)
  (d) Zero-Phase Singularity Silhouette Spectrum |W_k(w)| (mean +/- 1 std over 200 test files)

Minimalist IEEE design: white background, 2-color B&W-safe palette (navy solid vs.
crimson dashed), clean serif typography, exported as PDF (vector) and 600-dpi PNG.
"""

import glob
import os
import sys

# Ensure matplotlib is available (in .venv or fallback)
os.environ["MPLCONFIGDIR"] = r"c:\EXP\26_TRANF\.mplcache"
try:
    import matplotlib
except ImportError:
    sys.path.append(r"C:\EXP\26_EEG_IMAGEN\.venv\Lib\site-packages")
    import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from presignal import SPEECH_CONFIG, optimize_presignal_params
from presignal.features import _detect_singularities

FOR_TEST = r"c:\EXP\26_TRANF\data\for_norm_official\for-norm\testing"
FIG_DIR = os.path.join(REPO_ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_wav_norm(path, max_sec=2.0):
    sr, audio = wavfile.read(path)
    if audio.ndim > 1:
        audio = audio[:, 0]
    x = audio.astype(np.float64)
    x = x / (np.max(np.abs(x)) + 1e-12)
    return sr, x[: int(max_sec * sr)]


def extract_silhouettes_and_spectra(paths, max_files=200):
    sils = []
    specs = []
    best_example = None
    best_score = -1.0

    for p in paths[:max_files]:
        try:
            sr, x = load_wav_norm(p, max_sec=2.0)
            if len(x) < 4000:
                continue
            p_opt, _, params = optimize_presignal_params(x, refine=True)
            peak_idx, windows, _, half_m = _detect_singularities(p_opt, SPEECH_CONFIG)
            if windows.shape[0] < 5:
                continue

            # Mean silhouette for this file
            sils.append(np.mean(windows, axis=0))

            # Zero-phase spectrum for this file
            n_fft = 64
            zp = np.zeros((windows.shape[0], n_fft), dtype=np.float64)
            zp[:, : half_m + 1] = windows[:, half_m:]
            zp[:, n_fft - half_m :] = windows[:, :half_m]
            W = np.fft.rfft(zp, axis=1)[:, 1:]
            specs.append(np.mean(np.log(np.abs(W) + 1e-10), axis=0))

            # Pick a clean voiced 40 ms example around median peak
            if best_example is None or (20 < params.kurtosis_focused < 80 and params.kurtosis_focused > best_score):
                c = int(peak_idx[len(peak_idx) // 2])
                hw = int(0.020 * sr)  # +/- 20 ms -> 40 ms window
                if c - hw >= 0 and c + hw <= len(x):
                    best_example = (sr, x[c - hw : c + hw], p_opt[c - hw : c + hw], params)
                    best_score = params.kurtosis_focused
        except Exception:
            continue

    return np.vstack(sils), np.vstack(specs), best_example


def main():
    real_paths = sorted(glob.glob(os.path.join(FOR_TEST, "real", "*.wav")))
    fake_paths = sorted(glob.glob(os.path.join(FOR_TEST, "fake", "*.wav")))

    print("Collecting real and synthetic silhouettes from official FoR-norm testing...", flush=True)
    r_sils, r_specs, r_ex = extract_silhouettes_and_spectra(real_paths, max_files=200)
    f_sils, f_specs, f_ex = extract_silhouettes_and_spectra(fake_paths, max_files=200)

    # Minimalist IEEE styling
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.35,
        }
    )

    c_real = "#1B365D"  # Dark navy (prints dark in B&W)
    c_fake = "#B22222"  # Muted crimson (dashed line for B&W distinction)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.4), dpi=300, constrained_layout=True)

    # (a) Observed Waveform x(t)
    ax = axes[0, 0]
    sr, rx, rp, rpar = r_ex
    _, fx, fp, fpar = f_ex
    t_ms = np.linspace(0, 40.0, len(rx))
    ax.plot(t_ms, rx / (np.max(np.abs(rx)) + 1e-12) + 1.15, color=c_real, lw=0.85, label="Real speech")
    ax.plot(t_ms, fx / (np.max(np.abs(fx)) + 1e-12) - 1.15, color=c_fake, lw=0.85, ls="--", label="Synthetic (TTS)")
    ax.set_yticks([1.15, -1.15])
    ax.set_yticklabels(["Real", "Fake"])
    ax.set_xlabel("Time (ms)")
    ax.set_title("(a) Observed Speech Waveform $x(t)$")
    ax.grid(True, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Focused Pre-Signal p*(t)
    ax = axes[0, 1]
    ax.plot(t_ms, rp / (np.max(np.abs(rp)) + 1e-12) + 1.15, color=c_real, lw=0.90, label=f"Real (K={rpar.kurtosis_focused:.1f})")
    ax.plot(t_ms, fp / (np.max(np.abs(fp)) + 1e-12) - 1.15, color=c_fake, lw=0.90, ls="--", label=f"Fake (K={fpar.kurtosis_focused:.1f})")
    ax.set_yticks([1.15, -1.15])
    ax.set_yticklabels(["Real", "Fake"])
    ax.set_xlabel("Time (ms)")
    ax.set_title("(b) Focused Pre-Signal $p^*(t)$")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.85, edgecolor="#CCCCCC")
    ax.grid(True, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Peak-Aligned +/-1.5 ms Singularity Silhouette
    ax = axes[1, 0]
    tau_ms = np.linspace(-SPEECH_CONFIG.micro_half_ms, SPEECH_CONFIG.micro_half_ms, r_sils.shape[1])
    rm, rs = np.mean(r_sils, axis=0), np.std(r_sils, axis=0)
    fm, fs = np.mean(f_sils, axis=0), np.std(f_sils, axis=0)
    ax.axvline(0.0, color="#666666", ls=":", lw=0.7)
    ax.axhline(0.0, color="#999999", ls="-", lw=0.5)
    ax.fill_between(tau_ms, rm - 0.5 * rs, rm + 0.5 * rs, color=c_real, alpha=0.14)
    ax.fill_between(tau_ms, fm - 0.5 * fs, fm + 0.5 * fs, color=c_fake, alpha=0.14)
    ax.plot(tau_ms, rm, color=c_real, lw=1.35, label="Real (mean $\\pm 0.5\\sigma$)")
    ax.plot(tau_ms, fm, color=c_fake, lw=1.35, ls="--", label="Synthetic (mean $\\pm 0.5\\sigma$)")
    ax.set_xlabel("Lag $\\tau$ around $t_k = 0$ (ms)")
    ax.set_ylabel("Normalized amplitude")
    ax.set_title("(c) Micro-Window Silhouette $w_k(\\tau)$ (n=200/class)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC")
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (d) Zero-Phase Singularity Silhouette Spectrum |W_k(w)|
    ax = axes[1, 1]
    freqs_khz = np.linspace(0.25, 8.0, r_specs.shape[1])
    rsm, rss = np.mean(r_specs, axis=0), np.std(r_specs, axis=0)
    fsm, fss = np.mean(f_specs, axis=0), np.std(f_specs, axis=0)
    ax.fill_between(freqs_khz, rsm - 0.5 * rss, rsm + 0.5 * rss, color=c_real, alpha=0.14)
    ax.fill_between(freqs_khz, fsm - 0.5 * fss, fsm + 0.5 * fss, color=c_fake, alpha=0.14)
    ax.plot(freqs_khz, rsm, color=c_real, lw=1.35, label="Real speech")
    ax.plot(freqs_khz, fsm, color=c_fake, lw=1.35, ls="--", label="Synthetic (TTS)")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Mean $\\log|W_k(\\omega)|$")
    ax.set_title("(d) Zero-Phase Silhouette Spectrum $|W_k(\\omega)|$")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC")
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_pdf = os.path.join(FIG_DIR, "fig_01_deepfake_comparison.pdf")
    out_png = os.path.join(FIG_DIR, "fig_01_deepfake_comparison.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved minimalist IEEE figure:\n  - {out_pdf}\n  - {out_png}", flush=True)


if __name__ == "__main__":
    main()
