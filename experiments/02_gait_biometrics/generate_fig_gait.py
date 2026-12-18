"""
Generate minimalist IEEE-style publication figure for Study 2 (Gait Biometrics):
  (a) Peak-aligned heel-strike singularity silhouettes (+/-140 ms) across 4 distinct
      subjects in MotionSense Walking (mean +/- 0.5 std across all test windows).
  (b) Pre-Signal Step-to-Stride Autocorrelation R_pp[tau] contrasting a bilaterally
      symmetric subject vs. an asymmetric subject (tau1 = 1 step A<->B vs. tau2 = 1 stride A<->A).

Minimalist IEEE design: pure white background, clean B&W-safe palette with distinct
line styles, serif typography, exported as PDF (vector) and 600-dpi PNG.
"""

import os
import sys

os.environ["MPLCONFIGDIR"] = r"c:\EXP\26_TRANF\.mplcache"
try:
    import matplotlib
except ImportError:
    sys.path.append(r"C:\EXP\26_EEG_IMAGEN\.venv\Lib\site-packages")
    import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from presignal import GAIT_CONFIG, pre_signal_transform
from presignal.features import _detect_singularities
from run_gait_benchmark import load_motionsense_gait

FIG_DIR = os.path.join(REPO_ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    W_ms, a_ms, s_ms = load_motionsense_gait(win_len=256)
    m_w = a_ms == 1  # Walking only
    W_w, s_w = W_ms[m_w], s_ms[m_w]

    # Compute mean heel-strike silhouette & autocorrelation per subject on Acc magnitude (ch 3)
    subj_sils = {}
    subj_ac = {}
    subj_sym = {}

    for sid in sorted(np.unique(s_w)):
        idx = np.where(s_w == sid)[0]
        sils, acs = [], []
        for i in idx:
            sig = W_w[i, :, 3]  # 3D Accelerometer magnitude
            p_can, P_can = pre_signal_transform(
                sig, gamma=0.85, alpha=0.40, beta=0.0,
                eps_rel=GAIT_CONFIG.eps_rel, eps_floor=GAIT_CONFIG.eps_floor,
                return_spectrum=True,
            )
            _, wins, _, _ = _detect_singularities(p_can, GAIT_CONFIG)
            if wins.shape[0] >= 2:
                sils.append(np.mean(wins, axis=0))
            # Use mildly whitened Pre-Signal (gamma=0.60, alpha=0.0) for crisp step/stride autocorrelation
            _, P_ac = pre_signal_transform(
                sig, gamma=0.60, alpha=0.0, beta=0.0,
                eps_rel=GAIT_CONFIG.eps_rel, eps_floor=GAIT_CONFIG.eps_floor,
                return_spectrum=True,
            )
            r_pp = np.fft.irfft(np.abs(P_ac) ** 2, n=len(p_can))
            r_norm = r_pp / (r_pp[0] + 1e-12)
            acs.append(r_norm[:78])  # 0 to 1.54 s at 50 Hz
        if sils and acs:
            subj_sils[sid] = (np.mean(sils, axis=0), np.std(sils, axis=0))
            ac_mean = np.mean(acs, axis=0)
            subj_ac[sid] = ac_mean
            # Compute symmetry ratio R[tau1] / R[tau2]
            pk1 = float(np.max(ac_mean[18:36]))  # 0.36 - 0.72 s (1 step)
            pk2 = float(np.max(ac_mean[44:66]))  # 0.88 - 1.32 s (1 stride)
            subj_sym[sid] = pk1 / (abs(pk2) + 1e-6)

    # Pick 4 visually distinct subjects for panel (a)
    ranked = sorted(subj_sym.keys(), key=lambda k: subj_sym[k])
    chosen_4 = [ranked[0], ranked[len(ranked) // 3], ranked[2 * len(ranked) // 3], ranked[-1]]
    s_asym, s_sym = ranked[0], ranked[-1]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.35,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.65), dpi=300, constrained_layout=True)

    # (a) 4 Subjects' Heel-Strike Silhouettes
    colors = ["#1B365D", "#B22222", "#1E6B52", "#6B4C9A"]
    styles = ["-", "--", "-.", ":"]
    tau_ms = np.linspace(-GAIT_CONFIG.micro_half_ms, GAIT_CONFIG.micro_half_ms, len(subj_sils[chosen_4[0]][0]))
    ax1.axvline(0.0, color="#666666", ls=":", lw=0.7)
    ax1.axhline(0.0, color="#999999", ls="-", lw=0.5)
    for sid, col, ls in zip(chosen_4, colors, styles):
        m, sd = subj_sils[sid]
        ax1.fill_between(tau_ms, m - 0.35 * sd, m + 0.35 * sd, color=col, alpha=0.10)
        ax1.plot(tau_ms, m, color=col, ls=ls, lw=1.3, label=f"Subject {sid}")
    ax1.set_xlabel("Lag $\\tau$ around heel-strike $t_k = 0$ (ms)")
    ax1.set_ylabel("Normalized Pre-Signal")
    ax1.set_title("(a) Subject-Specific Heel-Strike Silhouettes $w_k(\\tau)$")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC")
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) Step-to-Stride Autocorrelation Symmetry (zoomed on physiological lags 0.20 - 1.50 s)
    t_ac = np.arange(len(subj_ac[s_sym])) / 50.0
    sl = slice(10, 76)  # 0.20 s to 1.50 s
    ax2.axhline(0.0, color="#999999", ls="-", lw=0.5)
    ax2.plot(
        t_ac[sl], subj_ac[s_sym][sl], color="#1B365D", lw=1.35,
        label=f"Subject {s_sym} (symmetric: $R[\\tau_1]/R[\\tau_2]={subj_sym[s_sym]:.2f}$)",
    )
    ax2.plot(
        t_ac[sl], subj_ac[s_asym][sl], color="#B22222", lw=1.35, ls="--",
        label=f"Subject {s_asym} (asymmetric: $R[\\tau_1]/R[\\tau_2]={subj_sym[s_asym]:.2f}$)",
    )
    ymax = max(float(np.max(subj_ac[s_sym][sl])), float(np.max(subj_ac[s_asym][sl])))
    ymin = min(float(np.min(subj_ac[s_sym][sl])), float(np.min(subj_ac[s_asym][sl])))
    ax2.axvline(0.55, color="#555555", ls=":", lw=0.8)
    ax2.axvline(1.10, color="#555555", ls=":", lw=0.8)
    ax2.text(0.57, ymin + 0.08 * (ymax - ymin), "$\\tau_1$ (1 step:\nLeg A $\\leftrightarrow$ B)", fontsize=7.3, color="#333333")
    ax2.text(1.12, ymin + 0.08 * (ymax - ymin), "$\\tau_2$ (1 stride:\nLeg A $\\leftrightarrow$ A)", fontsize=7.3, color="#333333")
    ax2.set_xlabel("Time lag $\\tau$ (s)")
    ax2.set_ylabel("Autocorrelation $R_{pp}[\\tau]$")
    ax2.set_title("(b) Bilateral Step-to-Stride Autocorrelation")
    ax2.set_ylim(ymin - 0.12 * (ymax - ymin), ymax + 0.42 * (ymax - ymin))
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC")
    ax2.grid(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out_pdf = os.path.join(FIG_DIR, "fig_02_gait_biometrics.pdf")
    out_png = os.path.join(FIG_DIR, "fig_02_gait_biometrics.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved minimalist IEEE Gait figure:\n  - {out_pdf}\n  - {out_png}", flush=True)


if __name__ == "__main__":
    main()
