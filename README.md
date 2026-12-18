# The Pre-Signal Transform

**A Linear, Invertible, Physics-Guided Dispersive Transform with In-Place Quality-Gated Micro-Window Analysis for Speech Forensics, Parkinson's Motor Assessment, and Gait Biometrics.**

*Speech Technology and Machine Learning Group, Information Processing and Telecommunications Center, E.T.S.I. Telecomunicación, Universidad Politécnica de Madrid (UPM).*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)]()

---

## 1. Mathematical Formulation

Real-world acoustic and biomechanical signals arise from a localized physical **origin excitation** $s(t)$ (e.g., glottal closure, heel-strike, tremor pulse) passed through a causal, dispersive physical **filter** $h(t)$ (vocal tract, musculoskeletal chain). Starting from the generalized 3-parameter Pre-Signal operator in the frequency domain:

$$P_{\gamma,\alpha,\beta}(\omega) = \frac{X(\omega)}{\left(|X(\omega)| + \varepsilon\right)^\gamma} \cdot (0.04 + j\omega)^{\alpha} \cdot e^{j \beta \pi \tilde{\omega}^2}, \qquad \tilde{\omega} = \frac{f}{f_s / 2} \in [0, 1],\; \omega = \pi\tilde{\omega}$$

ablation across three signal domains demonstrates that setting **$\gamma = 0$** yields a **100% linear, $\varepsilon$-free, and exactly invertible** operator (`max reconstruction error ~ 1.8e-15`) that preserves full spectral envelope information while reversing causal filter dispersion ($\beta < 0$) and applying mild causal fractional differentiation ($\alpha = +0.35$):

$$P_{\alpha,\beta}(\omega) = X(\omega) \cdot (0.04 + j\omega)^{+0.35} \cdot e^{j \beta \pi \tilde{\omega}^2}.$$

### First-Principles Physical Scaling Law for $\beta^*$

The maximum group-delay shift induced by $e^{j \beta \pi \tilde{\omega}^2}$ at Nyquist ($\tilde{\omega} = 1$) is $\Delta t_{\max} = \frac{2|\beta|}{f_s}$. Matching $\Delta t_{\max}$ to the physical duration $\tau_{\text{event}}$ of the underlying origin event/cycle predicts $\beta^*$ directly from the sampling rate $f_s$:

$$\beta^* = -\frac{1}{2}\, f_s\, \tau_{\text{event}}$$

| Domain / Dataset | Sampling Rate $f_s$ | Physical Event $\tau_{\text{event}}$ | Predicted $\beta^*$ | Empirical Optimum |
|---|---:|---:|---:|---:|
| Speech Deepfake (`FoR-norm`) | 16,000 Hz | Glottal impulse (~1.9 ms) | **−15.2** | **−15.0** |
| Parkinson FoG (`Daphnet`) | 64 Hz | Gait step (~625 ms) | **−20.0** | **−20.0** |
| Parkinson Wrist (`PADS`) | 100 Hz | Tremor cycle (~300 ms) | **−15.0** | **−15.0** |
| Gait Biometrics (`WISDM-19`) | 20 Hz | Gait step (~600 ms) | **−6.0** | **−6.0** |
| External Gait (4 datasets) | 50 Hz | Gait step (~600 ms) | **−15.0** | **−15.0** |

### Unified 57-Feature Representation & In-Place Quality Gating (Top-50%)

From $p(t) = \mathcal{F}^{-1}\{P_{\alpha,\beta}(\omega)\}$, the library extracts **57 features per channel** (14 global waveform/autocorrelation features + 43 micro-window features). To prevent non-impulsive segments or outlier steps from corrupting the micro-window statistics without increasing dimensionality, two physical **in-place Top-50% selection rules** are provided:
- **`CF` (Crest-Factor Selection, $|m_k[0]| / \text{RMS}(m_k)$):** Filters out silences, fricatives, and flat noise in intermittent signals (e.g., speech).
- **`CS` (Consensus Selection, $\langle \hat{m}_k, \bar{m}\rangle$):** Filters out irregular steps, turns, and sensor glitches in continuous quasi-periodic biomechanical signals (e.g., gait, Parkinson's).

---

## 2. Installation & Quickstart

```bash
pip install -e .
python tests/test_presignal.py
python examples/quickstart.py
```

```python
import numpy as np
from presignal import (
    predict_physical_beta,
    linear_presignal_transform,
    inverse_linear_presignal_transform,
    extract_linear_presignal_features,
)

# 1. Predict beta* from physics
beta = predict_physical_beta(fs=16000.0, event_duration_s=0.0019)  # -15.20

# 2. Extract unified 57-dim features (e.g., 16 kHz speech batch of shape (M, N, 1))
X_speech = extract_linear_presignal_features(
    W_speech, fs=16000.0, beta=-15.0, half_w_ms=2.5, k_pool=24,
    quality_mode="CF", keep_frac=0.50,
)
```

---

## 3. Verified Benchmark Results (Strict Zero Leakage, Unified RF-300)

All experiments use strict zero-leakage protocols (official unseen-vocoder splits, patient-independent LOSO, and contiguous temporal block CV), a single unified **RF-300** classifier, and 95% Wald confidence intervals.

### Study 1: Speech Deepfake Detection — Official `FoR-norm` (69,300 WAVs, 16 kHz)
*(53,868 train $\to$ 10,798 val / 4,634 unseen-vocoder test, RF-300)*

| System (RF-300) | Dims | **Test EER (±95% CI)** | **Test AUC** | **Spec@95** |
|---|---:|---:|---:|---:|
| `RAW (0, 0, 0)` | 57 | 29.73 ± 1.32% | 77.97% | 29.6% |
| `MFCC + Δ + ΔΔ` | 120 | 22.01 ± 1.19% | 86.59% | 47.0% |
| `PreSig (0, +0.35, −15) + CS (50%)` | 57 | 21.37 ± 1.18% | 86.34% | 59.1% |
| `Wrong-Sign (0, +0.35, +15) + CF` | 57 | 20.06 ± 1.15% | 88.33% | 59.7% |
| `No-Phase (0, +0.35, 0) + CF` | 57 | 19.27 ± 1.14% | 88.55% | 61.9% |
| `PreSig (0, +0.35, −15)` Blind | 57 | 12.95 ± 0.97% | 93.33% | 77.8% |
| `Fusion 50/50 PreSig(CF) + MFCC` | 177 | 9.26 ± 0.83% | 96.30% | 87.8% |
| **`PreSig (0, +0.35, −15) + CF (50%)`** | **57** | **8.46 ± 0.80%** | **97.16%** | **87.9%** |

### Study 2: Parkinson's Disease Motor Assessment (`Daphnet FoG` & `PADS Smartwatch`)

**2A. `Daphnet FoG` (64 Hz, Strict 8-Patient LOSO, RF-300, no long temporal context):**
| System | **Mean LOSO AUC** | **Mean LOSO EER** | **Spec@95** |
|---|---:|---:|---:|
| `RAW (0, 0, 0)` | 92.25% | 13.99% | 68.69% |
| `Wrong-Sign (0, +0.35, +20)` | 92.42% | 13.66% | 68.64% |
| `MFCC + Δ + ΔΔ` *(San-Segundo et al., 2016)* | 92.14% | 13.41% | 68.35% |
| `PreSig (0, +0.35, −20) + CF (50%)` | 92.58% | 13.19% | 68.28% |
| `PreSig (0, +0.35, −20)` Blind | 92.88% | 12.73% | 68.96% |
| **`PreSig (0, +0.35, −20) + CS (50%)`** | **93.05%** | **12.65%** | **69.84%** |
| **Fusion 50/50 `PreSig(CS) + MFCC`** | **93.04%** | **12.37%** | 67.73% |
| *SOTA: San-Segundo et al. (2019, 1D-CNN + context)* | *~93.0%* | *12.50%* | — |

**2B. `PADS Smartwatch` (100 Hz, ALL 469 Official PhysioNet Patients, 7 Bilateral Tasks, 10-Fold CV, Per-Task RF-300):**
| System (Smartwatch-Only) | Input / Dims | **PD vs. HC (BalAcc / AUC)** | **PD vs. DD (BalAcc / AUC)** |
|---|---:|---|---|
| `PreSig (0, +0.35, −15) + CF (50%)` | 912 | 84.07 ± 3.81% / 91.87% | 64.69 ± 4.74% / 71.55% |
| `MFCC + Δ + ΔΔ` *(San-Segundo et al., 2016)* | 960 | 84.43 ± 3.77% / 92.40% | 66.83 ± 4.67% / 74.27% |
| `PreSig (0, +0.35, −15) + CS (50%)` | 912 | 83.17 ± 3.89% / 91.08% | 68.61 ± 4.61% / 72.52% |
| **`Fusion 50/50 PreSig(CS) + MFCC`** | **1,872** | **83.71 ± 3.84% / 92.12%** | **69.18 ± 4.58% / 74.11%** |
| *SOTA: Varghese et al. (2024)* | *Watch signals* | *~84–86% / —* | *~66–68% / —* |

### Study 3: Gait-Based Person Identification (5 Datasets, Micro & Macro EER)

**3A. `WISDM-19` (51 subjects, 20 Hz, $\beta = -6.0$, 10-Fold Contiguous CV `2.5s-Avg`, `CS` 50%, RF-300):**
| Condition | Gil-Martín CNN (Acc / EER) | **PreSig Acc (±95% CI)** | **Micro-EER** | **Macro-EER** | **AUC** |
|---|---|---:|---:|---:|---:|
| Walking Phone | 99.35% / 1.65% | **99.19 ± 0.56%** | **0.41%** | **0.13%** | 99.99% |
| Walking Watch | 96.73% / 2.31% | **95.49 ± 1.32%** | **2.31%** | **1.77%** | 99.76% |
| Walking All | 99.78% / 0.88% | **99.45 ± 0.48%** | **0.33%** | **0.14%** | 99.99% |
| Jogging Phone | 99.32% / 1.05% | **99.59 ± 0.40%** | **0.21%** | **0.17%** | 99.98% |
| Jogging Watch | 99.09% / 1.37% | **97.96 ± 0.91%** | **1.08%** | **0.55%** | 99.95% |
| Jogging All | 99.66% / 0.98% | **99.77 ± 0.32%** | **0.13%** | **0.10%** | 100.00% |
| Stairs Phone | 97.56% / 2.92% | **98.22 ± 0.84%** | **0.53%** | **0.41%** | 99.91% |
| Stairs Watch | 88.44% / 4.09% | **85.60 ± 2.30%** | 5.15% | **3.95%** | 98.88% |
| Stairs All | 99.56% / 1.36% | **98.94 ± 0.69%** | **0.47%** | **0.30%** | 99.95% |

**3B. Generalization to 4 External 50 Hz Gait Datasets ($\beta = -15.0$, 5-Fold Contiguous CV, RF-300):**
| Dataset (50 Hz) | Subjects | **PreSig (Acc / Micro / Macro EER)** | `MFCC + Δ + ΔΔ` (Acc / Micro / Macro EER) |
|---|---:|---|---|
| `UCI HAR` (Walking) | 30 | 97.44% / 0.91% / 0.85% | 97.68% / 0.67% / 0.72% |
| `UCI HAR` (Multi-Gait) | 30 | **88.14% / 3.45% / 2.92%** | 86.49% / 4.50% / 3.66% |
| `MotionSense` (Walking) | 24 | 97.48% / 1.60% / 1.58% | 98.25% / 1.18% / 1.15% |
| `MotionSense` (Multi-Gait) | 24 | 95.04% / 2.31% / 2.08% | 96.51% / 1.85% / 1.42% |
| **`UCI HAR70+` (Older Adults 70–95 yrs)** | 18 | **94.93% / 2.18% / 1.77%** | 91.34% / 3.79% / 3.79% |
| **`UCI HARTH` (Free-Living Adults)** | 21 | **94.97% / 2.09% / 1.82%** | 87.06% / 4.96% / 5.12% |

---

## 4. Repository Structure & Reproducibility

- `presignal/linear.py`: Unified Pre-Signal Transform, physical $\beta^*$ law, exact inverse, $L_{80\%}$ estimator, and 57-dim quality-gated extractor (`CF` / `CS`).
- `presignal/metrics.py`: Binary and multiclass metrics with 95% Wald CIs, Micro-EER, and Macro-EER.
- `tests/test_presignal.py`: End-to-end verification tests (invertibility, $\beta^*$ scaling law, shapes, metrics).
- `examples/quickstart.py`: Minimal runnable usage example.
- `experiments/`: Full reproducible benchmark scripts for Studies 1, 2, and 3. All transform parameters ($\gamma=0$, $\alpha=+0.35$, $\beta^* = -\frac{1}{2}f_s\tau_{\text{event}}$, and Top-50% median quality gating) are fixed *a priori* from physical principles with zero validation/test hyperparameter tuning.
  - Speech 69.3k: `python experiments/01_speech_deepfake/run_fornorm_69300_q1crest.py`
  - Speech & Daphnet ablations: `python experiments/00_transform_theory_diagnostics/run_final_speech_and_daphnet_ablations.py`
  - Validation-only diagnostic check: `python experiments/00_transform_theory_diagnostics/run_validation_only_ablations.py`
  - 3-domain feature-family ablation: `python experiments/00_transform_theory_diagnostics/run_feature_family_ablation.py`
  - PADS 469 patients: `python experiments/03_parkinson_motor/run_pads_469_pertask_linear.py`
  - Gait all 5 datasets: `python experiments/02_gait_biometrics/run_final_gait_all5_with_macro_eer.py`

## 5. Citation

If you use this code or framework in your research, please cite:

```bibtex
@article{sansegundo2026presignal,
  title   = {The Pre-Signal Transform: Physics-Guided Causal De-Dispersion},
  author  = {San-Segundo, Rub{\'e}n and Gil-Mart{\'i}n, Manuel and Mart{\'i}n-Fern{\'a}ndez, Iv{\'a}n and Montero Mart{\'i}nez, Juan Manuel},
  journal = {Journal of the Franklin Institute (Submitted)},
  year    = {2026}
}
```

## 6. Funding

This work was funded by the Spanish Ministry of Science and Innovation through the projects **BRAINS** (`PID2024-155948OB-C52`) and **TRUSTBOOST** (`PID2023-150584OB-C21`), funded by `MCIN/AEI/10.13039/501100011033` and by the European Union *"NextGenerationEU/PRTR"*.

## License

Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
