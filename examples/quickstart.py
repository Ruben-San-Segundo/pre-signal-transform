"""
Quickstart Example — The Pre-Signal Transform (v2.0.0).

Demonstrates:
  1. Predicting the optimal dispersion parameter beta* from first-principles physics.
  2. Applying the Pre-Signal Transform and verifying exact invertibility.
  3. Extracting the unified 57-feature-per-channel representation with in-place
     quality-gated micro-window selection ('CF' and 'CS').
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from presignal import (
    FEATURE_NAMES_57,
    extract_linear_presignal_features,
    inverse_linear_presignal_transform,
    linear_presignal_transform,
    predict_physical_beta,
)


def main():
    # 1. Predict beta* from sampling rate and physical origin event duration
    for domain, fs, tau_s in [
        ("Speech glottal impulse (16 kHz, 1.9 ms)", 16000.0, 0.0019),
        ("Parkinson FoG step (64 Hz, 625 ms)", 64.0, 0.625),
        ("Gait step (50 Hz, 600 ms)", 50.0, 0.60),
        ("Gait step (20 Hz, 600 ms)", 20.0, 0.60),
        ("PD wrist tremor cycle (100 Hz, 300 ms)", 100.0, 0.30),
    ]:
        print(f"  {domain:<42} -> beta* = {predict_physical_beta(fs, tau_s):+6.2f}")

    # 2. Verify exact linear invertibility on a dispersive synthetic signal
    rng = np.random.default_rng(42)
    x = rng.standard_normal(1024)
    x -= np.mean(x)
    p = linear_presignal_transform(x, fs=16000.0, alpha=0.35, beta=-15.0)
    x_rec = inverse_linear_presignal_transform(p, fs=16000.0, alpha=0.35, beta=-15.0)
    print(f"\nExact invertibility max error: {np.max(np.abs(x - x_rec)):.2e}")

    # 3. Extract unified 57-dim features (Speech with CF, Gait 3-axis with CS)
    speech_batch = rng.standard_normal((5, 24000, 1))
    X_speech = extract_linear_presignal_features(
        speech_batch, fs=16000.0, beta=-15.0, half_w_ms=2.5, k_pool=24,
        quality_mode="CF", keep_frac=0.50,
    )
    gait_batch = rng.standard_normal((5, 200, 3))  # 3 axes -> auto-augmented with 3D magnitude (4 ch)
    X_gait = extract_linear_presignal_features(
        gait_batch, fs=20.0, beta=-6.0, half_w_ms=450.0, k_pool=8,
        quality_mode="CS", keep_frac=0.50,
    )
    print(f"Speech features shape: {X_speech.shape} ({len(FEATURE_NAMES_57)} dims/ch)")
    print(f"Gait features shape:   {X_gait.shape} (4 channels x {len(FEATURE_NAMES_57)} dims/ch)")


if __name__ == "__main__":
    main()
