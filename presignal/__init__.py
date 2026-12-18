"""
The Pre-Signal Transform Library (v2.0.0)
=========================================

A physics-inspired Linear Dispersive Pre-Signal Transform and Quality-Gated
Micro-Window feature extraction framework for acoustic, inertial, and
biomedical signals.

Licensed under the Apache License, Version 2.0.
"""

from .linear import (
    FEATURE_NAMES_57,
    LinearPreSignalPreset,
    SPEECH_LINEAR_PRESET,
    DAPHNET_LINEAR_PRESET,
    PADS_LINEAR_PRESET,
    GAIT_20HZ_LINEAR_PRESET,
    GAIT_50HZ_LINEAR_PRESET,
    predict_physical_beta,
    augment_3d_magnitudes,
    linear_presignal_transform,
    inverse_linear_presignal_transform,
    estimate_microwindow_half_width_ms,
    extract_linear_presignal_features,
)
from .transform import (
    PreSignalParams,
    pre_signal_transform,
    optimize_presignal_params,
    cross_channel_phat,
)
from .features import (
    DomainConfig,
    SPEECH_CONFIG,
    GAIT_CONFIG,
    TREMOR_CONFIG,
    InertialCalibration,
    fit_inertial_calibration,
    extract_presignal_features,
    extract_multichannel_features,
    extract_presignal_inertial_batch,
)
from .metrics import (
    wald_ci_95,
    format_metric_ci,
    compute_eer,
    compute_spec_at_sens,
    evaluate_binary,
    evaluate_multiclass,
)

__version__ = "2.0.0"
__all__ = [
    # Core unified Linear Dispersive Pre-Signal API (v2.0)
    "FEATURE_NAMES_57",
    "LinearPreSignalPreset",
    "SPEECH_LINEAR_PRESET",
    "DAPHNET_LINEAR_PRESET",
    "PADS_LINEAR_PRESET",
    "GAIT_20HZ_LINEAR_PRESET",
    "GAIT_50HZ_LINEAR_PRESET",
    "predict_physical_beta",
    "augment_3d_magnitudes",
    "linear_presignal_transform",
    "inverse_linear_presignal_transform",
    "estimate_microwindow_half_width_ms",
    "extract_linear_presignal_features",
    # Generalized parametric & legacy API (backward compatible)
    "PreSignalParams",
    "pre_signal_transform",
    "optimize_presignal_params",
    "cross_channel_phat",
    "DomainConfig",
    "SPEECH_CONFIG",
    "GAIT_CONFIG",
    "TREMOR_CONFIG",
    "InertialCalibration",
    "fit_inertial_calibration",
    "extract_presignal_features",
    "extract_multichannel_features",
    "extract_presignal_inertial_batch",
    # Evaluation metrics (with 95% Wald CI, Micro-EER, Macro-EER)
    "wald_ci_95",
    "format_metric_ci",
    "compute_eer",
    "compute_spec_at_sens",
    "evaluate_binary",
    "evaluate_multiclass",
]
