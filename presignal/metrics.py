"""
Evaluation Metrics and 95% Confidence Intervals.

Implements the standard binomial 95% confidence interval:

    CI_95(p, n) = +/- 1.96 * sqrt( p * (100 - p) / n )

where p in [0, 100] is the percentage metric (e.g., Accuracy, EER, Sensitivity,
or Specificity) and n is the number of test samples.

Pure NumPy implementation (zero heavy ML dependencies required for evaluation).
"""

from typing import Dict, Optional, Tuple

import numpy as np


def wald_ci_95(p_percent: float, n: int) -> float:
    """
    Compute the 95% confidence interval half-width in percentage points:
        1.96 * sqrt(p * (100 - p) / n)
    """
    if n <= 0:
        return 0.0
    p_clamped = float(np.clip(p_percent, 0.0, 100.0))
    return float(1.96 * np.sqrt(p_clamped * (100.0 - p_clamped) / float(n)))


def format_metric_ci(p_percent: float, n: int, decimals: int = 2) -> str:
    """Format a percentage metric with its 95% CI as 'XX.XX ± Y.YY'."""
    ci = wald_ci_95(p_percent, n)
    return f"{p_percent:.{decimals}f} ± {ci:.{decimals}f}"


def _roc_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact ROC curve (FPR, TPR) sorted by descending score."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    # Indices where score value changes
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thr_idx = np.concatenate([distinct, [len(y_sorted) - 1]])

    tps = np.cumsum(y_sorted)[thr_idx]
    fps = (1 + thr_idx) - tps

    n_pos = max(1, int(tps[-1]))
    n_neg = max(1, int(fps[-1]))

    fpr = np.concatenate([[0.0], fps / float(n_neg)])
    tpr = np.concatenate([[0.0], tps / float(n_pos)])
    return fpr, tpr


def _roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via trapezoidal integration."""
    fpr, tpr = _roc_curve_np(y_true, y_score)
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))


def _macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact Macro-averaged F1 score."""
    classes = np.unique(np.concatenate([y_true, y_pred]))
    f1s = []
    for c in classes:
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Compute Equal Error Rate (EER) in percentage [0, 100] from binary labels
    and continuous decision scores (higher score = positive class 1).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return 50.0
    fpr, tpr = _roc_curve_np(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = 0.5 * (fpr[idx] + fnr[idx])
    return float(100.0 * eer)


def compute_spec_at_sens(
    y_true: np.ndarray, y_score: np.ndarray, target_sens: float = 0.95
) -> float:
    """
    Compute Specificity (TNR, in %) at the operating point where
    Sensitivity (TPR) >= target_sens (default 95%).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr = _roc_curve_np(y_true, y_score)
    valid = np.where(tpr >= target_sens)[0]
    if valid.size == 0:
        return 0.0
    best_fpr = float(np.min(fpr[valid]))
    return float(100.0 * (1.0 - best_fpr))


def evaluate_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> Dict[str, object]:
    """
    Evaluate a binary classification task with 95% confidence intervals.

    Returns a dictionary containing Accuracy, EER, AUC-ROC, Sensitivity (TPR),
    Specificity (TNR), Specificity@95%Sensitivity, sample counts, and
    ready-to-tabulate formatted strings.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_score = np.asarray(y_score, dtype=np.float64)

    n_total = int(len(y_true))
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))

    acc = float(100.0 * np.mean(y_true == y_pred)) if n_total > 0 else 0.0
    eer = compute_eer(y_true, y_score)
    auc = float(100.0 * _roc_auc_np(y_true, y_score)) if len(np.unique(y_true)) == 2 else 50.0

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    sens = float(100.0 * tp / n_pos) if n_pos > 0 else 0.0
    spec = float(100.0 * tn / n_neg) if n_neg > 0 else 0.0
    spec95 = compute_spec_at_sens(y_true, y_score, target_sens=0.95)

    return {
        "n": n_total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "accuracy": acc,
        "accuracy_ci95": wald_ci_95(acc, n_total),
        "accuracy_str": format_metric_ci(acc, n_total),
        "eer": eer,
        "eer_ci95": wald_ci_95(eer, n_total),
        "eer_str": format_metric_ci(eer, n_total),
        "auc": auc,
        "sensitivity": sens,
        "sensitivity_ci95": wald_ci_95(sens, n_pos),
        "sensitivity_str": format_metric_ci(sens, n_pos),
        "specificity": spec,
        "specificity_ci95": wald_ci_95(spec, n_neg),
        "specificity_str": format_metric_ci(spec, n_neg),
        "spec_at_95_sens": spec95,
        "spec_at_95_sens_ci95": wald_ci_95(spec95, n_neg),
        "spec_at_95_sens_str": format_metric_ci(spec95, n_neg),
    }


def evaluate_multiclass(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    classes: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Evaluate a multi-class identification task (e.g., Gait Biometrics) with
    95% confidence intervals, plus pooled one-vs-rest verification EER/AUC
    when probability/score matrix y_proba is provided.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_total = int(len(y_true))

    acc = float(100.0 * np.mean(y_true == y_pred)) if n_total > 0 else 0.0
    macro_f1 = float(100.0 * _macro_f1_np(y_true, y_pred))

    res = {
        "n": n_total,
        "accuracy": acc,
        "accuracy_ci95": wald_ci_95(acc, n_total),
        "accuracy_str": format_metric_ci(acc, n_total),
        "macro_f1": macro_f1,
        "macro_f1_ci95": wald_ci_95(macro_f1, n_total),
        "macro_f1_str": format_metric_ci(macro_f1, n_total),
    }

    if y_proba is not None:
        if classes is None:
            classes = np.unique(y_true)
        cls_to_idx = {c: idx for idx, c in enumerate(classes)}
        target_scores = []
        impostor_scores = []
        for i, yt in enumerate(y_true):
            if yt not in cls_to_idx:
                continue
            ci = cls_to_idx[yt]
            row = y_proba[i]
            target_scores.append(row[ci])
            impostor_scores.append(np.delete(row, ci))

        if target_scores:
            t_arr = np.asarray(target_scores, dtype=np.float64)
            imp_arr = np.concatenate(impostor_scores).astype(np.float64)
            y_bin = np.concatenate([np.ones(len(t_arr), dtype=int), np.zeros(len(imp_arr), dtype=int)])
            s_bin = np.concatenate([t_arr, imp_arr])
            eer = compute_eer(y_bin, s_bin)
            auc = float(100.0 * _roc_auc_np(y_bin, s_bin))
            res["eer"] = eer
            res["eer_ci95"] = wald_ci_95(eer, n_total)
            res["eer_str"] = format_metric_ci(eer, n_total)
            res["auc"] = auc

            # Per-subject (macro-averaged) one-vs-rest EER
            per_cls_eers = []
            for ci, c in enumerate(classes):
                y_c = (y_true == c).astype(int)
                if np.any(y_c == 1) and np.any(y_c == 0):
                    per_cls_eers.append(compute_eer(y_c, y_proba[:, ci]))
            if per_cls_eers:
                eer_macro = float(np.mean(per_cls_eers))
                eer_macro_std = float(np.std(per_cls_eers))
                res["eer_macro"] = eer_macro
                res["eer_macro_std"] = eer_macro_std
                res["eer_macro_ci95"] = wald_ci_95(eer_macro, n_total)
                res["eer_macro_str"] = format_metric_ci(eer_macro, n_total)

    return res
