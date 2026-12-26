"""Point, asymmetric, probabilistic (pinball/coverage), and surge-detection evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    denom = np.abs(y_true) + np.abs(y_pred) + eps
    return float(200.0 * np.mean(np.abs(y_true - y_pred) / denom))


def asymmetric_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    under_weight: float = 3.0,
    over_weight: float = 1.0,
) -> float:
    err = y_true - y_pred
    cost = np.where(err >= 0, under_weight * err, over_weight * (-err))
    return float(np.mean(cost))


def pinball_loss(y_true: np.ndarray, y_quant: np.ndarray, quantile: float) -> float:
    """Mean pinball (quantile) loss at level ``quantile`` in (0, 1)."""
    diff = y_true - y_quant
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def empirical_coverage(y_true: np.ndarray, y_upper: np.ndarray) -> float:
    """Fraction of realized outcomes ``<= y_upper`` (target ~= q for upper quantile q)."""
    return float(np.mean(y_true <= y_upper))


def surge_detection_metrics(
    y_true: np.ndarray,
    y_alert_score: np.ndarray,
    surge_threshold: float,
) -> dict[str, float]:
    """Evaluate top-decile surge detection using a threshold learned ONLY on training history."""
    actual_surge = (y_true >= surge_threshold).astype(int)
    pred_surge = (y_alert_score >= surge_threshold).astype(int)

    tp = int(np.sum((actual_surge == 1) & (pred_surge == 1)))
    fp = int(np.sum((actual_surge == 0) & (pred_surge == 1)))
    fn = int(np.sum((actual_surge == 1) & (pred_surge == 0)))
    tn = int(np.sum((actual_surge == 0) & (pred_surge == 0)))

    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    fpr = fp / max(fp + tn, 1)

    if actual_surge.sum() > 0 and actual_surge.sum() < len(actual_surge):
        pr_auc = float(average_precision_score(actual_surge, y_alert_score))
    else:
        pr_auc = float("nan")

    return {
        "surge_threshold": float(surge_threshold),
        "surge_support": int(actual_surge.sum()),
        "surge_recall": float(recall),
        "surge_precision": float(precision),
        "surge_f1": float(f1),
        "surge_fpr": float(fpr),
        "surge_pr_auc": pr_auc,
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_point: np.ndarray,
    quantiles: dict[float, np.ndarray] | None = None,
    surge_threshold: float | None = None,
    under_weight: float = 3.0,
    over_weight: float = 1.0,
) -> dict[str, float]:
    """Compute the full point, asymmetric, probabilistic, and surge metric bundle."""
    mask = np.isfinite(y_true) & np.isfinite(y_point)
    yt = np.asarray(y_true[mask], dtype=float)
    yp = np.asarray(y_point[mask], dtype=float)
    res: dict[str, float] = {
        "n_obs": int(len(yt)),
        "mae": mae(yt, yp),
        "rmse": rmse(yt, yp),
        "smape": smape(yt, yp),
        "bias": float(np.mean(yp - yt)),
        "asymmetric_cost": asymmetric_cost(yt, yp, under_weight=under_weight, over_weight=over_weight),
    }

    alert_score = yp
    if quantiles:
        for q, q_arr in sorted(quantiles.items()):
            q_label = f"p{int(round(q * 100))}"
            qa = np.asarray(q_arr[mask], dtype=float)
            res[f"pinball_{q_label}"] = pinball_loss(yt, qa, q)
            res[f"coverage_{q_label}"] = empirical_coverage(yt, qa)
        # Drive surge warning evaluation from P80 if present (risk-aware operational rule)
        if 0.8 in quantiles:
            alert_score = np.asarray(quantiles[0.8][mask], dtype=float)
        elif 0.9 in quantiles:
            alert_score = np.asarray(quantiles[0.9][mask], dtype=float)

    if surge_threshold is not None:
        sm = surge_detection_metrics(yt, alert_score, surge_threshold=surge_threshold)
        res.update(sm)

    return res
