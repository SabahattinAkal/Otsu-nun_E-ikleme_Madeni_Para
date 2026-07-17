"""Segmentation and detection metrics for labeled evaluation images."""

from __future__ import annotations

import numpy as np


def binary_mask_metrics(predicted: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(predicted) > 0
    truth = np.asarray(ground_truth) > 0
    if prediction.shape != truth.shape:
        raise ValueError("predicted and ground_truth masks must have the same shape")
    true_positive = int(np.logical_and(prediction, truth).sum())
    false_positive = int(np.logical_and(prediction, ~truth).sum())
    false_negative = int(np.logical_and(~prediction, truth).sum())
    union = true_positive + false_positive + false_negative
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "iou": round(true_positive / union if union else 1.0, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def count_metrics(predicted_count: int, actual_count: int) -> dict[str, float | int]:
    if predicted_count < 0 or actual_count < 0:
        raise ValueError("counts cannot be negative")
    absolute_error = abs(predicted_count - actual_count)
    accuracy = 1.0 if actual_count == 0 and predicted_count == 0 else max(0.0, 1 - absolute_error / max(1, actual_count))
    return {
        "predicted_count": predicted_count,
        "actual_count": actual_count,
        "absolute_error": absolute_error,
        "count_accuracy": round(accuracy, 6),
    }
