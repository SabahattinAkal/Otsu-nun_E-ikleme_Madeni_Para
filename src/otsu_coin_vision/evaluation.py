"""Segmentation and detection metrics for labeled evaluation images."""

from __future__ import annotations

import numpy as np


def otsu_threshold_analysis(grayscale: np.ndarray) -> dict[str, object]:
    """Return Otsu's between-class variance for every possible threshold."""

    gray = np.asarray(grayscale)
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError("grayscale image must be a non-empty two-dimensional array")
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    histogram = np.bincount(gray.ravel(), minlength=256).astype(float)
    probability = histogram / histogram.sum()
    omega = np.cumsum(probability)
    cumulative_mean = np.cumsum(probability * np.arange(256))
    total_mean = cumulative_mean[-1]
    denominator = omega * (1.0 - omega)
    variance = np.zeros(256, dtype=float)
    valid = denominator > 1e-15
    variance[valid] = np.square(total_mean * omega[valid] - cumulative_mean[valid]) / denominator[valid]
    selected = int(np.argmax(variance))
    return {
        "selected_threshold": selected,
        "maximum_between_class_variance": float(variance[selected]),
        "foreground_fraction_at_selected": float(np.mean(gray > selected)),
        "between_class_variance": variance.tolist(),
    }


def render_threshold_svg(path, analysis: dict[str, object]):
    """Render a dependency-free SVG of Otsu's threshold objective."""

    from pathlib import Path

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(analysis["between_class_variance"], dtype=float)
    maximum = max(float(values.max()), 1e-12)
    width, height, margin = 900, 420, 58
    points = []
    for threshold, value in enumerate(values):
        x = margin + threshold / 255 * (width - 2 * margin)
        y = height - margin - value / maximum * (height - 2 * margin)
        points.append(f"{x:.1f},{y:.1f}")
    selected = int(analysis["selected_threshold"])
    selected_x = margin + selected / 255 * (width - 2 * margin)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{width/2}" y="30" text-anchor="middle" font-family="Arial" font-size="22">Otsu between-class variance</text>
<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#334155"/>
<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#334155"/>
<polyline fill="none" stroke="#2563eb" stroke-width="3" points="{' '.join(points)}"/>
<line x1="{selected_x:.1f}" y1="{margin}" x2="{selected_x:.1f}" y2="{height-margin}" stroke="#ef4444" stroke-width="2" stroke-dasharray="7 5"/>
<text x="{selected_x + 8:.1f}" y="{margin + 18}" font-family="Arial" font-size="14" fill="#b91c1c">selected {selected}</text>
<text x="{width/2}" y="{height-12}" text-anchor="middle" font-family="Arial" font-size="14">candidate threshold</text>
</svg>'''
    destination.write_text(svg, encoding="utf-8")
    return destination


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
