"""Classical computer-vision stages for coin segmentation and counting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class CoinDetection:
    index: int
    center_x: float
    center_y: float
    radius: float
    area: float
    perimeter: float
    circularity: float
    bounding_box: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["bounding_box"] = list(self.bounding_box)
        return payload


@dataclass(frozen=True)
class PipelineResult:
    original: np.ndarray
    grayscale: np.ndarray
    blurred: np.ndarray
    global_mask: np.ndarray
    adaptive_mask: np.ndarray
    otsu_mask: np.ndarray
    cleaned_mask: np.ndarray
    overlay: np.ndarray
    otsu_threshold: float
    detections: tuple[CoinDetection, ...]
    segmentation_method: str
    watershed_labels: np.ndarray | None

    @property
    def coin_count(self) -> int:
        return len(self.detections)


def _validate_kernel(value: int, name: str) -> int:
    if value < 3 or value % 2 == 0:
        raise ValueError(f"{name} must be an odd integer of at least 3")
    return value


def _normalize_foreground(mask: np.ndarray) -> np.ndarray:
    """Make objects white by treating the image border as background."""

    border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    if float(border.mean()) > 127 or cv2.countNonZero(mask) > mask.size * 0.65:
        return cv2.bitwise_not(mask)
    return mask


def _watershed_contours(
    original: np.ndarray,
    cleaned_mask: np.ndarray,
    peak_ratio: float,
) -> tuple[list[np.ndarray], np.ndarray]:
    if not 0.1 <= peak_ratio <= 0.9:
        raise ValueError("watershed_peak_ratio must be between 0.1 and 0.9")
    distance = cv2.distanceTransform(cleaned_mask, cv2.DIST_L2, 5)
    maximum = float(distance.max())
    if maximum <= 0:
        return [], np.zeros(cleaned_mask.shape, dtype=np.int32)
    sure_foreground = np.zeros(cleaned_mask.shape, dtype=np.uint8)
    component_count, component_labels = cv2.connectedComponents(cleaned_mask)
    for component in range(1, component_count):
        component_mask = component_labels == component
        local_maximum = float(distance[component_mask].max())
        sure_foreground[np.logical_and(component_mask, distance >= peak_ratio * local_maximum)] = 255
    sure_background = cv2.dilate(cleaned_mask, np.ones((3, 3), np.uint8), iterations=2)
    unknown = cv2.subtract(sure_background, sure_foreground)
    _, markers = cv2.connectedComponents(sure_foreground)
    markers = markers.astype(np.int32) + 1
    markers[unknown == 255] = 0
    cv2.watershed(cv2.cvtColor(original, cv2.COLOR_RGB2BGR), markers)
    contours: list[np.ndarray] = []
    for label in np.unique(markers):
        if label <= 1:
            continue
        region = np.where(markers == label, 255, 0).astype(np.uint8)
        region_contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if region_contours:
            contours.append(max(region_contours, key=cv2.contourArea))
    return contours, markers


def run_pipeline(
    image: np.ndarray,
    *,
    blur_kernel: int = 7,
    morph_kernel: int = 5,
    min_area_ratio: float = 0.002,
    max_area_ratio: float = 0.45,
    min_circularity: float = 0.50,
    method: Literal["contour", "watershed"] = "contour",
    watershed_peak_ratio: float = 0.55,
) -> PipelineResult:
    """Run grayscale → blur → thresholds → morphology → contour detection."""

    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array")
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("image must have shape (height, width, 3) in RGB order")
    blur_kernel = _validate_kernel(blur_kernel, "blur_kernel")
    morph_kernel = _validate_kernel(morph_kernel, "morph_kernel")
    if not 0 <= min_circularity <= 1:
        raise ValueError("min_circularity must be between 0 and 1")
    if not 0 < min_area_ratio < max_area_ratio <= 1:
        raise ValueError("area ratios must satisfy 0 < min < max <= 1")
    if method not in {"contour", "watershed"}:
        raise ValueError("method must be 'contour' or 'watershed'")

    original = np.ascontiguousarray(image.astype(np.uint8, copy=False))
    grayscale = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(grayscale, (blur_kernel, blur_kernel), 0)

    _, global_mask = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
    adaptive_mask = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        3,
    )
    otsu_threshold, otsu_mask = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    global_mask = _normalize_foreground(global_mask)
    adaptive_mask = _normalize_foreground(adaptive_mask)
    otsu_mask = _normalize_foreground(otsu_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    cleaned = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

    watershed_labels: np.ndarray | None = None
    if method == "watershed":
        contours, watershed_labels = _watershed_contours(original, cleaned, watershed_peak_ratio)
    else:
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(original.shape[0] * original.shape[1])
    candidates: list[tuple[np.ndarray, float, float, float]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not min_area_ratio * image_area <= area <= max_area_ratio * image_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue
        circularity = float(4 * math.pi * area / (perimeter * perimeter))
        if circularity >= min_circularity:
            candidates.append((contour, area, perimeter, min(circularity, 1.0)))

    candidates.sort(key=lambda item: cv2.boundingRect(item[0])[:2][::-1])
    overlay = original.copy()
    detections: list[CoinDetection] = []
    for index, (contour, area, perimeter, circularity) in enumerate(candidates, start=1):
        (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
        x, y, width, height = cv2.boundingRect(contour)
        detections.append(
            CoinDetection(
                index=index,
                center_x=round(float(center_x), 2),
                center_y=round(float(center_y), 2),
                radius=round(float(radius), 2),
                area=round(area, 2),
                perimeter=round(perimeter, 2),
                circularity=round(circularity, 4),
                bounding_box=(int(x), int(y), int(width), int(height)),
            )
        )
        cv2.drawContours(overlay, [contour], -1, (40, 220, 90), 3)
        cv2.circle(overlay, (round(center_x), round(center_y)), round(radius), (255, 190, 35), 2)
        cv2.putText(
            overlay,
            str(index),
            (round(center_x) - 8, round(center_y) + 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        overlay,
        f"Coins: {len(detections)}",
        (14, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (30, 30, 255),
        2,
        cv2.LINE_AA,
    )
    return PipelineResult(
        original=original,
        grayscale=grayscale,
        blurred=blurred,
        global_mask=global_mask,
        adaptive_mask=adaptive_mask,
        otsu_mask=otsu_mask,
        cleaned_mask=cleaned,
        overlay=overlay,
        otsu_threshold=float(otsu_threshold),
        detections=tuple(detections),
        segmentation_method=method,
        watershed_labels=watershed_labels,
    )


def load_rgb(path: str | Path) -> np.ndarray:
    source = Path(path)
    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"could not read image: {source}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_image(path: str | Path, image: np.ndarray) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(destination), encoded):
        raise OSError(f"could not write image: {destination}")
    return destination


def build_stage_montage(result: PipelineResult) -> np.ndarray:
    stages = [
        ("Original", result.original),
        ("Grayscale", result.grayscale),
        ("Gaussian blur", result.blurred),
        (f"Otsu ({result.otsu_threshold:.1f})", result.otsu_mask),
        ("Morphology", result.cleaned_mask),
        (f"Detected: {result.coin_count}", result.overlay),
    ]
    height, width = result.original.shape[:2]
    header = 34
    canvas = np.full((2 * (height + header), 3 * width, 3), 247, dtype=np.uint8)
    for index, (label, stage) in enumerate(stages):
        row, column = divmod(index, 3)
        rgb = cv2.cvtColor(stage, cv2.COLOR_GRAY2RGB) if stage.ndim == 2 else stage
        y = row * (height + header)
        x = column * width
        canvas[y + header : y + header + height, x : x + width] = rgb
        cv2.putText(canvas, label, (x + 10, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 35, 35), 2)
    return canvas
