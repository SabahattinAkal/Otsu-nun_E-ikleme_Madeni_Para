"""Command-line interface for Otsu Coin Vision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import build_stage_montage, load_rgb, run_pipeline, save_image
from .evaluation import otsu_threshold_analysis, render_threshold_svg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="otsu-coin-vision",
        description="Segment, measure, and count coin-like objects in an image.",
    )
    parser.add_argument("image", type=Path, help="input image path")
    parser.add_argument("--output", "-o", type=Path, default=Path("output"))
    parser.add_argument("--blur-kernel", type=int, default=7)
    parser.add_argument("--morph-kernel", type=int, default=5)
    parser.add_argument("--min-area-ratio", type=float, default=0.002)
    parser.add_argument("--max-area-ratio", type=float, default=0.45)
    parser.add_argument("--min-circularity", type=float, default=0.50)
    parser.add_argument("--method", choices=["contour", "watershed"], default="contour")
    parser.add_argument("--watershed-peak-ratio", type=float, default=0.55)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_pipeline(
        load_rgb(args.image),
        blur_kernel=args.blur_kernel,
        morph_kernel=args.morph_kernel,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        min_circularity=args.min_circularity,
        method=args.method,
        watershed_peak_ratio=args.watershed_peak_ratio,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    threshold_analysis = otsu_threshold_analysis(result.blurred)
    render_threshold_svg(args.output / "threshold_analysis.svg", threshold_analysis)
    for filename, image in {
        "01_grayscale.png": result.grayscale,
        "02_blurred.png": result.blurred,
        "03_global_mask.png": result.global_mask,
        "04_adaptive_mask.png": result.adaptive_mask,
        "05_otsu_mask.png": result.otsu_mask,
        "06_cleaned_mask.png": result.cleaned_mask,
        "07_detected_coins.png": result.overlay,
        "pipeline_montage.png": build_stage_montage(result),
    }.items():
        save_image(args.output / filename, image)
    report = {
        "input": str(args.image),
        "coin_count": result.coin_count,
        "segmentation_method": result.segmentation_method,
        "otsu_threshold": round(result.otsu_threshold, 4),
        "threshold_analysis": {
            "selected_threshold": threshold_analysis["selected_threshold"],
            "maximum_between_class_variance": round(threshold_analysis["maximum_between_class_variance"], 6),
            "foreground_fraction_at_selected": round(threshold_analysis["foreground_fraction_at_selected"], 6),
        },
        "detections": [item.to_dict() for item in result.detections],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0
