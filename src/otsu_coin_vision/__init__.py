"""Public API for Otsu Coin Vision."""

from .pipeline import CoinDetection, PipelineResult, build_stage_montage, run_pipeline
from .evaluation import binary_mask_metrics, count_metrics

__all__ = ["CoinDetection", "PipelineResult", "binary_mask_metrics", "build_stage_montage", "count_metrics", "run_pipeline"]
__version__ = "1.1.0"
