"""Public API for Otsu Coin Vision."""

from .pipeline import CoinDetection, PipelineResult, build_stage_montage, run_pipeline

__all__ = ["CoinDetection", "PipelineResult", "build_stage_montage", "run_pipeline"]
__version__ = "1.0.0"
