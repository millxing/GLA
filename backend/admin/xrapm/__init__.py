"""Offline xRAPM admin pipeline.

The package is intentionally independent from the API server path. It reads the
canonical NBA_Data repository, writes reproducible model artifacts, and exposes
small pure functions that can be tested with synthetic fixtures.
"""

from .pipeline import (
    build_xrapm_range,
    build_xrapm_base,
    build_rolling_xrapm,
    export_xrapm,
    predict_rolling_xrapm_games,
    train_xrapm_range,
    train_xrapm,
    validate_xrapm,
)

__all__ = [
    "build_xrapm_base",
    "build_xrapm_range",
    "build_rolling_xrapm",
    "export_xrapm",
    "predict_rolling_xrapm_games",
    "train_xrapm",
    "train_xrapm_range",
    "validate_xrapm",
]
