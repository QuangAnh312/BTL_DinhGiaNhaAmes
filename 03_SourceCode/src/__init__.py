"""Code dùng chung: custom transformer, kiến trúc pipeline và xử lý dữ liệu."""

from .analysis import (
    group_errors,
    lasso_coefficients,
    oof_predict,
    permutation_errors,
    residual_table,
    worst_predictions,
)
from .data import load_raw, load_split, remove_outliers
from .pipeline import build_pipeline, build_preprocessor, get_models
from .plots import plot_model_evaluation
from .transformers import FeatureAdder, MissingHandler, OrdinalMapper

__all__ = [
    "FeatureAdder",
    "MissingHandler",
    "OrdinalMapper",
    "build_pipeline",
    "build_preprocessor",
    "get_models",
    "group_errors",
    "lasso_coefficients",
    "load_raw",
    "load_split",
    "oof_predict",
    "permutation_errors",
    "remove_outliers",
    "residual_table",
    "plot_model_evaluation",
    "worst_predictions",
]
