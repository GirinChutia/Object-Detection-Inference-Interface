"""Evaluation and parity comparison utilities (torch-free)."""

from .accuracy import EvalComparison, EvalReport, evaluate, evaluate_predictions
from .dataset import EvalDataset, load_dataset
from .diff import DiffReport, ImageDiff, diff

__all__ = [
    "DiffReport",
    "EvalComparison",
    "EvalDataset",
    "EvalReport",
    "ImageDiff",
    "diff",
    "evaluate",
    "evaluate_predictions",
    "load_dataset",
]
