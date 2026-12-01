"""Stable contracts shared by the data and model layers."""

from .model_spec import (
    BatchMode,
    GraphMode,
    MODEL_SPECS,
    ModelSpec,
    build_model,
    get_model_spec,
)

__all__ = [
    "BatchMode",
    "GraphMode",
    "MODEL_SPECS",
    "ModelSpec",
    "build_model",
    "get_model_spec",
]
