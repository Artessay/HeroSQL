"""Public data APIs, loaded lazily to keep preprocessing imports lightweight."""

from importlib import import_module


__all__ = [
    "DatasetAlignmentError",
    "PlanFeaturizer",
    "TripleStreamBatchCollator",
    "TripleStreamDataModule",
    "TripleStreamDataset",
    "TripleStreamExample",
    "TripleStreamRepository",
    "load_eval_dataset",
    "load_plan_dataset",
    "split_dataset_by_group",
]

_LAZY_IMPORTS = {
    "load_eval_dataset": ("src.dataset.dataset_utils", "load_eval_dataset"),
    "load_plan_dataset": ("src.dataset.dataset_utils", "load_plan_dataset"),
    "TripleStreamBatchCollator": (
        "src.dataset.batch_collator",
        "TripleStreamBatchCollator",
    ),
    "PlanFeaturizer": ("src.dataset.plan_featurizer", "PlanFeaturizer"),
    "DatasetAlignmentError": (
        "src.dataset.repository",
        "DatasetAlignmentError",
    ),
    "TripleStreamExample": ("src.dataset.repository", "TripleStreamExample"),
    "TripleStreamRepository": (
        "src.dataset.repository",
        "TripleStreamRepository",
    ),
    "split_dataset_by_group": (
        "src.dataset.split",
        "split_dataset_by_group",
    ),
    "TripleStreamDataset": (
        "src.dataset.triple_stream_dataset",
        "TripleStreamDataset",
    ),
    "TripleStreamDataModule": (
        "src.dataset.triple_stream_module",
        "TripleStreamDataModule",
    ),
}


def __getattr__(name: str):
    try:
        module_name, attribute_name = _LAZY_IMPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value
