from __future__ import annotations

from typing import Any, Sequence

from torch.utils.data import Dataset
from torch_geometric.data import Batch

from src.dataset.dataset_utils import load_eval_dataset
from src.dataset.feature_store import FeatureStore, feature_path
from src.dataset.sample_identity import with_record_identity


class HierarchicalFeatureDataset(Dataset):
    """Question-SQL pairs with pre-computed hierarchical (LP + AST) features.

    Labels follow the training convention of the verifier: ``1`` for valid
    SQL (execution result equals the gold result) and ``0`` otherwise.
    """

    def __init__(
        self,
        dataset_name: str,
        mode: str,
        embedding_model_name: str,
        *,
        store: FeatureStore | None = None,
        records: Sequence[dict] | None = None,
    ) -> None:
        super().__init__()
        if records is None:
            records = load_eval_dataset(dataset_name, mode)
        self.records = [with_record_identity(record) for record in records]
        self.store = store or FeatureStore.load(feature_path(embedding_model_name, dataset_name, mode))
        missing = self.store.missing(record["sample_id"] for record in self.records)
        if missing:
            raise ValueError(
                f"{len(missing)} samples of {dataset_name}-{mode} have no features; "
                "re-run preprocess/encode_features.py"
            )
        self.label_list = [1 if record["status"] == "Success" else 0 for record in self.records]

    @property
    def sample_ids(self) -> list[str]:
        return [record["sample_id"] for record in self.records]

    @property
    def group_ids(self) -> list[str]:
        return [record["split_group_id"] for record in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        return self.store.get(self.records[index]["sample_id"], label=self.label_list[index])


class HierarchicalBatchCollator:
    def __call__(self, batch: Sequence[Any]) -> dict[str, Any]:
        graph_batch = Batch.from_data_list(list(batch))
        labels = graph_batch.y.long()
        del graph_batch.y
        return {"graph_batch": graph_batch, "labels": labels}
