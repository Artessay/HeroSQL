import pytorch_lightning as pl
from torch.utils.data import DataLoader

from src.contracts.model_spec import BatchMode, get_model_spec
from src.dataset.split import split_dataset_by_group
from src.dataset.triple_stream_dataset import TripleStreamDataset


class TripleStreamDataModule(pl.LightningDataModule):
    def __init__(
        self,
        dataset_name: str = "bird",
        batch_size: int = 4,
        num_workers: int = 64,
        method_name: str | None = None,
        embedding_model_name: str | None = None,
        val_fraction: float = 0.2,
        split_seed: int = 2025,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dataset_name = dataset_name
        self.method_name = method_name
        self.embedding_model_name = embedding_model_name
        self.val_fraction = val_fraction
        self.split_seed = split_seed
        self.collate_fn = None

    def _uses_features(self) -> bool:
        return (
            self.method_name is not None
            and get_model_spec(self.method_name).batch_mode is BatchMode.HIERARCHICAL_FEATURES
        )

    def _build_dataset(self, mode: str):
        if self._uses_features():
            from src.dataset.hierarchical_dataset import HierarchicalFeatureDataset

            return HierarchicalFeatureDataset(self.dataset_name, mode, self.embedding_model_name)
        return TripleStreamDataset(
            self.dataset_name,
            mode,
            self.method_name,
            self.embedding_model_name,
        )

    def _collator(self, dataset):
        if self._uses_features():
            from src.dataset.hierarchical_dataset import HierarchicalBatchCollator

            return HierarchicalBatchCollator()
        return dataset.collator

    def setup(self, stage: str | None) -> None:
        if stage in (None, "fit"):
            source_dataset = self._build_dataset("train")
            self.train_dataset, self.val_dataset = split_dataset_by_group(
                source_dataset,
                val_fraction=self.val_fraction,
                seed=self.split_seed,
            )
            self.collate_fn = self._collator(source_dataset)

        if stage in (None, "test"):
            self.test_dataset = self._build_dataset("dev")
            if self.collate_fn is None:
                self.collate_fn = self._collator(self.test_dataset)

        if stage not in (None, "fit", "test"):
            raise NotImplementedError(f"Stage `{stage}` not supported")

    def train_dataloader(self):
        return self._dataloader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._dataloader(self.val_dataset, shuffle=False)

    def test_dataloader(self):
        return self._dataloader(self.test_dataset, shuffle=False)

    def _dataloader(self, dataset, *, shuffle: bool):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=self.collate_fn,
        )
