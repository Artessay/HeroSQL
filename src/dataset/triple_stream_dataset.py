from __future__ import annotations

from typing import Any

from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from src.contracts.model_spec import get_model_spec
from src.dataset.batch_collator import TripleStreamBatchCollator
from src.dataset.plan_featurizer import PlanFeaturizer
from src.dataset.repository import TripleStreamRepository
from src.dataset.split import split_dataset_by_group


class TripleStreamDataset(Dataset):
    """Thin compatibility facade over repository, featurizer, and collator."""

    def __init__(
        self,
        dataset_name: str,
        mode: str,
        method_name: str,
        embedding_model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        *,
        repository: TripleStreamRepository | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        super().__init__()
        self.model_spec = get_model_spec(method_name)
        self.method_name = self.model_spec.name
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(embedding_model_name)
        data_repository = repository or TripleStreamRepository(dataset_name, mode)
        self.examples = data_repository.load()
        self.featurizer = PlanFeaturizer(self.tokenizer, self.model_spec)
        self.collator = TripleStreamBatchCollator(self.tokenizer, self.model_spec)

        # Read-only compatibility views for callers that inspected the old
        # parallel lists. New code should use examples/sample_ids/group_ids.
        self.schema_list = [example.schema_text for example in self.examples]
        self.question_list = [example.question_text for example in self.examples]
        self.graph_list = [example.graph for example in self.examples]
        self.label_list = [example.label for example in self.examples]

    @property
    def sample_ids(self) -> list[str]:
        return [example.sample_id for example in self.examples]

    @property
    def group_ids(self) -> list[str]:
        return [example.split_group_id for example in self.examples]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        return {
            "schema_text": example.schema_text,
            "question_text": example.question_text,
            "sql_text": example.sql_text,
            "graph": self.featurizer(example.graph),
            "label": example.label,
        }

    def process_graph(self, graph):
        """Compatibility wrapper; inference should inject PlanFeaturizer directly."""
        return self.featurizer(graph)

    def multimodal_collate_fn(self, batch):
        """Compatibility wrapper preserving the historical DataLoader API."""
        return self.collator(batch)


def create_dataloader(
    dataset_name: str,
    batch_size: int,
    num_workers: int = 64,
    mode: str = "train",
    method_name: str = "hero",
    embedding_model_name: str = "Qwen/Qwen3-Embedding-0.6B",
    split_seed: int = 2025,
):
    if mode not in ("train", "test"):
        raise ValueError("mode must be 'train' or 'test'")

    if mode == "train":
        base_dataset = TripleStreamDataset(
            dataset_name,
            "train",
            method_name,
            embedding_model_name,
        )
        train_dataset, val_dataset = split_dataset_by_group(base_dataset, seed=split_seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=base_dataset.collator,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=base_dataset.collator,
        )
    else:
        train_loader, val_loader = None, None

    test_dataset = TripleStreamDataset(
        dataset_name,
        "dev",
        method_name,
        embedding_model_name,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=test_dataset.collator,
    )
    return train_loader, val_loader, test_loader
