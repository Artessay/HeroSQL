from __future__ import annotations

from typing import Any, Sequence

import torch
from torch_geometric.data import Batch

from src.contracts.model_spec import BatchMode, ModelSpec


class TripleStreamBatchCollator:
    """Build model inputs from examples according to a single ModelSpec."""

    QUESTION_TEMPLATE = "Schema: {}\nQuestion: {}"

    def __init__(self, tokenizer: Any, model_spec: ModelSpec) -> None:
        self.tokenizer = tokenizer
        self.model_spec = model_spec

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        schema_texts = [item["schema_text"] for item in batch]
        question_texts = [item["question_text"] for item in batch]
        sql_texts = [item["sql_text"] for item in batch]
        graph_batch = Batch.from_data_list([item["graph"] for item in batch])
        label_batch = torch.tensor([item["label"] for item in batch])

        mode = self.model_spec.batch_mode
        if mode is BatchMode.SCHEMA_QUESTION_GRAPH:
            schema = self._tokenize(schema_texts, None)
            question = self._tokenize(question_texts, None)
            return {
                "schema_input_ids": schema["input_ids"],
                "schema_attention_mask": schema["attention_mask"],
                "question_input_ids": question["input_ids"],
                "question_attention_mask": question["attention_mask"],
                "graph_batch": graph_batch,
                "labels": label_batch,
            }

        schema_value = schema_texts if self.model_spec.include_schema else ["None"] * len(batch)
        query_texts = [
            self.QUESTION_TEMPLATE.format(schema, question)
            for schema, question in zip(schema_value, question_texts)
        ]
        query = self._tokenize(query_texts, self.model_spec.query_max_length)
        result = {
            "query_input_ids": query["input_ids"],
            "query_attention_mask": query["attention_mask"],
        }

        if mode in (BatchMode.QUERY_SQL, BatchMode.QUERY_SQL_GRAPH):
            sql = self._tokenize(sql_texts, self.model_spec.sql_max_length)
            result.update(
                sql_input_ids=sql["input_ids"],
                sql_attention_mask=sql["attention_mask"],
            )
        if mode in (BatchMode.QUERY_GRAPH, BatchMode.QUERY_SQL_GRAPH):
            result["graph_batch"] = graph_batch
        result["labels"] = label_batch
        return result

    def _tokenize(self, texts: Sequence[str], max_length: int | None):
        options = {
            "padding": True,
            "truncation": True,
            "return_tensors": "pt",
        }
        if max_length is not None:
            options["max_length"] = max_length
        return self.tokenizer(texts, **options)
