from __future__ import annotations

from typing import Any

import torch
from torch_geometric.data import Batch, Data

from src.contracts.model_spec import GraphMode, ModelSpec
from src.model.op_id_mapper import OperatorIdMapper


class PlanFeaturizer:
    """Pure logical-plan graph transformation for one model contract."""

    PLAN_NODE_TEMPLATE = "SQL Query: {}\nNode Operator: {}\nNode Property: {}"
    CONDITION_NODE_TEMPLATE = "Node Operator: {}\nNode Property: {}"

    def __init__(self, tokenizer: Any, model_spec: ModelSpec) -> None:
        self.tokenizer = tokenizer
        self.model_spec = model_spec

    def __call__(self, graph: Data) -> Data:
        return self.process(graph)

    def process(self, graph: Data) -> Data:
        if graph.num_nodes == 0:
            return self._empty_graph(graph)

        mode = self.model_spec.graph_mode
        if mode is GraphMode.NONE:
            return Data(num_nodes=graph.num_nodes, edge_index=graph.edge_index)
        if mode is GraphMode.OPERATOR_PROPERTIES:
            return self._process_operator_properties(graph)
        if mode is GraphMode.LOGICAL_PLAN_ATTRIBUTES:
            return self._process_plan_attributes(graph, include_conditions=False)
        if mode is GraphMode.LOGICAL_PLAN_WITH_CONDITION_ASTS:
            return self._process_plan_attributes(graph, include_conditions=True)
        raise ValueError(f"Unsupported graph mode: {mode}")

    def _empty_graph(self, graph: Data) -> Data:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        mode = self.model_spec.graph_mode
        if mode is GraphMode.NONE:
            return Data(num_nodes=0, edge_index=edge_index)
        if mode is GraphMode.OPERATOR_PROPERTIES:
            property_length = self._required_length(self.model_spec.property_max_length, "property")
            return Data(
                num_nodes=0,
                edge_index=edge_index,
                operator_ids=torch.empty((0,), dtype=torch.long),
                property_input_ids=torch.empty((0, property_length), dtype=torch.long),
                property_attention_mask=torch.empty((0, property_length), dtype=torch.long),
            )

        node_length = self._required_length(
            self.model_spec.node_attribute_max_length,
            "node attribute",
        )
        attributes = {
            "num_nodes": 0,
            "edge_index": edge_index,
            "graph_attributes_input_ids": torch.empty((0, node_length), dtype=torch.long),
            "graph_attributes_attention_mask": torch.empty((0, node_length), dtype=torch.long),
        }
        if mode is GraphMode.LOGICAL_PLAN_WITH_CONDITION_ASTS:
            attributes["graph_node_asts"] = Batch()
        return Data(**attributes)

    def _process_operator_properties(self, graph: Data) -> Data:
        property_length = self._required_length(self.model_spec.property_max_length, "property")
        operator_ids = torch.tensor(
            [OperatorIdMapper.operator_to_id(operator) for operator in graph.types],
            dtype=torch.long,
        )
        encoded = self.tokenizer(
            graph.properties,
            truncation=False,
            padding="max_length",
            max_length=property_length,
            return_tensors="pt",
        )
        return Data(
            num_nodes=graph.num_nodes,
            edge_index=graph.edge_index,
            operator_ids=operator_ids,
            property_input_ids=encoded["input_ids"],
            property_attention_mask=encoded["attention_mask"],
        )

    def _process_plan_attributes(self, graph: Data, *, include_conditions: bool) -> Data:
        node_length = self._required_length(
            self.model_spec.node_attribute_max_length,
            "node attribute",
        )
        graph_attributes = [
            self.PLAN_NODE_TEMPLATE.format(graph.sql, operator, attribute)
            for operator, attribute in zip(graph.types, graph.properties)
        ]
        encoded = self.tokenizer(
            graph_attributes,
            truncation=True,
            padding="max_length",
            max_length=node_length,
            return_tensors="pt",
        )
        output = {
            "num_nodes": graph.num_nodes,
            "edge_index": graph.edge_index,
            "graph_attributes_input_ids": encoded["input_ids"],
            "graph_attributes_attention_mask": encoded["attention_mask"],
        }
        if include_conditions:
            condition_length = self._required_length(
                self.model_spec.condition_node_attribute_max_length,
                "condition node attribute",
            )
            condition_graphs = [
                self._process_condition_graph(condition, condition_length)
                for condition in graph.conditions
            ]
            output["graph_node_asts"] = Batch.from_data_list(condition_graphs)
        return Data(**output)

    def _process_condition_graph(self, graph: Data, max_length: int) -> Data:
        if graph.num_nodes == 0:
            return Data(
                num_nodes=0,
                edge_index=torch.empty((2, 0), dtype=torch.long),
                graph_attributes_input_ids=torch.empty((0, max_length), dtype=torch.long),
                graph_attributes_attention_mask=torch.empty((0, max_length), dtype=torch.long),
            )
        attributes = [
            self.CONDITION_NODE_TEMPLATE.format(operator, attribute)
            for operator, attribute in zip(graph.types, graph.properties)
        ]
        encoded = self.tokenizer(
            attributes,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        return Data(
            num_nodes=graph.num_nodes,
            edge_index=graph.edge_index,
            graph_attributes_input_ids=encoded["input_ids"],
            graph_attributes_attention_mask=encoded["attention_mask"],
        )

    @staticmethod
    def _required_length(value: int | None, label: str) -> int:
        if value is None:
            raise ValueError(f"Model contract does not define {label} max length")
        return value
