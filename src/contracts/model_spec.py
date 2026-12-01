"""Single source of truth for model and input-feature contracts.

The registry deliberately stores import paths instead of importing the model
package eagerly.  This keeps the contract usable by the data layer without
loading PyTorch/Transformers models or creating an import cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from types import MappingProxyType
from typing import Any, Mapping


class GraphMode(str, Enum):
    """Graph representation required by a model."""

    NONE = "none"
    LOGICAL_PLAN_ATTRIBUTES = "logical_plan_attributes"
    LOGICAL_PLAN_WITH_CONDITION_ASTS = "logical_plan_with_condition_asts"
    OPERATOR_PROPERTIES = "operator_properties"
    # Full hierarchical representation (LP + ASTs of all node attributes)
    # with pre-computed context-guided embeddings.
    HIERARCHICAL_FEATURES = "hierarchical_features"


class BatchMode(str, Enum):
    """Tensor fields produced by the batch collator."""

    QUERY_GRAPH = "query_graph"
    QUERY_SQL_GRAPH = "query_sql_graph"
    QUERY_SQL = "query_sql"
    SCHEMA_QUESTION_GRAPH = "schema_question_graph"
    HIERARCHICAL_FEATURES = "hierarchical_features"


@dataclass(frozen=True)
class ModelSpec:
    """The model implementation and the exact data contract it consumes."""

    name: str
    model_class_path: str
    graph_mode: GraphMode
    batch_mode: BatchMode
    include_schema: bool
    query_max_length: int | None
    sql_max_length: int | None
    property_max_length: int | None
    node_attribute_max_length: int | None
    condition_node_attribute_max_length: int | None
    constructor_parameters: tuple[str, ...]

    def load_model_class(self) -> type:
        module_path, separator, class_name = self.model_class_path.partition(":")
        if not separator:
            raise ValueError(
                f"Invalid model class path {self.model_class_path!r}; expected 'module:ClassName'"
            )
        module = import_module(module_path)
        return getattr(module, class_name)


_COMMON_PARAMETERS = (
    "embedding_model_name",
    "hidden_dim",
    "projection_dim",
    "dropout",
)
_GRAPH_PARAMETERS = (*_COMMON_PARAMETERS, "gnn_num_layers")


def _hierarchical_spec(name: str, model_class_path: str) -> ModelSpec:
    return ModelSpec(
        name=name,
        model_class_path=model_class_path,
        graph_mode=GraphMode.HIERARCHICAL_FEATURES,
        batch_mode=BatchMode.HIERARCHICAL_FEATURES,
        include_schema=True,
        query_max_length=None,
        sql_max_length=None,
        property_max_length=None,
        node_attribute_max_length=None,
        condition_node_attribute_max_length=None,
        constructor_parameters=_GRAPH_PARAMETERS,
    )


MODEL_SPECS: Mapping[str, ModelSpec] = MappingProxyType(
    {
        # HeroSQL as described in the paper: nested GAT over the LP and the
        # ASTs of all LP-node attributes, on context-guided embeddings.
        "hero": _hierarchical_spec("hero", "src.model.hero:Hero"),
        # Ablations on the same features.
        "hero_wo_ast": _hierarchical_spec("hero_wo_ast", "src.model.hero:HeroWithoutAST"),
        "hero_wo_ast_lp": _hierarchical_spec("hero_wo_ast_lp", "src.model.hero:HeroWithoutASTLP"),
        # Former experimental cross-attention variant (condition ASTs only).
        "hero_v2": ModelSpec(
            name="hero_v2",
            model_class_path="src.model.hero_v2:HeroV2",
            graph_mode=GraphMode.LOGICAL_PLAN_WITH_CONDITION_ASTS,
            batch_mode=BatchMode.QUERY_SQL_GRAPH,
            include_schema=True,
            query_max_length=None,
            sql_max_length=None,
            property_max_length=None,
            node_attribute_max_length=768,
            condition_node_attribute_max_length=64,
            constructor_parameters=_GRAPH_PARAMETERS,
        ),
        "lope": ModelSpec(
            name="lope",
            model_class_path="src.model.lope:Lope",
            graph_mode=GraphMode.LOGICAL_PLAN_ATTRIBUTES,
            batch_mode=BatchMode.QUERY_GRAPH,
            include_schema=True,
            query_max_length=None,
            sql_max_length=None,
            property_max_length=None,
            node_attribute_max_length=768,
            condition_node_attribute_max_length=None,
            constructor_parameters=_GRAPH_PARAMETERS,
        ),
        "syntax": ModelSpec(
            name="syntax",
            model_class_path="src.model.syntax:Syntax",
            graph_mode=GraphMode.LOGICAL_PLAN_WITH_CONDITION_ASTS,
            batch_mode=BatchMode.QUERY_GRAPH,
            include_schema=True,
            query_max_length=None,
            sql_max_length=None,
            property_max_length=None,
            node_attribute_max_length=768,
            condition_node_attribute_max_length=64,
            constructor_parameters=_GRAPH_PARAMETERS,
        ),
        "satie": ModelSpec(
            name="satie",
            model_class_path="src.model.satie:Satie",
            graph_mode=GraphMode.OPERATOR_PROPERTIES,
            batch_mode=BatchMode.SCHEMA_QUESTION_GRAPH,
            include_schema=True,
            query_max_length=None,
            sql_max_length=None,
            property_max_length=704,
            node_attribute_max_length=None,
            condition_node_attribute_max_length=None,
            constructor_parameters=(
                *_GRAPH_PARAMETERS,
                "operator_embedding_dim",
            ),
        ),
        "plain": ModelSpec(
            name="plain",
            model_class_path="src.model.plain:Plain",
            graph_mode=GraphMode.NONE,
            batch_mode=BatchMode.QUERY_SQL,
            include_schema=True,
            query_max_length=None,
            sql_max_length=None,
            property_max_length=None,
            node_attribute_max_length=None,
            condition_node_attribute_max_length=None,
            constructor_parameters=_COMMON_PARAMETERS,
        ),
        "encode": ModelSpec(
            name="encode",
            model_class_path="src.model.encode:Encode",
            graph_mode=GraphMode.NONE,
            batch_mode=BatchMode.QUERY_SQL,
            include_schema=False,
            query_max_length=512,
            sql_max_length=512,
            property_max_length=None,
            node_attribute_max_length=None,
            condition_node_attribute_max_length=None,
            constructor_parameters=_COMMON_PARAMETERS,
        ),
    }
)


def get_model_spec(model_name: str) -> ModelSpec:
    """Return the canonical contract for ``model_name``."""

    try:
        return MODEL_SPECS[model_name]
    except KeyError as exc:
        supported = ", ".join(MODEL_SPECS)
        raise ValueError(
            f"[error] Unknown model name: {model_name}. Supported models: {supported}"
        ) from exc


def build_model(model_name: str, **model_options: Any) -> Any:
    """Build a model with only the parameters declared by its specification."""

    spec = get_model_spec(model_name)
    model_class = spec.load_model_class()
    constructor_options = {
        parameter: model_options[parameter]
        for parameter in spec.constructor_parameters
        if parameter in model_options
    }
    return model_class(**constructor_options)
