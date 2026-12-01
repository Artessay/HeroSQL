"""Context-guided property embedding with a reusable schema KV cache.

Every text ``x`` of a sample (the question, the SQL query and the attribute of
every logical-plan / AST node) is embedded as ``g([CONTEXT; x])``:

* the question uses the database schema as context;
* the SQL query and every node use the schema followed by the full SQL query.

The schema of a database is identical for all of its samples, so its key/value
states are computed once and kept in an LRU cache (KV cache-based schema
encoding).  For one sample, the question, the SQL query and all node texts are
then packed into a single sequence that attends to the cached schema states.  A
custom attention mask lets every segment see only its own context and itself,
and position ids restart after the context of each segment.  For causal
encoders (e.g. Qwen3-Embedding) this is exactly equivalent to encoding every
``[CONTEXT; x]`` separately.  For bidirectional encoders (e.g. EmbeddingGemma)
the cached context tokens are contextualized without seeing ``x``, while ``x``
attends to the full context.

Embeddings are pooled with the native strategy of the embedding model
(last token for Qwen3-Embedding, mean pooling for EmbeddingGemma) over the
tokens of ``x`` only.
"""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import torch
from transformers import AutoModel, AutoTokenizer
from transformers.cache_utils import DynamicCache


logger = logging.getLogger(__name__)

SCHEMA_TEMPLATE = "Schema: {}\n"
QUESTION_TEMPLATE = "Question: {}"
SQL_TEMPLATE = "SQL Query: {}\n"


def detect_pooling(model_name_or_path: str) -> str:
    """Return ``"last"`` or ``"mean"`` from a sentence-transformers pooling config."""
    config_path = Path(model_name_or_path).expanduser() / "1_Pooling" / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text())
        if config.get("pooling_mode_mean_tokens"):
            return "mean"
        if config.get("pooling_mode_lasttoken"):
            return "last"
    return "last"


@dataclass
class _Segment:
    token_ids: list[int]
    start_position: int
    base_visible: torch.Tensor  # bool [num_base_keys]
    visible_segments: tuple[int, ...] = ()
    pool_segments: tuple[int, ...] = ()  # extra segments included in mean pooling
    offset: int = 0
    positions: list[int] = field(default_factory=list)


@dataclass
class _SchemaEntry:
    key_values: list[tuple[torch.Tensor, torch.Tensor]]
    length: int


class ContextGuidedEncoder:
    """Frozen embedding model that encodes texts conditioned on a cached context."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        pooling: str | None = None,
        schema_cache_size: int = 8,
        max_schema_tokens: int = 4096,
        max_question_tokens: int = 512,
        max_sql_tokens: int = 512,
        max_node_tokens: int = 256,
        max_chunk_tokens: int = 4096,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dtype is None:
            dtype = "auto" if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            dtype=dtype,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        config = self.model.config
        self.hidden_size = config.hidden_size
        self.layer_types = sorted(set(getattr(config, "layer_types", None) or ["full_attention"]))
        self.sliding_window = getattr(config, "sliding_window", None)
        self.bidirectional = bool(getattr(config, "use_bidirectional_attention", False))
        self.pooling = pooling or detect_pooling(model_name_or_path)
        if self.pooling not in {"last", "mean"}:
            raise ValueError(f"Unsupported pooling strategy: {self.pooling}")

        self.prefix_ids, self.suffix_ids = self._special_token_frame()
        self.schema_cache_size = schema_cache_size
        self.max_schema_tokens = max_schema_tokens
        self.max_question_tokens = max_question_tokens
        self.max_sql_tokens = max_sql_tokens
        self.max_node_tokens = max_node_tokens
        self.max_chunk_tokens = max_chunk_tokens
        self._schema_cache: OrderedDict[str, _SchemaEntry] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def describe(self) -> dict:
        return {
            "model": getattr(self.model.config, "_name_or_path", None),
            "pooling": self.pooling,
            "bidirectional": self.bidirectional,
            "layer_types": self.layer_types,
            "sliding_window": self.sliding_window,
            "prefix_ids": self.prefix_ids,
            "suffix_ids": self.suffix_ids,
            "max_schema_tokens": self.max_schema_tokens,
            "max_question_tokens": self.max_question_tokens,
            "max_sql_tokens": self.max_sql_tokens,
            "max_node_tokens": self.max_node_tokens,
            "templates": {
                "schema": SCHEMA_TEMPLATE,
                "question": QUESTION_TEMPLATE,
                "sql": SQL_TEMPLATE,
            },
        }

    @torch.no_grad()
    def encode(
        self,
        schema: str,
        question: str,
        sql: str,
        node_texts: Sequence[str],
    ) -> dict[str, torch.Tensor]:
        """Encode one sample; returns float32 CPU tensors.

        ``question``: g([schema; question]), ``sql``: g([schema; SQL]),
        ``nodes``: g([schema; SQL; node]) for every node text.
        """
        schema_entry = self._schema_entry(schema)
        schema_len = schema_entry.length
        all_visible = torch.ones(schema_len, dtype=torch.bool)

        question_ids = self._tokenize(QUESTION_TEMPLATE.format(question), self.max_question_tokens)
        sql_ids = self._tokenize(SQL_TEMPLATE.format(sql), self.max_sql_tokens)

        # Stage 1: question and SQL attend to the cached schema.
        stage_one = [
            _Segment(question_ids + self.suffix_ids, schema_len, all_visible),
            _Segment(sql_ids, schema_len, all_visible),
            _Segment(
                list(self.suffix_ids),
                schema_len + len(sql_ids),
                all_visible,
                visible_segments=(1,),
                pool_segments=(1,),
            ),
        ]
        key_positions = torch.arange(schema_len)
        hidden, stage_one_kv, stage_one_positions = self._forward(
            schema_entry.key_values, key_positions, stage_one
        )
        question_embedding = self._pool(hidden, stage_one, 0)
        sql_embedding = self._pool(hidden, stage_one, 2)

        # Stage 2: every node attends to the schema and the SQL query.
        base_positions = torch.cat([key_positions, stage_one_positions])
        node_visible = torch.zeros(base_positions.numel(), dtype=torch.bool)
        node_visible[:schema_len] = True
        sql_start = schema_len + stage_one[1].offset
        node_visible[sql_start: sql_start + len(sql_ids)] = True
        node_start = schema_len + len(sql_ids)

        node_embeddings = []
        chunk: list[_Segment] = []
        chunk_tokens = 0
        for text in node_texts:
            ids = self._tokenize(text, self.max_node_tokens) + self.suffix_ids
            if chunk and chunk_tokens + len(ids) > self.max_chunk_tokens:
                node_embeddings.extend(self._encode_chunk(stage_one_kv, base_positions, chunk))
                chunk, chunk_tokens = [], 0
            chunk.append(_Segment(ids, node_start, node_visible))
            chunk_tokens += len(ids)
        if chunk:
            node_embeddings.extend(self._encode_chunk(stage_one_kv, base_positions, chunk))

        nodes = (
            torch.stack(node_embeddings)
            if node_embeddings
            else torch.zeros((0, self.hidden_size))
        )
        return {
            "question": question_embedding.float().cpu(),
            "sql": sql_embedding.float().cpu(),
            "nodes": nodes.float().cpu(),
        }

    def clear_cache(self) -> None:
        self._schema_cache.clear()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _special_token_frame(self) -> tuple[list[int], list[int]]:
        """Special tokens the tokenizer adds before/after a text (e.g. BOS/EOS)."""
        probe = "probe text"
        plain = self.tokenizer(probe, add_special_tokens=False)["input_ids"]
        full = self.tokenizer(probe)["input_ids"]
        for start in range(len(full) - len(plain) + 1):
            if full[start: start + len(plain)] == plain:
                return full[:start], full[start + len(plain):]
        return [], []

    def _tokenize(self, text: str, max_tokens: int) -> list[int]:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return ids[:max_tokens]

    def _schema_entry(self, schema: str) -> _SchemaEntry:
        entry = self._schema_cache.get(schema)
        if entry is not None:
            self._schema_cache.move_to_end(schema)
            self.cache_hits += 1
            return entry
        self.cache_misses += 1

        ids = self.prefix_ids + self._tokenize(SCHEMA_TEMPLATE.format(schema), self.max_schema_tokens)
        input_ids = torch.tensor([ids], device=self.device)
        cache = DynamicCache()
        self.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            position_ids=torch.arange(len(ids), device=self.device).unsqueeze(0),
            past_key_values=cache,
            use_cache=True,
        )
        entry = _SchemaEntry(
            key_values=[(layer.keys, layer.values) for layer in cache.layers],
            length=len(ids),
        )
        self._schema_cache[schema] = entry
        while len(self._schema_cache) > self.schema_cache_size:
            self._schema_cache.popitem(last=False)
        return entry

    def _encode_chunk(self, base_kv, base_positions, segments: list[_Segment]) -> list[torch.Tensor]:
        hidden, _, _ = self._forward(base_kv, base_positions, segments)
        return [self._pool(hidden, segments, index) for index in range(len(segments))]

    def _forward(
        self,
        base_kv: list[tuple[torch.Tensor, torch.Tensor]],
        base_positions: torch.Tensor,
        segments: list[_Segment],
    ):
        token_ids: list[int] = []
        positions: list[int] = []
        segment_ids: list[int] = []
        for index, segment in enumerate(segments):
            segment.offset = len(token_ids)
            segment.positions = list(range(segment.start_position, segment.start_position + len(segment.token_ids)))
            token_ids.extend(segment.token_ids)
            positions.extend(segment.positions)
            segment_ids.extend([index] * len(segment.token_ids))

        num_base = base_positions.numel()
        num_query = len(token_ids)
        query_segments = torch.tensor(segment_ids, dtype=torch.long)
        query_positions = torch.tensor(positions, dtype=torch.long)

        # Visibility of cached keys.
        base_mask = torch.stack(
            [segments[segment].base_visible for segment in segment_ids]
        ) if num_query else torch.zeros((0, num_base), dtype=torch.bool)

        # Visibility among the new tokens: own segment plus declared segments.
        same_segment = query_segments[:, None] == query_segments[None, :]
        if not self.bidirectional:
            local_index = torch.arange(num_query)
            same_segment &= local_index[None, :] <= local_index[:, None]
        visible = torch.zeros((len(segments), len(segments)), dtype=torch.bool)
        for index, segment in enumerate(segments):
            for other in segment.visible_segments:
                visible[index, other] = True
        # Declared context segments always precede the segment that sees them.
        cross_segment = visible[query_segments][:, query_segments] & ~same_segment
        new_mask = same_segment | cross_segment

        mask = torch.cat([base_mask, new_mask], dim=1)
        key_positions = torch.cat([base_positions, query_positions])
        masks = {}
        for layer_type in self.layer_types:
            layer_mask = mask
            if layer_type == "sliding_attention" and self.sliding_window:
                distance = query_positions[:, None] - key_positions[None, :]
                if self.bidirectional:
                    layer_mask = layer_mask & (distance.abs() < self.sliding_window)
                else:
                    layer_mask = layer_mask & (distance < self.sliding_window)
            masks[layer_type] = layer_mask[None, None].to(self.device)

        cache = DynamicCache()
        for layer_index, (keys, values) in enumerate(base_kv):
            cache.update(keys, values, layer_index)

        outputs = self.model(
            input_ids=torch.tensor([token_ids], device=self.device),
            position_ids=query_positions.unsqueeze(0).to(self.device),
            attention_mask=masks,
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(num_base, num_base + num_query, device=self.device),
        )
        updated_kv = [(layer.keys, layer.values) for layer in outputs.past_key_values.layers]
        return outputs.last_hidden_state[0], updated_kv, query_positions

    def _pool(self, hidden: torch.Tensor, segments: list[_Segment], index: int) -> torch.Tensor:
        segment = segments[index]
        if self.pooling == "last":
            if segment.token_ids:
                return hidden[segment.offset + len(segment.token_ids) - 1]
            # No EOS token: fall back to the last token of the pooled context.
            previous = segments[segment.pool_segments[-1]]
            return hidden[previous.offset + len(previous.token_ids) - 1]
        rows = [hidden[segment.offset: segment.offset + len(segment.token_ids)]]
        for other in segment.pool_segments:
            source = segments[other]
            rows.append(hidden[source.offset: source.offset + len(source.token_ids)])
        return torch.cat(rows).mean(dim=0)
