import hashlib
import json
import os
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.analyzer import LogicalAnalyzer, LogicalPlanGenerationError
from src.contracts import get_model_spec
from src.dataset import PlanFeaturizer, TripleStreamBatchCollator
from src.meta import DBMetaAgent
from src.dataset.hierarchy import build_hierarchy, make_hierarchical_data
from src.model import ContextGuidedEncoder, TripleFusionLightningModule, Sanvast
from src.utils import find_project_root
from torch_geometric.data import Batch

PROJECT_PATH = find_project_root(Path(__file__).resolve())
SUPPORTED_METHODS = frozenset({"lope", "hero"})
_IMMUTABLE_REVISION = re.compile(r"^[0-9a-fA-F]{40}$")


def _canonical_files_sha256(files: list[Path], *, root: Path) -> str:
    """Hash file names, sizes, and contents without using mutable metadata."""

    hasher = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        relative_path = path.relative_to(root).as_posix()
        hasher.update(relative_path.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(path.stat().st_size).encode("ascii"))
        hasher.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        hasher.update(b"\0")
    return hasher.hexdigest()


def _embedding_artifact_sha256(path: Path) -> tuple[str, int]:
    """Fingerprint a local encoder and tokenizer by their actual file contents."""

    resolved_path = path.resolve()
    if resolved_path.is_file():
        files = [resolved_path]
        root = resolved_path.parent
    else:
        files = [item for item in resolved_path.rglob("*") if item.is_file()]
        root = resolved_path
    if not files:
        raise RuntimeError(f"embedding model has no files to fingerprint: {resolved_path}")
    return _canonical_files_sha256(files, root=root), len(files)


def _hf_snapshot_revision(path: Path) -> str | None:
    """Extract an immutable Hugging Face commit from a resolved snapshot path."""

    parts = path.resolve().parts
    for index, part in enumerate(parts[:-1]):
        if part != "snapshots":
            continue
        revision = parts[index + 1]
        if _IMMUTABLE_REVISION.fullmatch(revision):
            return revision.lower()
    return None


def _immutable_revision(revision: object) -> str | None:
    if isinstance(revision, str) and _IMMUTABLE_REVISION.fullmatch(revision):
        return revision.lower()
    return None


def _loaded_commit_hash(value: object) -> str | None:
    return _immutable_revision(getattr(value, "_commit_hash", None))


def _embedding_identity(
    embedding_model_name: str,
    model: object,
) -> dict[str, object]:
    """Identify the frozen encoder/tokenizer loaded by Hero.

    A Hugging Face snapshot commit is already a content-addressed identity.
    Ordinary local directories are hashed directly so replacing files under
    the same path changes the run signature.
    """

    candidate_path = Path(embedding_model_name).expanduser()
    resolved_path = candidate_path.resolve() if candidate_path.exists() else None
    embedding_model = getattr(model, "embedding_model", None)
    embedding_config = getattr(embedding_model, "config", None)
    tokenizer = getattr(model, "embedding_tokenizer", None)
    tokenizer_kwargs = getattr(tokenizer, "init_kwargs", None)
    model_revision = _loaded_commit_hash(embedding_config)
    tokenizer_revision = (
        _immutable_revision(tokenizer_kwargs.get("_commit_hash"))
        if isinstance(tokenizer_kwargs, dict)
        else None
    )

    path_revision = _hf_snapshot_revision(resolved_path) if resolved_path else None
    if path_revision is not None:
        loaded_revisions = {
            revision for revision in (model_revision, tokenizer_revision) if revision is not None
        }
        if any(revision != path_revision for revision in loaded_revisions):
            raise RuntimeError(
                "loaded embedding revision does not match the configured snapshot path"
            )
        return {
            "id_or_path": embedding_model_name,
            "resolved_path": str(resolved_path),
            "revision": path_revision,
            "sha256": None,
            "artifact_file_count": None,
        }

    if resolved_path is not None:
        digest, file_count = _embedding_artifact_sha256(resolved_path)
        return {
            "id_or_path": embedding_model_name,
            "resolved_path": str(resolved_path),
            "revision": None,
            "sha256": digest,
            "artifact_file_count": file_count,
        }

    if model_revision is None or tokenizer_revision is None:
        raise RuntimeError(
            "remote embedding model identity is not immutable; configure a local model "
            "snapshot or ensure both model and tokenizer expose the same commit hash"
        )
    if model_revision != tokenizer_revision:
        raise RuntimeError("embedding model and tokenizer resolved to different revisions")
    return {
        "id_or_path": embedding_model_name,
        "resolved_path": None,
        "revision": model_revision,
        "sha256": None,
        "artifact_file_count": None,
    }


def _service_source_sha256() -> str:
    """Fingerprint the local Python implementation that produces Hero scores."""

    files: list[Path] = [
        PROJECT_PATH / "app" / "config.py",
        PROJECT_PATH / "app" / "main.py",
        Path(__file__).resolve(),
    ]
    for directory_name in (
        "analyzer",
        "contracts",
        "dataset",
        "meta",
        "model",
        "utils",
    ):
        files.extend((PROJECT_PATH / "src" / directory_name).rglob("*.py"))
    files = [path.resolve() for path in files if path.is_file()]
    return _canonical_files_sha256(files, root=PROJECT_PATH.resolve())


def _checkpoint_path(method_name: str, embedding_model_name: str) -> Path:
    embedding_model_abbr = embedding_model_name.rstrip("/").split("/")[-1]
    # HeroSQL is trained on the augmented split; the LoPE service checkpoint on `all`.
    training_dataset = os.getenv(
        "HERO_CHECKPOINT_DATASET",
        "aug" if method_name == "hero" else "all",
    )
    checkpoint_path = (
        PROJECT_PATH
        / f"checkpoints/{method_name}/{training_dataset}_{embedding_model_abbr}_2025.ckpt"
    ).resolve()
    assert checkpoint_path.is_file(), (
        f"[error] No checkpoint found for {method_name} on {checkpoint_path}."
    )
    return checkpoint_path


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _calcite_identity(calcite_client: object) -> dict[str, object]:
    """Capture the exact sqlplan artifact observed during Hero startup."""

    result = calcite_client.fetch_metadata()
    identity = result.to_dict()
    if identity.get("status") == "available":
        metadata = identity.get("metadata")
        if not isinstance(metadata, dict):
            raise RuntimeError("available Calcite identity has no metadata object")
        canonical = json.dumps(
            metadata,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        identity["metadata_sha256"] = hashlib.sha256(canonical).hexdigest()
    return identity


def load_checkpoint(
    method_name: str,
    embedding_model_name: str,
    *,
    checkpoint_path: Path | None = None,
):
    checkpoint_path = checkpoint_path or _checkpoint_path(method_name, embedding_model_name)

    # load state dict
    lightning_module = TripleFusionLightningModule.load_from_checkpoint(
        str(checkpoint_path),
        embedding_model_name=embedding_model_name,
    )
    model = lightning_module.model
    if method_name == "lope":
        # Sanvast reuses the LoPE weights and also returns post-hoc node scores.
        model.__class__ = Sanvast
    return model

class SemanticChecker:
    def __init__(
        self, 
        method_name: str | None = None,
        embedding_model_name: str | None = None,
    ):
        method_name = method_name or os.getenv("HERO_METHOD_NAME", "lope")
        embedding_model_name = embedding_model_name or os.getenv(
            "HERO_EMBEDDING_MODEL_NAME",
            "/data/google/embeddinggemma-300m",
        )
        if method_name not in SUPPORTED_METHODS:
            raise ValueError(
                f"SemanticChecker supports {sorted(SUPPORTED_METHODS)}, got {method_name!r}"
            )
        self.method_name = method_name
        self.embedding_model_id_or_path = embedding_model_name
        self.checkpoint_path = _checkpoint_path(method_name, embedding_model_name)
        self.checkpoint_sha256 = _file_sha256(self.checkpoint_path)

        self.model = load_checkpoint(
            method_name,
            embedding_model_name,
            checkpoint_path=self.checkpoint_path,
        )
        self.model.eval()
        self.embedding_model_identity = _embedding_identity(embedding_model_name, self.model)
        self.runtime_model_class = f"{type(self.model).__module__}.{type(self.model).__qualname__}"
        self.service_source_sha256 = _service_source_sha256()

        self.analyzer = LogicalAnalyzer()
        self.calcite_identity = _calcite_identity(self.analyzer.calcite_client)
        self.meta_agent = DBMetaAgent()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if method_name == "hero":
            # Context-guided embeddings are computed online; the schema KV
            # cache is reused across requests on the same database.
            self.encoder = ContextGuidedEncoder(embedding_model_name, device=self.device)
            self.model.to(self.device)
            return
        model_spec = get_model_spec(method_name)
        tokenizer = getattr(self.model, "embedding_tokenizer", None)
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(embedding_model_name)
        self.plan_featurizer = PlanFeaturizer(tokenizer, model_spec)
        self.batch_collator = TripleStreamBatchCollator(tokenizer, model_spec)

    def identity_metadata(self) -> dict[str, object]:
        """Describe the exact verifier weights loaded by this process."""

        return {
            "metadata_version": 3,
            "service": "hero",
            "method_name": self.method_name,
            "runtime_model_class": self.runtime_model_class,
            "service_source_sha256": self.service_source_sha256,
            "embedding_model": dict(self.embedding_model_identity),
            "checkpoint": {
                "path": str(self.checkpoint_path),
                "sha256": self.checkpoint_sha256,
            },
            "calcite": {
                **self.calcite_identity,
                "metadata": dict(self.calcite_identity.get("metadata", {})),
            },
        }

    def __call__(self, db_name: str, question: str, sql: str):
        sql = sql.strip().rstrip(';')   # remove trailing semicolon
        db_path = os.path.join(PROJECT_PATH, f'data/bird/dev/dev_databases/{db_name}/{db_name}.sqlite')

        # fetch necessary info
        schema = self.meta_agent.get_schema(db_path, tight_format=True)
        graph = self.analyzer.get_query_plan(db_path, sql)
        if graph is None:
            return self._skipped_plan_result()

        try:
            logical_plan = self.analyzer.calcite_client.sql_to_logical_plan(
                db_path,
                graph.sql,
            )
        except LogicalPlanGenerationError:
            return self._skipped_plan_result()

        if self.method_name == "hero":
            prob, nodes_probs = self._score_hero(schema, question, sql, graph)
            return self._verified_result(graph, logical_plan, prob, nodes_probs)

        # encode inputs
        graph_enc = self.plan_featurizer(graph)
        batch_data = [{
            "schema_text": schema,
            "question_text": question,
            "sql_text": sql,
            "graph": graph_enc,
            "label": 0, # dummy label, not used in inference
        }]
        batch_inputs = self.batch_collator(batch_data)
        batch_inputs.pop("labels")
        batch_inputs = {k: v.to('cuda') for k, v in batch_inputs.items()}

        with torch.no_grad():
            result = self.model(**batch_inputs)
        probs = result['probs']
        prob = probs[0].item()

        nodes_probs = result['nodes_probs']
        return self._verified_result(graph, logical_plan, prob, nodes_probs.tolist())

    def _score_hero(self, schema: str, question: str, sql: str, graph):
        structure = build_hierarchy(graph)
        encoded = self.encoder.encode(schema, question, graph.sql, structure.node_texts)
        data = make_hierarchical_data(
            {
                "ast_edge_index": structure.ast_edge_index,
                "ast_lp_index": structure.ast_lp_index,
                "root_mask": structure.root_mask,
                "lp_edge_index": structure.lp_edge_index,
                "num_lp_nodes": structure.num_lp_nodes,
            },
            question=encoded["question"],
            sql=encoded["sql"],
            nodes=encoded["nodes"],
        )
        batch = Batch.from_data_list([data]).to(self.device)
        query_probs, node_probs = self.model.score_nodes(batch)
        return query_probs[0].item(), node_probs.tolist()

    @staticmethod
    def _verified_result(graph, logical_plan, prob: float, nodes_probs: list[float]):
        nodes_properties = [
            f"{graph.types[idx]}({graph.properties[idx]})"
            for idx in range(len(nodes_probs))
        ]
        return {
            "score": prob,
            "logical_plan": logical_plan,
            "node_scores": nodes_probs,
            "node_properties": nodes_properties,
            "status": "verified",
            "verified": True,
        }

    @staticmethod
    def _skipped_plan_result():
        """Preserve the legacy optimistic score while exposing that no check ran."""
        return {
            "score": 1.0,
            "logical_plan": "",
            "node_scores": [],
            "node_properties": [],
            "status": "skipped_logical_plan_generation",
            "verified": False,
        }

if __name__ == "__main__":
    from src.utils.utils import seed_everything
    seed_everything(2025)

    sc = SemanticChecker()

    # case 0 (correct sql)
    result = sc(
        db_name="california_schools",
        question="What is the highest eligible free rate for K-12 students in the schools in Alameda County?",
        sql="SELECT MAX(`Free Meal Count (K-12)` / `Enrollment (K-12)`) AS HighestEligibleFreeRate FROM frpm WHERE `County Name` = 'Alameda';"
    )
    print(result) 
    exit(0)

    # case 1 (correct sql)
    result = sc(
        db_name="california_schools",
        question="What is the highest eligible free rate for K-12 students in the schools in Alameda County?",
        sql="SELECT `Free Meal Count (K-12)` / `Enrollment (K-12)` FROM frpm WHERE `County Name` = 'Alameda' ORDER BY (CAST(`Free Meal Count (K-12)` AS REAL) / `Enrollment (K-12)`) DESC LIMIT 1"
    )
    print(result) 

    # case 2 (wrong sql)
    result = sc(
        db_name="california_schools",
        question="What is the highest eligible free rate for K-12 students in the schools in Alameda County?",
        sql="SELECT `Enrollment (K-12)` FROM frpm WHERE `County Name` = 'Alameda' ORDER BY (CAST(`Free Meal Count (K-12)` AS REAL) / `Enrollment (K-12)`)"
    )
    print(result) 

    # case 3 (correct sql)
    result = sc(
        db_name="california_schools",
        question="Please list the lowest three eligible free rates for students aged 5-17 in continuation schools.",
        sql="SELECT `Free Meal Count (Ages 5-17)` / `Enrollment (Ages 5-17)` FROM frpm WHERE `Educational Option Type` = 'Continuation School' AND `Free Meal Count (Ages 5-17)` / `Enrollment (Ages 5-17)` IS NOT NULL ORDER BY `Free Meal Count (Ages 5-17)` / `Enrollment (Ages 5-17)` ASC LIMIT 3",
    )
    print(result) 

    # case 4 (wrong sql)
    result = sc(
        db_name="california_schools",
        question="Please list the lowest three eligible free rates for students aged 5-17 in continuation schools.",
        sql="SELECT `Free Meal Count (Ages 5-17)`, `Enrollment (Ages 5-17)` FROM frpm WHERE `Educational Option Type` = 'Continuation School' AND `Free Meal Count (Ages 5-17)` / `Enrollment (Ages 5-17)` IS NOT NULL ORDER BY `Free Meal Count (Ages 5-17)` / `Enrollment (Ages 5-17)` ASC LIMIT 3",
    )
    print(result) 
