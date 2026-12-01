"""AST-level transformation rules for semantic negative-sample augmentation.

Each call to :meth:`ASTMutator.mutate` applies exactly one transformation from
the rule set of the paper (Appendix "AST-Level Transformation Rules") to one
AST node of a valid SQL query:

* ``operator_inversion``: comparison operators are inverted (``>`` -> ``<=``,
  ``=`` -> ``!=``, ...) and logical connectors are swapped (``AND`` <-> ``OR``)
  inside selection conditions (``WHERE``/``HAVING``).
* ``identifier_substitution``: a column is replaced by another column of the
  same table, or a table is replaced by another table of the same database that
  provides every column referenced through it.
* ``constant_replacement``: a constant compared with a column is replaced by a
  different value of that column sampled from the database.
* ``aggregation_mutation``: an aggregate function is replaced by another one
  (``AVG``/``SUM``/``MAX``/``MIN``/``COUNT``).

The mutator only produces candidates.  Whether a candidate is a semantic
negative is decided by executing it (see ``preprocess/aug_train.py``).
"""

from __future__ import annotations

import logging
import random
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Callable, Sequence

from sqlglot import exp

from src.utils.sql_dialect import parse_sql, render_sql


logger = logging.getLogger(__name__)

RULES = (
    "operator_inversion",
    "identifier_substitution",
    "constant_replacement",
    "aggregation_mutation",
)

OPPOSITE_COMPARISONS: dict[type[exp.Expression], type[exp.Expression]] = {
    exp.GT: exp.LTE,
    exp.LT: exp.GTE,
    exp.GTE: exp.LT,
    exp.LTE: exp.GT,
    exp.EQ: exp.NEQ,
    exp.NEQ: exp.EQ,
}
LOGICAL_CONNECTORS: dict[type[exp.Expression], type[exp.Expression]] = {
    exp.And: exp.Or,
    exp.Or: exp.And,
}
AGGREGATE_FUNCTIONS: tuple[type[exp.Expression], ...] = (
    exp.Avg,
    exp.Sum,
    exp.Max,
    exp.Min,
    exp.Count,
)
CONSTANT_PREDICATES = (*OPPOSITE_COMPARISONS, exp.Like, exp.In, exp.Between)


@dataclass(frozen=True)
class Mutation:
    sql: str
    rule: str
    original_fragment: str
    mutated_fragment: str


class DatabaseSchema:
    """Table/column catalogue of one SQLite database, keyed case-insensitively."""

    def __init__(self, tables: dict[str, Sequence[str]]):
        self.tables = {name.lower(): (name, list(columns)) for name, columns in tables.items()}

    @classmethod
    def from_sqlite(cls, db_path: str) -> "DatabaseSchema":
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            table_names = [
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            ]
            tables = {
                name: [row[1] for row in connection.execute(f"PRAGMA table_info(`{name}`)")]
                for name in table_names
            }
        finally:
            connection.close()
        return cls(tables)

    def table_name(self, name: str) -> str | None:
        entry = self.tables.get(name.lower())
        return entry[0] if entry else None

    def columns(self, table: str) -> list[str]:
        entry = self.tables.get(table.lower())
        return entry[1] if entry else []

    def has_column(self, table: str, column: str) -> bool:
        return column.lower() in {name.lower() for name in self.columns(table)}

    def table_names(self) -> list[str]:
        return [name for name, _ in self.tables.values()]


class DatabaseValueSampler:
    """Fetches distinct column values used by the constant-replacement rule."""

    def __init__(self, db_path: str, max_values: int = 64, timeout_seconds: float = 5.0):
        self.db_path = db_path
        self.max_values = max_values
        self.timeout_seconds = timeout_seconds
        self._cache: dict[tuple[str, str], list] = {}
        self._lock = threading.Lock()

    def __call__(self, table: str, column: str) -> list:
        key = (table.lower(), column.lower())
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        values = self._fetch(table, column)
        with self._lock:
            self._cache[key] = values
        return values

    def _fetch(self, table: str, column: str) -> list:
        connection = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        deadline = time.monotonic() + self.timeout_seconds
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        try:
            rows = connection.execute(
                f"SELECT DISTINCT `{column}` FROM `{table}` WHERE `{column}` IS NOT NULL "
                f"LIMIT {int(self.max_values)}"
            ).fetchall()
        except sqlite3.Error as error:
            logger.debug("Value sampling failed for %s.%s: %s", table, column, error)
            return []
        finally:
            connection.close()
        return [row[0] for row in rows if isinstance(row[0], (int, float, str))]


def _in_selection_condition(node: exp.Expression) -> bool:
    """True for nodes inside WHERE/HAVING, excluding nested JOIN ... ON clauses."""
    ancestor = node.find_ancestor(exp.Where, exp.Having, exp.Join)
    return isinstance(ancestor, (exp.Where, exp.Having))


def _alias_map(ast: exp.Expression, schema: DatabaseSchema) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for table in ast.find_all(exp.Table):
        real_name = schema.table_name(table.name)
        if real_name is None:
            continue
        mapping[table.name.lower()] = real_name
        if table.alias:
            mapping[table.alias.lower()] = real_name
    return mapping


def _resolve_column_table(
    column: exp.Column,
    aliases: dict[str, str],
    schema: DatabaseSchema,
) -> str | None:
    if column.table:
        return aliases.get(column.table.lower())
    owners = {table for table in aliases.values() if schema.has_column(table, column.name)}
    return owners.pop() if len(owners) == 1 else None


def _identifier(name: str) -> exp.Identifier:
    return exp.to_identifier(name, quoted=not name.isidentifier())


def _literal_from_value(value, like_template: str | None = None) -> exp.Literal:
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, (int, float)) and like_template is None:
        return exp.Literal.number(value)
    text = str(value)
    if like_template is not None:
        prefix = "%" if like_template.startswith("%") else ""
        suffix = "%" if like_template.endswith("%") else ""
        text = f"{prefix}{text}{suffix}"
    return exp.Literal.string(text)


def _literal_python_value(literal: exp.Literal):
    if literal.is_string:
        return literal.this
    try:
        number = float(literal.this)
    except ValueError:
        return literal.this
    return int(number) if number.is_integer() else number


class ASTMutator:
    """Applies one schema-aware AST transformation to a SQL query."""

    def __init__(
        self,
        schema: DatabaseSchema,
        value_sampler: Callable[[str, str], list] | None = None,
        rules: Sequence[str] = RULES,
    ):
        unknown = set(rules) - set(RULES)
        if unknown:
            raise ValueError(f"Unknown augmentation rules: {sorted(unknown)}")
        self.schema = schema
        self.value_sampler = value_sampler
        self.rules = tuple(rules)

    def applicable_rules(self, sql: str) -> list[str]:
        try:
            ast = parse_sql(sql)
        except Exception:
            return []
        if ast is None:
            return []
        sites = self._collect_sites(ast)
        return [name for name in self.rules if sites[name]]

    def mutate(self, sql: str, rng: random.Random, rule: str | None = None) -> Mutation | None:
        """Return one mutated query, or ``None`` when no rule is applicable.

        A rule is drawn uniformly from the applicable rules (or fixed by
        ``rule``), then one AST node is drawn uniformly from its sites.
        """
        try:
            ast = parse_sql(sql)
        except Exception as error:  # SQLGlot raises several parser error types.
            logger.debug("SQL parse failed: %s", error)
            return None
        if ast is None:
            return None

        sites = self._collect_sites(ast)
        available = [name for name in self.rules if sites[name] and (rule is None or name == rule)]
        rng.shuffle(available)
        original_sql = self._safe_render(ast)
        for rule_name in available:
            candidates = list(sites[rule_name])
            rng.shuffle(candidates)
            for node in candidates:
                mutation = self._apply(rule_name, ast, node, rng)
                if mutation is None:
                    continue
                if original_sql is not None and mutation.sql.strip() == original_sql.strip():
                    continue
                return mutation
        return None

    # ------------------------------------------------------------------
    # Site collection
    # ------------------------------------------------------------------

    def _collect_sites(self, ast: exp.Expression) -> dict[str, list[exp.Expression]]:
        aliases = _alias_map(ast, self.schema)
        sites: dict[str, list[exp.Expression]] = {name: [] for name in RULES}

        for node in ast.find_all(*OPPOSITE_COMPARISONS, *LOGICAL_CONNECTORS):
            if _in_selection_condition(node):
                sites["operator_inversion"].append(node)

        for column in ast.find_all(exp.Column):
            if isinstance(column.this, exp.Star) or column.find_ancestor(exp.Join):
                continue
            table = _resolve_column_table(column, aliases, self.schema)
            if table and len(self.schema.columns(table)) > 1:
                sites["identifier_substitution"].append(column)
        for table in ast.find_all(exp.Table):
            if self.schema.table_name(table.name) and self._substitute_tables(ast, table, aliases):
                sites["identifier_substitution"].append(table)

        if self.value_sampler is not None:
            for literal in ast.find_all(exp.Literal):
                if not _in_selection_condition(literal):
                    continue
                if self._compared_column(literal, aliases) is not None:
                    sites["constant_replacement"].append(literal)

        for aggregate in ast.find_all(*AGGREGATE_FUNCTIONS):
            if not isinstance(aggregate.this, exp.Star):
                sites["aggregation_mutation"].append(aggregate)
        return sites

    def _compared_column(
        self,
        literal: exp.Literal,
        aliases: dict[str, str],
    ) -> tuple[str, str] | None:
        predicate = literal.parent
        while isinstance(predicate, (exp.Paren, exp.Neg, exp.Cast)):
            predicate = predicate.parent
        if not isinstance(predicate, CONSTANT_PREDICATES):
            return None
        column = predicate.this
        if not isinstance(column, exp.Column) or column is literal:
            return None
        table = _resolve_column_table(column, aliases, self.schema)
        if table is None:
            return None
        return table, column.name

    def _substitute_tables(
        self,
        ast: exp.Expression,
        table: exp.Table,
        aliases: dict[str, str],
    ) -> list[str]:
        """Tables that can replace ``table`` while keeping its referenced columns."""
        real_name = self.schema.table_name(table.name)
        references = {table.name.lower()}
        if table.alias:
            references.add(table.alias.lower())
        used_columns = set()
        for column in ast.find_all(exp.Column):
            if column.table and column.table.lower() in references:
                used_columns.add(column.name)
            elif not column.table and _resolve_column_table(column, aliases, self.schema) == real_name:
                used_columns.add(column.name)
        query_tables = {name.lower() for name in aliases.values()}
        return [
            candidate
            for candidate in self.schema.table_names()
            if candidate.lower() not in query_tables
            and all(self.schema.has_column(candidate, column) for column in used_columns)
        ]

    # ------------------------------------------------------------------
    # Rule application (on a copy of the AST)
    # ------------------------------------------------------------------

    def _apply(
        self,
        rule: str,
        ast: exp.Expression,
        node: exp.Expression,
        rng: random.Random,
    ) -> Mutation | None:
        aliases = _alias_map(ast, self.schema)
        replacement = None
        if rule == "operator_inversion":
            replacement = self._invert_operator(node)
        elif rule == "identifier_substitution":
            replacement = self._substitute_identifier(ast, node, aliases, rng)
        elif rule == "constant_replacement":
            replacement = self._replace_constant(node, aliases, rng)
        elif rule == "aggregation_mutation":
            replacement = self._mutate_aggregate(node, rng)
        if replacement is None:
            return None

        original_fragment = self._safe_render(node)
        mutated_fragment = self._safe_render(replacement)
        mutated_ast = self._replace_node(ast, node, replacement)
        mutated_sql = self._safe_render(mutated_ast)
        if mutated_sql is None or original_fragment is None or mutated_fragment is None:
            return None
        return Mutation(
            sql=mutated_sql,
            rule=rule,
            original_fragment=original_fragment,
            mutated_fragment=mutated_fragment,
        )

    @staticmethod
    def _replace_node(
        ast: exp.Expression,
        node: exp.Expression,
        replacement: exp.Expression,
    ) -> exp.Expression:
        return _replace_in_copy(ast, node, replacement)

    @staticmethod
    def _invert_operator(node: exp.Expression) -> exp.Expression | None:
        opposite = OPPOSITE_COMPARISONS.get(type(node)) or LOGICAL_CONNECTORS.get(type(node))
        if opposite is None:
            return None
        inverted = opposite(this=node.this.copy(), expression=node.expression.copy())
        if isinstance(node, exp.Connector) and isinstance(node.parent, (exp.Connector, exp.Not)):
            # Preserve the original grouping, e.g. (a OR b) AND c.
            return exp.Paren(this=inverted)
        return inverted

    def _substitute_identifier(
        self,
        ast: exp.Expression,
        node: exp.Expression,
        aliases: dict[str, str],
        rng: random.Random,
    ) -> exp.Expression | None:
        if isinstance(node, exp.Column):
            table = _resolve_column_table(node, aliases, self.schema)
            if table is None:
                return None
            choices = [name for name in self.schema.columns(table) if name.lower() != node.name.lower()]
            if not choices:
                return None
            replacement = node.copy()
            replacement.set("this", _identifier(rng.choice(choices)))
            return replacement
        if isinstance(node, exp.Table):
            choices = self._substitute_tables(ast, node, aliases)
            if not choices:
                return None
            replacement = node.copy()
            replacement.set("this", _identifier(rng.choice(choices)))
            if not node.alias:
                # Keep column qualifiers that use the original table name valid.
                replacement.set("alias", exp.TableAlias(this=_identifier(node.name)))
            return replacement
        return None

    def _replace_constant(
        self,
        literal: exp.Expression,
        aliases: dict[str, str],
        rng: random.Random,
    ) -> exp.Expression | None:
        if not isinstance(literal, exp.Literal) or self.value_sampler is None:
            return None
        target = self._compared_column(literal, aliases)
        if target is None:
            return None
        current = _literal_python_value(literal)
        like_template = None
        if isinstance(literal.parent, exp.Like) and literal.is_string:
            like_template = literal.this
            current = literal.this.strip("%")
        values = [
            value
            for value in self.value_sampler(*target)
            if str(value).strip() and str(value) != str(current)
        ]
        if not values:
            return None
        return _literal_from_value(rng.choice(values), like_template)

    @staticmethod
    def _mutate_aggregate(node: exp.Expression, rng: random.Random) -> exp.Expression | None:
        choices = [function for function in AGGREGATE_FUNCTIONS if not isinstance(node, function)]
        if not choices:
            return None
        return rng.choice(choices)(this=node.this.copy())

    @staticmethod
    def _safe_render(node: exp.Expression) -> str | None:
        try:
            return render_sql(node)
        except Exception as error:
            logger.debug("SQL generation failed: %s", error)
            return None


def _replace_in_copy(
    ast: exp.Expression,
    node: exp.Expression,
    replacement: exp.Expression,
) -> exp.Expression:
    """Copy ``ast`` and replace the node at the same tree position as ``node``."""
    path = []
    current = node
    while current is not ast:
        parent = current.parent
        if parent is None:
            raise ValueError("node is not part of the AST")
        path.append((current.arg_key, current.index))
        current = parent
    copied = ast.copy()
    target = copied
    for arg_key, index in reversed(path):
        value = target.args[arg_key]
        target = value[index] if isinstance(value, list) else value
    if target is copied:
        return replacement.copy()
    target.replace(replacement.copy())
    return copied
