"""SQL dialect shared by SQL rewriting code and the Calcite plan service.

The plan service parses SQL with Calcite's MySQL lexical policy, in which
backticks quote identifiers and double quotes delimit string literals.
SQLGlot's SQLite generator quotes identifiers with double quotes, so SQL that
is regenerated from an AST is emitted with backtick identifiers instead.  The
result is still valid SQLite.
"""

from sqlglot import exp, parse_one
from sqlglot.dialects.sqlite import SQLite


class SQLiteBacktick(SQLite):
    """SQLite dialect whose generator quotes identifiers with backticks."""

    class Tokenizer(SQLite.Tokenizer):
        IDENTIFIERS = ["`", '"', ("[", "]")]


def parse_sql(sql: str) -> exp.Expression:
    return parse_one(sql, dialect=SQLiteBacktick)


def render_sql(expression: exp.Expression) -> str:
    return expression.sql(dialect=SQLiteBacktick)
