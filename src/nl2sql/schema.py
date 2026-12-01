"""SQLite schema rendering for NL2SQL prompts.

The legacy benchmark supplied complete ``CREATE TABLE`` statements and a few
short example rows to the language model.  Keeping that representation here
makes historical runs reproducible without importing the old schema-linker
package.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Sequence


class SQLiteSchemaProvider:
    """Render a SQLite database schema using a read-only connection."""

    def __init__(
        self,
        *,
        sample_rows: int = 5,
        max_insert_length: int = 100,
    ) -> None:
        if sample_rows < 0:
            raise ValueError("sample_rows must be non-negative")
        if max_insert_length < 1:
            raise ValueError("max_insert_length must be positive")
        self.sample_rows = sample_rows
        self.max_insert_length = max_insert_length

    def get_schema(self, database_path: str | Path) -> str:
        path = Path(database_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"SQLite database does not exist: {path}")

        connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        try:
            connection.execute("PRAGMA query_only = ON")
            cursor = connection.cursor()
            table_names = self._fetch_table_names(cursor)
            foreign_keys = self._fetch_foreign_keys(cursor, table_names)
            rendered = []
            for table_name in table_names:
                columns = cursor.execute(
                    f"PRAGMA table_info({self._quote_identifier(table_name)})"
                ).fetchall()
                rendered.append(
                    self._render_table(
                        cursor,
                        table_name,
                        columns,
                        foreign_keys.get(table_name, ()),
                    )
                )
            return "\n".join(rendered)
        finally:
            connection.close()

    @staticmethod
    def _fetch_table_names(cursor: sqlite3.Cursor) -> list[str]:
        rows = cursor.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
        return [str(row[0]) for row in rows]

    def _fetch_foreign_keys(
        self,
        cursor: sqlite3.Cursor,
        table_names: Iterable[str],
    ) -> dict[str, Sequence[tuple]]:
        result: dict[str, Sequence[tuple]] = {}
        for table_name in table_names:
            result[table_name] = cursor.execute(
                f"PRAGMA foreign_key_list({self._quote_identifier(table_name)})"
            ).fetchall()
        return result

    def _render_table(
        self,
        cursor: sqlite3.Cursor,
        table_name: str,
        columns: Sequence[tuple],
        foreign_keys: Sequence[tuple],
    ) -> str:
        quoted_table = self._quote_identifier(table_name)
        definitions: list[str] = []
        column_names: list[str] = []
        for column in columns:
            _, name, column_type, not_null, default, primary_key = column
            column_names.append(str(name))
            definition = f"\t{self._quote_identifier(str(name))}\t{column_type or ''}"
            definition += "\tNOT NULL" if not_null else "\tNULL"
            if default is not None:
                definition += f"\tDEFAULT {default}"
            if primary_key:
                definition += "\tPRIMARY KEY"
            definitions.append(definition)

        for foreign_key in foreign_keys:
            # PRAGMA foreign_key_list: id, seq, table, from, to, ...
            referenced_table = str(foreign_key[2])
            from_column = str(foreign_key[3])
            to_column = str(foreign_key[4])
            definitions.append(
                "\tforeign key "
                f"({self._quote_identifier(from_column)}) references "
                f"{self._quote_identifier(referenced_table)} "
                f"({self._quote_identifier(to_column)})"
            )

        create_statement = (
            f"CREATE TABLE {quoted_table} \n(\n"
            + ",\n".join(definitions)
            + "\n);\n"
        )
        # Preserve the prompt layout used by the historical VanillaLinker:
        # one blank line separates the DDL from optional sample rows.
        return create_statement + "\n" + self._render_sample_rows(
            cursor,
            table_name,
            column_names,
        )

    def _render_sample_rows(
        self,
        cursor: sqlite3.Cursor,
        table_name: str,
        column_names: Sequence[str],
    ) -> str:
        if self.sample_rows == 0 or not column_names:
            return ""
        quoted_columns = ", ".join(self._quote_identifier(name) for name in column_names)
        rows = cursor.execute(
            f"SELECT {quoted_columns} FROM {self._quote_identifier(table_name)} "
            f"LIMIT {self.sample_rows}"
        ).fetchall()
        statements = []
        for row in rows:
            values = ", ".join(self._format_value(value) for value in row)
            statement = (
                f"INSERT INTO {self._quote_identifier(table_name)} "
                f"VALUES ({values});"
            )
            if len(statement) <= self.max_insert_length:
                statements.append(statement)
        return "\n".join(statements) + ("\n" if statements else "")

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        return "`" + identifier.replace("`", "``") + "`"

    @staticmethod
    def _format_value(value: object) -> str:
        if value is None:
            return "NULL"
        if isinstance(value, bytes):
            return "X'" + value.hex() + "'"
        if isinstance(value, str):
            return "'" + value.replace("'", "''") + "'"
        return str(value)


__all__ = ["SQLiteSchemaProvider"]
