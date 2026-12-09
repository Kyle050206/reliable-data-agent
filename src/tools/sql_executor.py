"""Execute a single bounded, read-only DuckDB diagnostic query."""

from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, time
from decimal import Decimal
from math import isfinite
from os import PathLike
from threading import Event, Timer
from typing import Sequence
from uuid import uuid4

import duckdb
from pydantic import JsonValue
from sqlglot import exp, parse
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.scope import Scope, traverse_scope

from src.contracts.schemas import EvidenceRecord, ToolEvidence
from src.semantic.retriever import DIAGNOSTIC_TABLES

MAX_QUERY_ROWS = 200
MAX_PREVIEW_ROWS = 20
_EXTERNAL_FUNCTIONS = frozenset((
    "READ_CSV", "READ_CSV_AUTO", "READ_PARQUET", "PARQUET_SCAN",
    "READ_JSON", "READ_JSON_AUTO", "READ_NDJSON", "GLOB",
))
_ALLOWED_FUNCTIONS = frozenset((
    "ABS", "AND", "AVG", "CAST", "CASE", "CEIL", "COALESCE", "CONCAT", "COUNT",
    "DATE_DIFF", "DATE_TRUNC", "EXTRACT", "FLOOR", "GREATEST", "IF",
    "LEAST", "LENGTH", "LOWER", "MAX", "MEDIAN", "MIN", "NULLIF", "OR", "ROUND",
    "STDDEV", "STDDEV_POP", "STDDEV_SAMP", "SUM", "TIMESTAMP_TRUNC",
    "TRIM", "TRY_CAST", "UPPER", "VARIANCE", "VAR_POP", "VAR_SAMP",
))


class _RejectedQuery(ValueError):
    pass


def _bounded_select(sql: str) -> tuple[str, frozenset[str]]:
    try:
        statements = parse(sql, read="duckdb")
        if len(statements) != 1 or not isinstance(statements[0], exp.Select):
            raise _RejectedQuery("Provide exactly one SELECT statement.")
        query = statements[0]
        for node in query.walk():
            if isinstance(node, (exp.DDL, exp.DML, exp.Command, exp.Into, exp.Lock)):
                raise _RejectedQuery("Only read-only SELECT operations are allowed.")
            if isinstance(node, exp.With) and node.args.get("recursive"):
                raise _RejectedQuery("Recursive CTEs are outside the diagnostic scope.")
            if isinstance(node, exp.Func):
                name = node.name if isinstance(node, exp.Anonymous) else node.sql_name()
                if name.upper() in _EXTERNAL_FUNCTIONS:
                    raise _RejectedQuery(f"External access function {name} is unavailable.")
                if name.upper() not in _ALLOWED_FUNCTIONS:
                    raise _RejectedQuery(f"Function {name} is outside the diagnostic allowlist.")
            if isinstance(node, exp.UDTF):
                raise _RejectedQuery("Table functions are outside the diagnostic scope.")

        # Resolve aliases per scope so only CTE references are exempt from the physical allowlist.
        normalized = normalize_identifiers(query.copy(), dialect="duckdb")
        cte_references = {
            id(reference)
            for scope in traverse_scope(normalized)
            for reference, source in scope.selected_sources.values()
            if isinstance(reference, exp.Table) and isinstance(source, Scope)
        }
        physical_tables = set()
        for table in normalized.find_all(exp.Table):
            if not isinstance(table.this, exp.Identifier):
                raise _RejectedQuery("A source must be a named diagnostic table or scoped CTE.")
            if id(table) in cte_references and not (table.db or table.catalog):
                continue
            if table.catalog or table.db not in ("", "main") or table.name not in DIAGNOSTIC_TABLES:
                raise _RejectedQuery(f"Table {table.sql(dialect='duckdb')} is outside the diagnostic allowlist.")
            physical_tables.add(table.name)
        rendered = query.sql(dialect="duckdb", comments=False)
    except SqlglotError as error:
        raise _RejectedQuery("The statement could not be validated as DuckDB SQL.") from error
    return f"SELECT * FROM ({rendered}) AS diagnostic_result LIMIT {MAX_QUERY_ROWS}", frozenset(physical_tables)


def _check_base_tables(conn: duckdb.DuckDBPyConnection, referenced: frozenset[str]) -> None:
    if not referenced:
        return
    available = {
        row[0].lower()
        for row in conn.execute("""
            SELECT table_name
            FROM information_schema.tables
            WHERE table_catalog = current_database()
              AND table_schema = 'main' AND table_type = 'BASE TABLE'
        """).fetchall()
    }
    if missing := referenced - available:
        raise _RejectedQuery(f"Expected diagnostic base tables: {', '.join(sorted(missing))}.")


def _json_value(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else None
    if isinstance(value, (date, datetime, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        # Decimal money is encoded as text so preview serialization keeps its exact value.
        return str(value)
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return str(value)


class SafeSQLExecutor:
    """Read vetted queries through a fresh diagnostic connection for each call."""

    def __init__(self, db_path: str | PathLike[str], *, timeout_sec: float = 5.0) -> None:
        if not isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("timeout_sec must be finite and positive")
        self.db_path = str(db_path)
        self.timeout_sec = timeout_sec

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(
            self.db_path,
            read_only=True,
            config={"threads": "2", "enable_external_access": "false"},
        )

    def execute(
        self,
        sql: str,
        *,
        bindings: Sequence[object] = (),
        evidence_id: str | None = None,
        step_id: int = 0,
        filters_applied: EvidenceRecord | None = None,
        comparison_window: EvidenceRecord | None = None,
        unit: str = "rows",
    ) -> ToolEvidence:
        """Validate SQL and return a capped preview or a structured error."""
        evidence_fields = {
            "evidence_id": evidence_id or f"sql-{step_id}-{uuid4().hex}",
            "step_id": step_id,
            "tool_name": "safe_sql",
            "parameters": {
                "bindings": [_json_value(binding) for binding in bindings],
                "row_limit": MAX_QUERY_ROWS,
                "preview_limit": MAX_PREVIEW_ROWS,
                "timeout_sec": self.timeout_sec,
            },
            "filters_applied": filters_applied or {},
            "comparison_window": comparison_window or {},
            "unit": unit,
        }
        deadline = Event()
        query = sql
        try:
            query, referenced = _bounded_select(sql)
            with closing(self._connect()) as conn:
                conn.execute("SET enable_external_access = false")

                def interrupt_query() -> None:
                    deadline.set()
                    conn.interrupt()

                timer = Timer(self.timeout_sec, interrupt_query)
                timer.start()
                try:
                    _check_base_tables(conn, referenced)
                    cursor = conn.execute(query, list(bindings))
                    columns = [column[0] for column in cursor.description]
                    rows = cursor.fetchall()
                finally:
                    timer.cancel()
                    timer.join()
        except _RejectedQuery as error:
            return ToolEvidence(
                **evidence_fields,
                sql_query=sql,
                summary_metrics={"error_code": "sql_rejected"},
                execution_status="error",
                error_message=str(error),
            )
        except duckdb.Error as error:
            code = "sql_timeout" if deadline.is_set() else "sql_execution_error"
            message = (
                f"Query exceeded the {self.timeout_sec:g} second execution limit."
                if deadline.is_set() else str(error)
            )
            return ToolEvidence(
                **evidence_fields,
                sql_query=query,
                summary_metrics={"error_code": code},
                execution_status="error",
                error_message=message,
            )
        if deadline.is_set():
            return ToolEvidence(
                **evidence_fields,
                sql_query=query,
                summary_metrics={"error_code": "sql_timeout"},
                execution_status="error",
                error_message=f"Query exceeded the {self.timeout_sec:g} second execution limit.",
            )

        preview = [
            {name: _json_value(value) for name, value in zip(columns, row, strict=True)}
            for row in rows[:MAX_PREVIEW_ROWS]
        ]
        return ToolEvidence(
            **evidence_fields,
            sql_query=query,
            summary_metrics={
                "returned_row_count": len(rows),
                "preview_row_count": len(preview),
                "preview_truncated": int(len(rows) > len(preview)),
                "row_limit_reached": int(len(rows) == MAX_QUERY_ROWS),
            },
            preview_rows=preview,
            execution_status="success",
        )
