"""Check the observed daily partitions before evaluating a business metric."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, time
from os import PathLike
from pathlib import Path
from typing import Any, Iterator, Sequence, TypedDict
from zoneinfo import ZoneInfo

import duckdb
import yaml

from src.contracts.schemas import EvidenceRecord, ToolEvidence

DEFAULT_TABLES = ("fact_orders", "fact_traffic", "fact_ad_spend")
METRICS_PATH = Path(__file__).resolve().parents[2] / "configs" / "metrics.yaml"
BUSINESS_TIME_ZONE = ZoneInfo("Asia/Kuala_Lumpur")
PARTITION_COLUMNS = {"fact_orders": "order_date", "fact_traffic": "date", "fact_ad_spend": "date"}
REQUIRED_FIELDS = {
    "fact_orders": ("order_id", "order_status", "is_test_account"),
    "fact_traffic": ("sessions", "channel_id", "region_id", "category"),
    "fact_ad_spend": ("ad_spend", "channel_id", "region_id"),
}
VALID_ORDER_FIELDS = ("order_amount", "channel_id", "region_id", "paid_date")
# The synthetic generator reports completed refreshes as ready.
SUCCESSFUL_REFRESHES = {"success", "ready"}

DatabaseSource = str | PathLike[str] | duckdb.DuckDBPyConnection


class DQResult(TypedDict):
    """A JSON-compatible quality outcome and its evidence reference."""

    target_date: str
    as_of: str
    dq_passed: bool
    failed_checks: list[EvidenceRecord]
    table_checks: dict[str, EvidenceRecord]
    reason_summary: str
    evidence_id: str


@contextmanager
def _read_connection(source: DatabaseSource) -> Iterator[duckdb.DuckDBPyConnection]:
    if isinstance(source, duckdb.DuckDBPyConnection):
        yield source
        return
    with duckdb.connect(
        str(source),
        read_only=True,
        config={"threads": "2", "enable_external_access": "false"},
    ) as db:
        yield db


def _calendar_date(value: date | str) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str):
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return parsed
    raise ValueError("target_date must be a calendar date in YYYY-MM-DD format")


def _local_cutoff(day: date, as_of: datetime | None) -> datetime:
    if as_of is None:
        return datetime.combine(day, time.max, BUSINESS_TIME_ZONE)
    if as_of.utcoffset() is None:
        raise ValueError("as_of must include a time zone")
    return as_of.astimezone(BUSINESS_TIME_ZONE)


def _load_metric_registry() -> dict[str, Any]:
    return yaml.safe_load(METRICS_PATH.read_text(encoding="utf-8"))


def _partition_profile(
    db: duckdb.DuckDBPyConnection, table: str, day: date, valid_order_filter: str
) -> tuple[int, int, EvidenceRecord]:
    fields = REQUIRED_FIELDS[table]
    expressions = ["COUNT(*)"]
    for field in fields:
        expressions.append(f"COUNT(*) FILTER (WHERE o.{field} IS NULL)")

    if table == "fact_orders":
        expressions.extend((
            "COUNT(o.order_id) - COUNT(DISTINCT o.order_id)",
            f"COUNT(*) FILTER (WHERE {valid_order_filter})",
        ))
        for field in VALID_ORDER_FIELDS:
            expressions.append(
                f"COUNT(*) FILTER (WHERE ({valid_order_filter}) AND o.{field} IS NULL)"
            )

    row = db.execute(
        f"SELECT {', '.join(expressions)} FROM {table} AS o WHERE o.{PARTITION_COLUMNS[table]} = ?",
        [day],
    ).fetchone()
    actual_rows, *counts = row
    null_checks: EvidenceRecord = {
        field: {
            "null_count": nulls,
            "population": actual_rows,
            "null_rate": nulls / actual_rows if actual_rows else 0.0,
        }
        for field, nulls in zip(fields, counts[: len(fields)], strict=True)
    }
    duplicate_rows = 0
    if table == "fact_orders":
        duplicate_rows, eligible_orders, *valid_counts = counts[len(fields) :]
        for field, nulls in zip(VALID_ORDER_FIELDS, valid_counts, strict=True):
            null_checks[field] = {
                "null_count": nulls,
                "population": eligible_orders,
                "null_rate": nulls / eligible_orders if eligible_orders else 0.0,
            }
    return actual_rows, duplicate_rows, null_checks


def _failure(table: str, check: str, message: str) -> EvidenceRecord:
    return {"table": table, "check": check, "message": message}


def _check_table(
    db: duckdb.DuckDBPyConnection,
    table: str,
    day: date,
    cutoff: datetime,
    valid_order_filter: str,
) -> tuple[EvidenceRecord, list[EvidenceRecord]]:
    try:
        actual_rows, duplicate_rows, null_checks = _partition_profile(
            db, table, day, valid_order_filter
        )
        refresh = db.execute(
            """
            SELECT status, row_count, expected_min_rows, refresh_timestamp
            FROM data_refresh_log
            WHERE table_name = ? AND data_date = ? AND refresh_timestamp <= ?
            ORDER BY refresh_timestamp DESC, log_id DESC
            LIMIT 1
            """,
            [table, day, cutoff],
        ).fetchone()
    except (duckdb.CatalogException, duckdb.BinderException):
        issue = _failure(table, "schema", f"{table} has missing data or refresh-log columns.")
        return {"passed": False}, [issue]

    checks: EvidenceRecord = {
        "actual_rows": actual_rows,
        "duplicate_rows": duplicate_rows,
        "null_checks": null_checks,
    }
    failures: list[EvidenceRecord] = []
    if refresh is None:
        failures.append(_failure(table, "refresh_missing", f"{table} has no refresh before the cutoff."))
    else:
        status, logged_rows, expected_rows, refreshed_at = refresh
        refreshed_at = refreshed_at.astimezone(BUSINESS_TIME_ZONE)
        checks.update({
            "refresh_status": status,
            "logged_rows": logged_rows,
            "expected_min_rows": expected_rows,
            "refresh_timestamp": refreshed_at.isoformat(),
        })
        if status not in SUCCESSFUL_REFRESHES:
            failures.append(_failure(table, "refresh_status", f"{table} refresh status is {status}."))
        if refreshed_at.date() < day:
            failures.append(_failure(table, "stale_refresh", f"{table} refresh predates {day}."))
        if logged_rows is None or expected_rows is None or min(logged_rows, expected_rows) < 0:
            failures.append(_failure(table, "refresh_counts", f"{table} has invalid refresh row counts."))
        else:
            if min(actual_rows, logged_rows) < expected_rows:
                failures.append(_failure(
                    table, "minimum_rows",
                    f"{table} missed the expected minimum of {expected_rows} rows. "
                    f"Actual rows {actual_rows}. Logged rows {logged_rows}.",
                ))
            if actual_rows != logged_rows:
                failures.append(_failure(
                    table, "row_count_mismatch",
                    f"{table} has {actual_rows} actual rows but the refresh log reports {logged_rows}.",
                ))

    if duplicate_rows:
        failures.append(_failure(
            table, "duplicate_order_id", f"{table} has {duplicate_rows} repeated order_id rows."
        ))
    for field, profile in null_checks.items():
        if profile["null_count"]:
            failures.append(_failure(
                table, "null_values",
                f"{table}.{field} has {profile['null_count']} null values "
                f"across {profile['population']} checked rows.",
            ))
    checks["passed"] = not failures
    return checks, failures


def run_dq_gate(
    db_path_or_conn: DatabaseSource,
    target_date: date | str,
    tables: Sequence[str] = DEFAULT_TABLES,
    *,
    as_of: datetime | None = None,
) -> DQResult:
    """Validate daily facts against their refresh records at the given cutoff."""
    day = _calendar_date(target_date)
    cutoff = _local_cutoff(day, as_of)
    table_names = tuple(dict.fromkeys(tables))
    if not table_names or any(table not in PARTITION_COLUMNS for table in table_names):
        raise ValueError(f"tables must be selected from {', '.join(DEFAULT_TABLES)}")
    valid_order_filter = _load_metric_registry()["filters"]["valid_order"]

    table_checks: dict[str, EvidenceRecord] = {}
    failures: list[EvidenceRecord] = []
    with _read_connection(db_path_or_conn) as db:
        for table in table_names:
            checks, table_failures = _check_table(db, table, day, cutoff, valid_order_filter)
            table_checks[table] = checks
            failures.extend(table_failures)
    return {
        "target_date": day.isoformat(),
        "as_of": cutoff.isoformat(),
        "dq_passed": not failures,
        "failed_checks": failures,
        "table_checks": table_checks,
        "reason_summary": " ".join(str(issue["message"]) for issue in failures)
        if failures else "All requested daily partitions passed data quality checks.",
        "evidence_id": f"dq-{day.isoformat()}",
    }


def is_date_dq_clean(
    conn: duckdb.DuckDBPyConnection, date_str: str, *, as_of: datetime | None = None
) -> bool:
    """Return whether the historical date is eligible for monitoring."""
    return run_dq_gate(conn, date_str, as_of=as_of)["dq_passed"]


def build_dq_evidence(result: DQResult, *, step_id: int = 0) -> ToolEvidence:
    """Provide the executed evidence required by a diagnosis report."""
    counts: dict[str, float | int | str | None] = {}
    for table, checks in result["table_checks"].items():
        for name in ("actual_rows", "logged_rows", "expected_min_rows", "duplicate_rows"):
            value = checks.get(name)
            if type(value) is int:
                counts[f"{table}.{name}"] = value
    return ToolEvidence(
        evidence_id=result["evidence_id"],
        step_id=step_id,
        tool_name="dq_gate",
        parameters={"tables": list(result["table_checks"])},
        filters_applied={"data_date": result["target_date"]},
        comparison_window={"target_date": result["target_date"], "as_of": result["as_of"]},
        unit="rows",
        summary_metrics=counts,
        execution_status="success",
    )
