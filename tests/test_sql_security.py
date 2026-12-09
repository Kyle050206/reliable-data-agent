"""Verify diagnostic SQL controls on small, self-contained DuckDB fixtures."""

from contextlib import closing
from datetime import date
from pathlib import Path
from threading import Event
from time import monotonic

import duckdb
import pytest

from data.generate_data import SCHEMA_SQL
from src.monitoring.dq_checks import _load_metric_registry
from src.tools import sql_executor
from src.tools.sql_executor import SafeSQLExecutor

DAY = date(2026, 10, 20)


@pytest.fixture(scope="module")
def diagnostic_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("diagnostic-sql") / "data.duckdb"
    with duckdb.connect(str(path), config={"threads": "2"}) as conn:
        conn.execute(SCHEMA_SQL)
        conn.executemany(
            "INSERT INTO fact_traffic VALUES (?, 'paid_feed', 'east', ?, ?, ?)",
            [(DAY, f"category-{index}", index, index) for index in range(1, 231)],
        )
        conn.execute("INSERT INTO dim_channel VALUES ('paid_feed', 'Paid Feed', 'paid')")
        conn.executemany(
            "INSERT INTO fact_ad_spend VALUES (?, 'paid_feed', ?, 100, 20, ?)",
            [(DAY, "east", 20), (DAY, "north", 80)],
        )
        conn.executemany(
            """
            INSERT INTO fact_orders
            VALUES (?, ?, ?, 'customer', TRUE, 'paid_feed', 'east', 'sku-one', 1, ?, ?, ?)
            """,
            [
                ("order-1", DAY, DAY, 60, "paid", False),
                ("order-2", DAY, DAY, 40, "paid", False),
                ("order-3", DAY, None, 100, "cancelled", False),
                ("order-4", DAY, DAY, 100, "paid", True),
            ],
        )
    return path


@pytest.mark.parametrize("statement", [
    "DROP TABLE fact_orders",
    "DELETE FROM fact_orders",
    "UPDATE fact_orders SET quantity = 1",
    "INSERT INTO fact_orders (order_id) VALUES ('example')",
    "COPY fact_orders TO 'unused.csv'",
    "ATTACH 'unused.duckdb' AS test_database",
    "PRAGMA version",
    "CREATE TABLE example (id INTEGER)",
    "SELECT 1; SELECT 2",
    "SELECT status FROM data_refresh_log",
    "SELECT * FROM read_csv('unused.csv')",
    "SELECT * FROM read_parquet('unused.parquet')",
    "SELECT * FROM read_json('unused.json')",
    "SELECT * FROM glob('unused.txt')",
])
def test_rejects_out_of_scope_sql_before_connecting(
    statement: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = SafeSQLExecutor(tmp_path / "unused.duckdb")

    def unexpected_connection() -> None:
        pytest.fail("Rejected SQL should not open a diagnostic connection.")

    monkeypatch.setattr(executor, "_connect", unexpected_connection)
    result = executor.execute(statement)
    assert result.execution_status == "error"
    assert result.summary_metrics == {"error_code": "sql_rejected"}
    assert result.error_message
    assert result.preview_rows == []


def test_does_not_treat_a_view_as_a_diagnostic_base_table(tmp_path: Path) -> None:
    path = tmp_path / "view.duckdb"
    with duckdb.connect(str(path)) as conn:
        conn.execute("CREATE VIEW fact_traffic AS SELECT 10 AS sessions")

    result = SafeSQLExecutor(path).execute("SELECT sessions FROM fact_traffic")
    assert result.execution_status == "error"
    assert result.summary_metrics["error_code"] == "sql_rejected"
    assert "base tables" in result.error_message


def test_allows_paid_roas_ctes_and_preserves_evidence_metadata(diagnostic_db: Path) -> None:
    filters = _load_metric_registry()["filters"]
    query = f"""
        WITH revenue AS (
            SELECT o.paid_date AS date, o.channel_id, o.region_id, SUM(o.order_amount) AS gmv
            FROM fact_orders AS o JOIN dim_channel AS c ON c.channel_id = o.channel_id
            WHERE {filters["valid_order"]} AND {filters["paid_channel"]}
            GROUP BY o.paid_date, o.channel_id, o.region_id
        ), spend AS (
            SELECT date, channel_id, region_id, SUM(ad_spend) AS cost
            FROM main.fact_ad_spend GROUP BY date, channel_id, region_id
        )
        SELECT SUM(COALESCE(revenue.gmv, 0)) / NULLIF(SUM(spend.cost), 0) AS roas
        FROM spend LEFT JOIN revenue USING (date, channel_id, region_id) WHERE date = ?;
    """
    result = SafeSQLExecutor(diagnostic_db).execute(
        query, bindings=[DAY], evidence_id="day50-roas", step_id=2, filters_applied=filters,
        comparison_window={"target_date": DAY.isoformat()}, unit="ratio",
    )
    assert result.execution_status == "success", result.error_message
    assert result.preview_rows == [{"roas": 1.0}]
    assert result.evidence_id == "day50-roas"
    assert result.step_id == 2
    assert result.sql_query and "WITH revenue AS" in result.sql_query
    assert result.parameters["bindings"] == [DAY.isoformat()]
    assert result.filters_applied == filters
    assert result.comparison_window == {"target_date": DAY.isoformat()}
    assert result.unit == "ratio"


def test_caps_rows_and_previews_without_limiting_aggregates(diagnostic_db: Path) -> None:
    executor = SafeSQLExecutor(diagnostic_db)
    result = executor.execute("SELECT sessions FROM fact_traffic ORDER BY sessions")
    assert result.execution_status == "success"
    assert result.summary_metrics == {
        "returned_row_count": 200, "preview_row_count": 20,
        "preview_truncated": 1, "row_limit_reached": 1,
    }
    assert result.preview_rows == [{"sessions": index} for index in range(1, 21)]

    smaller = executor.execute("SELECT sessions FROM fact_traffic ORDER BY sessions LIMIT 3")
    assert smaller.preview_rows == [{"sessions": index} for index in range(1, 4)]
    assert smaller.summary_metrics["preview_truncated"] == 0
    total = executor.execute("SELECT COUNT(*) AS total FROM fact_traffic")
    assert total.preview_rows == [{"total": 230}]


def test_uses_read_only_mode_with_external_access_disabled(diagnostic_db: Path) -> None:
    with closing(SafeSQLExecutor(diagnostic_db)._connect()) as conn:
        settings = conn.execute("""
            SELECT current_setting('access_mode'), current_setting('enable_external_access')
        """).fetchone()
    assert settings == ("read_only", False)


def test_short_deadline_interrupts_a_real_duckdb_query(
    diagnostic_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = SafeSQLExecutor(diagnostic_db, timeout_sec=0.4)
    connect = executor._connect
    running = Event()
    interrupted = Event()
    release = Event()

    def controlled_delay(value: int) -> int:
        running.set()
        release.wait(0.12)
        return value

    class ObservedConnection:
        def __init__(self, conn: duckdb.DuckDBPyConnection) -> None:
            self.conn = conn
            conn.create_function("fixture_delay", controlled_delay, ["BIGINT"], "BIGINT", side_effects=True)

        @property
        def description(self) -> list[tuple]:
            return self.conn.description

        def execute(self, sql: str, params: list | None = None) -> "ObservedConnection":
            try:
                self.conn.execute(sql, params)
            except duckdb.InterruptException:
                interrupted.set()
                raise
            return self

        def fetchall(self) -> list[tuple]:
            try:
                return self.conn.fetchall()
            except duckdb.InterruptException:
                interrupted.set()
                raise

        def interrupt(self) -> None:
            self.conn.interrupt()
            release.set()

        def close(self) -> None:
            self.conn.close()

    # Slow down a bounded 4-by-4 join without requiring large tables or high CPU use.
    monkeypatch.setattr(executor, "_connect", lambda: ObservedConnection(connect()))
    monkeypatch.setattr(sql_executor, "_ALLOWED_FUNCTIONS", sql_executor._ALLOWED_FUNCTIONS | {"FIXTURE_DELAY"})
    started = monotonic()
    result = executor.execute(
        """
        WITH small_slice AS (
            SELECT date, sessions FROM fact_traffic WHERE sessions <= 4
        )
        SELECT SUM(fixture_delay(CAST(a.sessions + b.sessions AS BIGINT))) AS session_total
        FROM small_slice AS a JOIN small_slice AS b ON a.date = b.date
        """
    )
    elapsed = monotonic() - started

    assert running.is_set()
    assert interrupted.is_set(), result.error_message
    assert result.execution_status == "error"
    assert result.summary_metrics == {"error_code": "sql_timeout"}
    assert "0.4 second" in result.error_message
    assert elapsed < 6
    assert executor.execute("SELECT 1 AS ready").preview_rows == [{"ready": 1}]
