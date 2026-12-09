from datetime import date, datetime
from pathlib import Path

import duckdb
import pytest

from data.generate_data import (
    BASELINE_DB,
    DEFAULT_OUTPUT,
    ORDER_DELAY_DATE,
    REPLAY_DB,
    SCHEMA_SQL,
    TRAFFIC_DROP_DATE,
    generate_fixtures,
)
from src.contracts.schemas import DiagnosisReport
from src.monitoring.dq_checks import BUSINESS_TIME_ZONE, build_dq_evidence, run_dq_gate


@pytest.fixture(scope="module")
def replay_files(tmp_path_factory: pytest.TempPathFactory) -> Path:
    existing = Path(__file__).resolve().parents[1] / DEFAULT_OUTPUT
    if all((existing / filename).is_file() for filename in (BASELINE_DB, REPLAY_DB)):
        return existing
    return generate_fixtures(tmp_path_factory.mktemp("dq-fixtures") / "paired")


def test_slice_dq_distinguishes_traffic_drop_from_order_delay(replay_files: Path) -> None:
    healthy = replay_files / BASELINE_DB
    replay = replay_files / REPLAY_DB
    assert run_dq_gate(replay, TRAFFIC_DROP_DATE)["dq_passed"]
    assert run_dq_gate(healthy, ORDER_DELAY_DATE)["dq_passed"]

    result = run_dq_gate(replay, ORDER_DELAY_DATE)
    assert not result["dq_passed"]
    assert {
        (failure["table"], failure["check"]) for failure in result["failed_checks"]
    } == {("fact_orders", "refresh_status"), ("fact_orders", "minimum_rows")}
    orders = result["table_checks"]["fact_orders"]
    assert orders["refresh_status"] == "delayed"
    assert orders["actual_rows"] == 170
    assert orders["expected_min_rows"] == 487
    assert all(word in result["reason_summary"] for word in ("fact_orders", "delayed", "170", "487"))

    report = DiagnosisReport(
        request_id="day-80-manual",
        status="halted_dq_issue",
        dq_summary=result,
        executive_summary=result["reason_summary"],
        confidence_level="high",
        evidence_list=[build_dq_evidence(result)],
        validation_passed=True,
    )
    assert report.metric_decomposition is None
    assert report.top_contributors == []
    assert report.evidence_list[0].summary_metrics["fact_orders.actual_rows"] == 170


@pytest.fixture
def orders_database():
    with duckdb.connect(":memory:") as db:
        db.execute(SCHEMA_SQL)
        db.execute("ALTER TABLE fact_orders ALTER COLUMN order_amount DROP NOT NULL")
        db.execute(
            """
            INSERT INTO fact_orders VALUES
                ('order-1', DATE '2026-09-01', DATE '2026-09-01', 'user-1', TRUE,
                 'paid_feed', 'east', 'sku-1', 1, 25, 'paid', FALSE)
            """
        )
        db.execute(
            """
            INSERT INTO data_refresh_log VALUES
                (1, 'fact_orders', DATE '2026-09-01', TIMESTAMPTZ '2026-09-01 22:00:00+08:00',
                 1, 1, 'success')
            """
        )
        yield db


def test_duplicates_block_even_when_counts_match(orders_database) -> None:
    db = orders_database
    db.execute("INSERT INTO fact_orders SELECT * FROM fact_orders")
    db.execute("UPDATE data_refresh_log SET row_count = 2, expected_min_rows = 2")
    result = run_dq_gate(db, "2026-09-01", tables=("fact_orders",))
    assert not result["dq_passed"]
    assert result["table_checks"]["fact_orders"]["duplicate_rows"] == 1
    assert [check["check"] for check in result["failed_checks"]] == ["duplicate_order_id"]


def test_null_rates_for_valid_orders_and_test_accounts(orders_database) -> None:
    db = orders_database
    db.execute("UPDATE fact_orders SET order_amount = NULL, is_test_account = TRUE")
    assert run_dq_gate(db, "2026-09-01", tables=("fact_orders",))["dq_passed"]

    db.execute("UPDATE fact_orders SET is_test_account = FALSE")
    result = run_dq_gate(db, "2026-09-01", tables=("fact_orders",))
    assert not result["dq_passed"]
    assert result["table_checks"]["fact_orders"]["null_checks"]["order_amount"] == {
        "null_count": 1, "population": 1, "null_rate": 1.0,
    }


def test_fact_rows_are_counted_independently_from_refresh_log(orders_database) -> None:
    db = orders_database
    db.execute("UPDATE data_refresh_log SET row_count = 5, expected_min_rows = 5")
    result = run_dq_gate(db, "2026-09-01", tables=("fact_orders",))
    assert not result["dq_passed"]
    assert {failure["check"] for failure in result["failed_checks"]} == {
        "minimum_rows", "row_count_mismatch"
    }


def test_logs_after_cutoff_are_excluded_and_ties_use_log_id(orders_database) -> None:
    db = orders_database
    db.execute(
        """
        INSERT INTO data_refresh_log VALUES
            (2, 'fact_orders', DATE '2026-09-01', TIMESTAMPTZ '2026-09-01 23:00:00+08:00',
             1, 1, 'success'),
            (3, 'fact_orders', DATE '2026-09-01', TIMESTAMPTZ '2026-09-01 23:00:00+08:00',
             1, 1, 'delayed')
        """
    )
    cutoff = datetime(2026, 9, 1, 22, 30, tzinfo=BUSINESS_TIME_ZONE)
    assert run_dq_gate(db, "2026-09-01", ("fact_orders",), as_of=cutoff)["dq_passed"]
    latest = run_dq_gate(db, date(2026, 9, 1), ("fact_orders",))
    assert not latest["dq_passed"]
    assert latest["table_checks"]["fact_orders"]["refresh_status"] == "delayed"


def test_missing_and_stale_refresh_records_block(orders_database) -> None:
    db = orders_database
    result = run_dq_gate(db, "2026-09-02", ("fact_orders",))
    assert [check["check"] for check in result["failed_checks"]] == ["refresh_missing"]

    db.execute("""
        UPDATE data_refresh_log SET refresh_timestamp = TIMESTAMPTZ '2026-08-31 23:00:00+08:00'
    """)
    result = run_dq_gate(db, "2026-09-01", ("fact_orders",))
    assert [check["check"] for check in result["failed_checks"]] == ["stale_refresh"]


def test_traffic_sessions_must_be_present(orders_database) -> None:
    db = orders_database
    db.execute("ALTER TABLE fact_traffic ALTER COLUMN sessions DROP NOT NULL")
    db.execute("INSERT INTO fact_traffic VALUES (DATE '2026-09-01', 'paid_feed', 'east', 'food', NULL, 10)")
    db.execute(
        """
        INSERT INTO data_refresh_log VALUES
            (2, 'fact_traffic', DATE '2026-09-01', TIMESTAMPTZ '2026-09-01 22:00:00+08:00',
             1, 1, 'ready')
        """
    )
    result = run_dq_gate(db, "2026-09-01", ("fact_traffic",))
    assert not result["dq_passed"]
    assert result["table_checks"]["fact_traffic"]["null_checks"]["sessions"]["null_rate"] == 1.0
