"""Verify the first synthetic slice against its frozen data specification."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Sequence

import duckdb
import pytest
import yaml

from data.generate_data import (
    BASELINE_DB,
    GROUND_TRUTH_PATH,
    METRIC_REGISTRY,
    ORDER_DELAY_DATE,
    REPLAY_DB,
    TIME_ZONE,
    TRAFFIC_DROP_DATE,
    generate_fixtures,
)

CORE_TABLES = (
    "dim_channel",
    "dim_region",
    "dim_product",
    "fact_ad_spend",
    "fact_traffic",
    "fact_orders",
    "data_refresh_log",
    "metric_definitions",
)


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generate_fixtures(tmp_path_factory.mktemp("slice1") / "paired")


def _connect(path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=True, config={"threads": "2"})


def _assert_same_rows(
    first: Path, second: Path, query: str, parameters: Sequence[object] = ()
) -> None:
    with _connect(first) as left, _connect(second) as right:
        left.execute(query, parameters)
        right.execute(query, parameters)
        while expected := left.fetchmany(512):
            assert right.fetchmany(512) == expected, query
        assert right.fetchmany(512) == [], query


@pytest.mark.parametrize("database", [BASELINE_DB, REPLAY_DB])
def test_databases_have_eight_tables_and_ninety_days(fixtures: Path, database: str) -> None:
    with _connect(fixtures / database) as db:
        assert {name for (name,) in db.execute("SHOW TABLES").fetchall()} == set(CORE_TABLES)
        assert db.execute(
            "SELECT min(date), max(date), count(DISTINCT date), count(*) FROM fact_traffic"
        ).fetchone() == (date(2026, 9, 1), date(2026, 11, 29), 90, 90 * 5 * 6 * 5)
        assert db.execute("SELECT count(*) FROM dim_product").fetchone() == (60,)
        assert db.execute("SELECT count(*) FROM fact_ad_spend").fetchone() == (90 * 3 * 6,)
        actual_formulas = dict(db.execute(
            "SELECT metric_name, formula_sql FROM metric_definitions"
        ).fetchall())

    registry = yaml.safe_load(METRIC_REGISTRY.read_text(encoding="utf-8"))
    expected_formulas = {
        name: definition["formula_sql"] for name, definition in registry["metrics"].items()
    }
    assert actual_formulas == expected_formulas


@pytest.mark.parametrize("database", [BASELINE_DB, REPLAY_DB])
def test_paid_funnel_and_orders_are_consistent(fixtures: Path, database: str) -> None:
    with _connect(fixtures / database) as db:
        assert db.execute(
            """
            WITH allocated AS (
                SELECT date, channel_id, region_id, sum(sessions) AS sessions
                FROM fact_traffic GROUP BY date, channel_id, region_id
            )
            SELECT count(*) FROM fact_ad_spend AS a
            LEFT JOIN allocated USING (date, channel_id, region_id)
            WHERE sessions IS NULL OR sessions <> round(a.clicks * 0.80)
               OR a.impressions < a.clicks OR a.ad_spend < 0
            """
        ).fetchone() == (0,)
        assert db.execute(
            """
            WITH attempts AS (
                SELECT order_date, channel_id, region_id, category, count(*) AS row_count
                FROM fact_orders JOIN dim_product USING (sku_id)
                GROUP BY order_date, channel_id, region_id, category
            )
            SELECT count(*) FROM attempts AS o
            LEFT JOIN fact_traffic AS t
                ON o.order_date = t.date AND o.channel_id = t.channel_id
               AND o.region_id = t.region_id AND o.category = t.category
            WHERE t.sessions IS NULL OR o.row_count > t.sessions
            """
        ).fetchone() == (0,)
        assert db.execute(
            "SELECT count(*) - count(DISTINCT order_id) FROM fact_orders"
        ).fetchone() == (0,)
        assert db.execute(
            """
            SELECT count(*) FROM fact_orders AS o
            LEFT JOIN dim_product AS p USING (sku_id)
            WHERE p.sku_id IS NULL OR o.order_amount <> o.quantity * p.unit_price
               OR (o.order_status = 'paid' AND o.paid_date IS DISTINCT FROM o.order_date)
               OR (o.order_status = 'cancelled' AND o.paid_date IS NOT NULL)
            """
        ).fetchone() == (0,)


def test_day_50_reduces_only_paid_feed_traffic_and_spend(fixtures: Path) -> None:
    baseline, replay = fixtures / BASELINE_DB, fixtures / REPLAY_DB
    with _connect(baseline) as before, _connect(replay) as after:
        query = """
            SELECT sum(clicks), sum(ad_spend) FROM fact_ad_spend
            WHERE date = ? AND channel_id = 'paid_feed'
        """
        before_clicks, before_spend = before.execute(query, [TRAFFIC_DROP_DATE]).fetchone()
        after_clicks, after_spend = after.execute(query, [TRAFFIC_DROP_DATE]).fetchone()
        assert after_clicks / before_clicks == pytest.approx(0.40, abs=0.002)
        assert after_spend / before_spend == pytest.approx(Decimal("0.40"), abs=Decimal("0.002"))
        assert after.execute(
            """
            SELECT row_count, expected_min_rows, status FROM data_refresh_log
            WHERE table_name = 'fact_orders' AND data_date = ?
            """,
            [TRAFFIC_DROP_DATE],
        ).fetchone()[2] == "ready"
    for table in ("fact_ad_spend", "fact_traffic"):
        _assert_same_rows(
            baseline,
            replay,
            f"SELECT * FROM {table} WHERE date <> ? OR channel_id <> 'paid_feed' ORDER BY ALL",
            [TRAFFIC_DROP_DATE],
        )
    _assert_same_rows(
        baseline,
        replay,
        """
        SELECT * FROM fact_orders WHERE order_date <> ?
          AND (order_date <> ? OR channel_id <> 'paid_feed')
        ORDER BY ALL
        """,
        [ORDER_DELAY_DATE, TRAFFIC_DROP_DATE],
    )


def test_day_80_has_partial_orders_and_a_matching_refresh_log(fixtures: Path) -> None:
    with _connect(fixtures / BASELINE_DB) as healthy, _connect(fixtures / REPLAY_DB) as replay:
        orders_sql = "SELECT order_id FROM fact_orders WHERE order_date = ?"
        all_orders = set(healthy.execute(orders_sql, [ORDER_DELAY_DATE]).fetchall())
        loaded = set(replay.execute(orders_sql, [ORDER_DELAY_DATE]).fetchall())
        assert loaded < all_orders
        assert len(loaded) == round(len(all_orders) * 0.35)
        data_date, timestamp, actual, expected, status = replay.execute(
            """
            SELECT data_date, refresh_timestamp, row_count, expected_min_rows, status
            FROM data_refresh_log WHERE status = 'delayed' AND table_name = 'fact_orders'
            """
        ).fetchone()
        assert data_date == ORDER_DELAY_DATE
        assert timestamp.astimezone(TIME_ZONE).date() == ORDER_DELAY_DATE
        assert (actual, expected, status) == (len(loaded), len(all_orders), "delayed")
        assert replay.execute(
            "SELECT count(*) FROM data_refresh_log WHERE status = 'delayed'"
        ).fetchone() == (1,)
    labels = json.loads((fixtures / GROUND_TRUTH_PATH).read_text(encoding="utf-8"))
    assert labels["data_split"] == "development"
    s1, s6 = labels["scenarios"]
    assert s1["observed"]["gmv_cny"] < s1["baseline"]["gmv_cny"]
    assert s6["expected_diagnosis_status"] == "halted_dq_issue"
    assert s6["loaded_order_rows"] == len(loaded)


def test_same_seed_reproduces_the_databases_and_labels(fixtures: Path, tmp_path: Path) -> None:
    regenerated = generate_fixtures(tmp_path / "repeat")
    for filename in (BASELINE_DB, REPLAY_DB):
        for table in CORE_TABLES:
            _assert_same_rows(
                fixtures / filename, regenerated / filename, f"SELECT * FROM {table} ORDER BY ALL"
            )
    assert (fixtures / GROUND_TRUTH_PATH).read_bytes() == (regenerated / GROUND_TRUTH_PATH).read_bytes()


def test_can_replay_an_isolated_scenario(fixtures: Path, tmp_path: Path) -> None:
    isolated = generate_fixtures(tmp_path / "isolated", scenarios=("S6",))
    _assert_same_rows(
        fixtures / BASELINE_DB,
        isolated / REPLAY_DB,
        "SELECT * FROM fact_orders WHERE order_date = ? ORDER BY ALL",
        [TRAFFIC_DROP_DATE],
    )
    labels = json.loads((isolated / GROUND_TRUTH_PATH).read_text(encoding="utf-8"))
    assert [case["scenario_id"] for case in labels["scenarios"]] == ["S6"]


def test_does_not_overwrite_existing_fixtures(fixtures: Path) -> None:
    with pytest.raises(FileExistsError, match="output already exists"):
        generate_fixtures(fixtures)
    assert (fixtures / REPLAY_DB).is_file()
