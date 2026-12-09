from datetime import date, datetime, time, timedelta
from pathlib import Path

import duckdb
import pytest
import yaml

from data.generate_data import (
    BASELINE_DB,
    DEFAULT_OUTPUT,
    ORDER_DELAY_DATE,
    REPLAY_DB,
    SCHEMA_SQL,
    TRAFFIC_DROP_DATE,
    generate_fixtures,
)
from src.monitoring import anomaly_detector, dq_checks
from src.monitoring.anomaly_detector import detect_anomaly

SYNTHETIC_TARGET = date(2026, 10, 27)


@pytest.fixture(scope="module")
def replay_files(tmp_path_factory: pytest.TempPathFactory) -> Path:
    existing = Path(__file__).resolve().parents[1] / DEFAULT_OUTPUT
    if all((existing / filename).is_file() for filename in (BASELINE_DB, REPLAY_DB)):
        return existing
    return generate_fixtures(tmp_path_factory.mktemp("monitor-fixtures") / "paired")


@pytest.mark.parametrize(
    ("metric", "expected", "current", "baseline", "score"),
    [
        ("gmv", "alert", 49378, 57392, -4.7941844789),
        ("traffic", "alert", 8542, 11411.5, -29.3254365482),
        ("cvr", "normal", 321 / 8542, None, None),
        ("aov", "normal", 49378 / 321, None, None),
        ("paid_roas", "normal", None, None, None),
    ],
)
def test_day_50_replay_alerts_only_for_gmv_and_traffic(
    replay_files: Path, metric, expected, current, baseline, score
) -> None:
    result = detect_anomaly(replay_files / REPLAY_DB, metric, TRAFFIC_DROP_DATE)
    assert result.dq_summary["dq_passed"]
    assert result.detector_status == expected
    assert len(result.history_dates) == 6
    if current is not None:
        assert result.current_value == pytest.approx(current)
    if baseline is not None:
        assert result.monitoring_baseline == pytest.approx(baseline)
    if score is not None:
        assert result.robust_z_score == pytest.approx(score, abs=0.0001)
    if expected == "alert":
        request = result.to_diagnosis_request()
        assert request is not None and request.anomaly_event == result.anomaly_event
        assert request.anomaly_event.is_actionable
    else:
        assert result.to_diagnosis_request() is None


def test_bad_target_data_prevents_metric_queries(
    replay_files: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def metric_query_called(*_args):
        pytest.fail("A blocked daily partition reached metric calculation")

    monkeypatch.setattr(anomaly_detector, "_metric_sql", metric_query_called)
    result = detect_anomaly(replay_files / REPLAY_DB, "gmv", ORDER_DELAY_DATE)
    assert result.detector_status == "halted_dq_issue"
    assert result.current_value is None
    assert result.monitoring_baseline is None
    assert result.to_diagnosis_request() is None
    assert "170" in result.reason_summary and "487" in result.reason_summary


def test_replay_excludes_day_80_from_the_next_thursday_baseline(replay_files: Path) -> None:
    target = ORDER_DELAY_DATE + timedelta(weeks=1)
    clean = detect_anomaly(replay_files / BASELINE_DB, "gmv", target)
    replay = detect_anomaly(replay_files / REPLAY_DB, "gmv", target)
    delayed = ORDER_DELAY_DATE.isoformat()

    assert delayed in clean.history_dates
    assert replay.history_dates == tuple(day for day in clean.history_dates if day != delayed)
    assert len(replay.history_dates) == 5
    assert replay.excluded_history_dates == (delayed,)


@pytest.fixture
def synthetic_series():
    with duckdb.connect(":memory:") as db:
        db.execute(SCHEMA_SQL)

        def load(current, history, dirty_weeks=()):
            days = [(SYNTHETIC_TARGET, current, "ready")]
            for offset, value in enumerate(history, start=1):
                day = SYNTHETIC_TARGET - timedelta(weeks=offset)
                status = "delayed" if offset in dirty_weeks else "ready"
                days.append((day, value, status))
            for index, (day, value, status) in enumerate(days):
                db.execute(
                    "INSERT INTO fact_traffic VALUES (?, 'paid_feed', 'east', 'food', ?, ?)",
                    [day, value, value],
                )
                timestamp = datetime.combine(day, time(22), dq_checks.BUSINESS_TIME_ZONE)
                db.executemany(
                    "INSERT INTO data_refresh_log VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (3 * index + 1, "fact_traffic", day, timestamp, 1, 1, status),
                        (3 * index + 2, "fact_orders", day, timestamp, 0, 0, "ready"),
                        (3 * index + 3, "fact_ad_spend", day, timestamp, 0, 0, "ready"),
                    ],
                )
            return db

        yield load


def test_same_weekday_baseline_excludes_dirty_history(synthetic_series) -> None:
    db = synthetic_series(120, [100, 110, 90, 105, 4000, 5000], dirty_weeks=(5, 6))
    result = detect_anomaly(db, "traffic", SYNTHETIC_TARGET)
    assert len(result.history_dates) == 4
    assert result.monitoring_baseline == 102.5
    assert result.excluded_history_dates == ("2026-09-22", "2026-09-15")


def test_fewer_than_four_clean_dates_returns_insufficient_history(synthetic_series) -> None:
    db = synthetic_series(120, [100, 110, 90, 105], dirty_weeks=(4,))
    result = detect_anomaly(db, "traffic", SYNTHETIC_TARGET)
    assert result.detector_status == "insufficient_history"
    assert len(result.history_dates) == 3
    assert result.anomaly_event is None


@pytest.mark.parametrize(
    ("current", "history", "z_exceeds_threshold", "change_exceeds_threshold"),
    [
        (105, [99, 100, 101, 99, 100, 101], True, False),
        (110, [85, 90, 95, 105, 110, 115], False, True),
    ],
)
def test_standard_alert_requires_both_thresholds(
    synthetic_series, current, history, z_exceeds_threshold, change_exceeds_threshold
) -> None:
    db = synthetic_series(current, history)
    result = detect_anomaly(db, "traffic", SYNTHETIC_TARGET)
    assert result.robust_z_score is not None and result.delta_pct is not None
    assert (abs(result.robust_z_score) >= 3.0) is z_exceeds_threshold
    assert (abs(result.delta_pct) >= 0.08) is change_exceeds_threshold
    assert result.detector_status == "normal"
    assert result.to_diagnosis_request() is None


@pytest.mark.parametrize(
    ("current", "expected", "z_score", "emits_event"),
    [
        (100, "normal", 0.0, False),
        (107, "mad_zero_fallback", None, False),
        (108, "mad_zero_fallback", None, True),
    ],
)
def test_zero_mad_uses_relative_threshold(
    synthetic_series, current, expected, z_score, emits_event
) -> None:
    db = synthetic_series(current, [100] * 6)
    result = detect_anomaly(db, "traffic", SYNTHETIC_TARGET)
    assert result.detector_status == expected and result.mad == 0
    assert result.robust_z_score == z_score
    assert (result.anomaly_event is not None) == emits_event


def test_zero_monitoring_baseline_has_no_relative_change(synthetic_series) -> None:
    db = synthetic_series(10, [0] * 6)
    result = detect_anomaly(db, "traffic", SYNTHETIC_TARGET)
    assert result.monitoring_baseline == 0
    assert result.detector_status == "mad_zero_fallback"
    assert result.delta_pct is None
    assert result.anomaly_event is None


def test_metric_without_denominator_has_no_value(synthetic_series) -> None:
    db = synthetic_series(0, [100] * 6)
    result = detect_anomaly(db, "cvr", SYNTHETIC_TARGET)
    assert result.detector_status == "metric_unavailable"
    assert result.current_value is None and result.anomaly_event is None
    assert detect_anomaly(db, "gmv", SYNTHETIC_TARGET).current_value == 0


def test_metric_uses_yaml_formula(synthetic_series, tmp_path: Path, monkeypatch) -> None:
    config = yaml.safe_load(dq_checks.METRICS_PATH.read_text(encoding="utf-8"))
    config["metrics"]["traffic"]["formula_sql"] = "sessions * 2"
    config_path = tmp_path / "metrics.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(dq_checks, "METRICS_PATH", config_path)

    db = synthetic_series(120, [100] * 6)
    result = detect_anomaly(db, "traffic", SYNTHETIC_TARGET)
    assert result.current_value == 240
    assert result.monitoring_baseline == 200


def test_roas_keeps_paid_spend_on_cells_with_zero_orders(synthetic_series) -> None:
    db = synthetic_series(120, [100] * 6)
    db.execute("""
        INSERT INTO dim_channel VALUES
            ('paid_feed', 'Paid Feed', 'paid'), ('paid_search', 'Paid Search', 'paid'),
            ('organic_search', 'Organic Search', 'organic')
    """)
    db.executemany(
        "INSERT INTO fact_ad_spend VALUES (?, ?, 'east', 1000, 100, 50)",
        [(SYNTHETIC_TARGET, "paid_feed"), (SYNTHETIC_TARGET, "paid_search")],
    )
    db.executemany(
        """
        INSERT INTO fact_orders VALUES
            (?, ?, ?, ?, TRUE, ?, 'east', 'sku-1', 1, 100, 'paid', FALSE)
        """,
        [
            ("o-1", SYNTHETIC_TARGET, SYNTHETIC_TARGET, "u-1", "paid_feed"),
            ("o-2", SYNTHETIC_TARGET, SYNTHETIC_TARGET, "u-2", "organic_search"),
        ],
    )
    db.execute(
        """
        UPDATE data_refresh_log SET row_count = 2, expected_min_rows = 2
        WHERE data_date = ? AND table_name IN ('fact_orders', 'fact_ad_spend')
        """,
        [SYNTHETIC_TARGET],
    )
    result = detect_anomaly(db, "paid_roas", SYNTHETIC_TARGET)
    assert result.current_value == 1
    db.execute("UPDATE fact_orders SET region_id = 'south' WHERE order_id = 'o-1'")
    assert detect_anomaly(db, "paid_roas", SYNTHETIC_TARGET).detector_status == "metric_unavailable"
