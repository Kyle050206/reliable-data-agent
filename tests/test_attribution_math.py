"""Verify attribution, statistical boundaries and the first controlled replay."""

from datetime import datetime, timedelta
from decimal import Decimal
from math import fsum
from pathlib import Path
from shutil import copyfile

import duckdb
import pytest
from scipy.stats import fisher_exact, ttest_ind

from data.generate_data import BASELINE_DB, ORDER_DELAY_DATE, REPLAY_DB, START_DATE, TRAFFIC_DROP_DATE, generate_fixtures
from src.monitoring.anomaly_detector import detect_anomaly
from src.tools.attribution import (
    AttributionUnavailable,
    _Comparison,
    _rank_segments,
    compute_closed_attribution_baseline,
    decompose_gmv_shapley,
    rank_dimension_contribution,
    run_significance_test,
)


@pytest.fixture(scope="module")
def paired_replay(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generate_fixtures(tmp_path_factory.mktemp("tools-attribution") / "paired")


def test_day_50_shapley_closes_against_pooled_history(paired_replay: Path) -> None:
    db = paired_replay / REPLAY_DB
    baseline = compute_closed_attribution_baseline(db, TRAFFIC_DROP_DATE)
    assert baseline.history_dates == tuple(TRAFFIC_DROP_DATE - timedelta(weeks=n) for n in range(1, 7))
    assert baseline.traffic == 11395.5
    assert baseline.valid_orders == pytest.approx(416.3333333333333)
    assert baseline.gmv == 58616.0
    assert baseline.traffic * baseline.cvr * baseline.aov == pytest.approx(baseline.gmv, abs=1e-6, rel=0)

    result, evidence = decompose_gmv_shapley(db, TRAFFIC_DROP_DATE, step_id=2)
    assert result is not None, evidence.error_message
    assert result.current_gmv == 49378.0
    assert result.baseline_gmv == baseline.gmv
    effects = (result.traffic_effect, result.cvr_effect, result.aov_effect)
    assert effects == pytest.approx((-15579.912657, 1530.049870, 4811.862788), abs=1e-6, rel=0)
    assert abs(fsum(effects) - result.total_delta) < 1e-6
    assert result.total_delta == -9238.0
    assert result.traffic_effect < 0 and result.traffic_effect / result.total_delta > 0.8
    assert evidence.execution_status == "success"
    assert result.evidence_id == evidence.evidence_id
    assert evidence.sql_query
    assert evidence.unit == "CNY"
    assert evidence.summary_metrics["closure_error"] < 1e-6
    assert evidence.comparison_window["baseline_dates"] == [day.isoformat() for day in baseline.history_dates]


def test_day_50_paid_feed_leads_channel_losses_and_traffic_share_shift(paired_replay: Path) -> None:
    contributors, evidence = rank_dimension_contribution(
        paired_replay / REPLAY_DB, TRAFFIC_DROP_DATE, "channel_id", test_traffic_share=True,
    )
    assert evidence.execution_status == "success", evidence.error_message
    leader = contributors[0]
    assert leader.segment == "paid_feed"
    assert leader.current_val == 8456.0
    assert leader.baseline_val == pytest.approx(149396 / 6)
    assert leader.contribution_value == pytest.approx(-16443.333333)
    assert leader.contribution_pct == pytest.approx(1.779966804)
    assert leader.test_method == "two_proportion_z"
    assert leader.is_significant
    assert 0 < leader.p_value < 0.01
    assert leader.evidence_id == evidence.evidence_id
    assert evidence.summary_metrics["significance_target"] == "traffic_share"
    assert evidence.summary_metrics["tested_family_size"] == 5
    assert evidence.summary_metrics["adjusted_alpha"] == 0.01
    assert evidence.preview_rows[0]["current_sample_n"] == 8542
    assert evidence.preview_rows[0]["baseline_sample_n"] == 68373
    assert fsum(row.contribution_value for row in contributors) == pytest.approx(-9238.0, abs=1e-6, rel=0)
    assert [row.contribution_value for row in contributors] == sorted(row.contribution_value for row in contributors)


@pytest.mark.parametrize("dimension", ["category", "region_id"])
def test_gmv_dimension_deltas_reconcile_to_the_same_net_change(paired_replay: Path, dimension: str) -> None:
    rows, evidence = rank_dimension_contribution(paired_replay / REPLAY_DB, TRAFFIC_DROP_DATE, dimension)
    assert evidence.execution_status == "success", evidence.error_message
    assert fsum(row.contribution_value for row in rows) == pytest.approx(-9238.0, abs=1e-6, rel=0)
    assert all(row.test_method == "not_applicable" and row.p_value is None for row in rows)


def test_offsetting_decimal_contributions_have_no_percentage_at_zero_net_change() -> None:
    day = TRAFFIC_DROP_DATE
    previous = day - timedelta(weeks=1)
    window = _Comparison(day, (previous,), datetime.fromisoformat("2026-10-20T23:59:59+08:00"))
    segments, _, delta, _ = _rank_segments(
        [
            (day, "paid_feed", Decimal("1.09"), 0, 0),
            (day, "paid_search", Decimal("2.21"), 0, 0),
            (previous, "paid_feed", Decimal("1.10"), 0, 0),
            (previous, "paid_search", Decimal("2.20"), 0, 0),
        ],
        window, "channel_id", "gmv", False, "gmv-zero-change",
    )
    assert delta == 0
    assert [row.contribution_value for row in segments] == [-0.01, 0.01]
    assert all(row.contribution_pct is None for row in segments)


@pytest.mark.parametrize(("metric", "dimension"), [("cvr", "category"), ("aov", "region_id"), ("paid_roas", "region_id")])
def test_ratio_dimension_contributions_use_the_overall_denominator(
    paired_replay: Path, metric: str, dimension: str
) -> None:
    db = paired_replay / REPLAY_DB
    day, baseline_day = TRAFFIC_DROP_DATE, TRAFFIC_DROP_DATE - timedelta(weeks=1)
    current_metric = detect_anomaly(db, metric, day).current_value
    assert current_metric is not None
    rows, evidence = rank_dimension_contribution(db, day, dimension, metric_name=metric)
    assert evidence.execution_status == "success", evidence.error_message
    assert baseline_day.isoformat() in evidence.comparison_window["baseline_dates"]
    assert fsum(row.current_val for row in rows) == pytest.approx(current_metric * (100 if metric == "cvr" else 1))
    assert fsum(row.contribution_pct for row in rows) == pytest.approx(1.0)


def test_closed_baseline_excludes_the_delayed_thursday(paired_replay: Path) -> None:
    target = ORDER_DELAY_DATE + timedelta(weeks=1)
    clean = compute_closed_attribution_baseline(paired_replay / BASELINE_DB, target)
    replay = compute_closed_attribution_baseline(paired_replay / REPLAY_DB, target)
    assert len(clean.history_dates) == 6
    assert replay.history_dates == tuple(day for day in clean.history_dates if day != ORDER_DELAY_DATE)


def test_attribution_stops_before_querying_a_dq_blocked_target(paired_replay: Path) -> None:
    db = paired_replay / REPLAY_DB
    result, evidence = decompose_gmv_shapley(db, ORDER_DELAY_DATE)
    rows, ranking_evidence = rank_dimension_contribution(db, ORDER_DELAY_DATE, "channel_id")
    assert result is None and rows == []
    for blocked in (evidence, ranking_evidence):
        assert blocked.execution_status == "error"
        assert blocked.sql_query is None
        assert "fact_orders" in blocked.error_message
        assert "delayed" in blocked.error_message


def test_closed_baseline_requires_at_least_four_clean_weekdays(paired_replay: Path) -> None:
    with pytest.raises(AttributionUnavailable, match="Only 3 eligible"):
        compute_closed_attribution_baseline(paired_replay / REPLAY_DB, START_DATE + timedelta(weeks=3))


def test_gmv_shapley_leaves_aov_undefined_for_zero_valid_orders(paired_replay: Path, tmp_path: Path) -> None:
    db = tmp_path / "zero-valid-orders.duckdb"
    copyfile(paired_replay / REPLAY_DB, db)
    with duckdb.connect(str(db)) as conn:
        conn.execute("UPDATE fact_orders SET is_test_account = TRUE WHERE order_date = ?", [TRAFFIC_DROP_DATE])
    result, evidence = decompose_gmv_shapley(db, TRAFFIC_DROP_DATE)
    assert result is None
    assert evidence.summary_metrics["error_code"] == "insufficient_evidence"
    assert "positive sessions and valid orders" in evidence.error_message


def test_two_proportion_z_accepts_four_expectations_exactly_at_five() -> None:
    result = run_significance_test("proportion", (5, 10), (5, 10))
    assert result.expected_counts == (5, 5, 5, 5)
    assert result.test_method == "two_proportion_z"
    assert result.p_value == 1
    assert not result.is_significant


def test_sparse_proportion_falls_back_to_fisher_with_twenty_sessions_each() -> None:
    result = run_significance_test("proportion", (0, 20), (4, 20))
    assert min(result.expected_counts) < 5
    assert result.test_method == "fisher_exact"
    assert result.p_value == pytest.approx(fisher_exact([[0, 20], [4, 16]]).pvalue)


@pytest.mark.parametrize(("current", "baseline"), [((0, 19), (4, 20)), ((0, 0), (4, 20))])
def test_small_sparse_samples_cannot_use_fisher(current: tuple[int, int], baseline: tuple[int, int]) -> None:
    result = run_significance_test("proportion", current, baseline)
    assert result.test_method == "insufficient_sample"
    assert result.p_value is None
    assert not result.is_significant


def test_welch_matches_scipy_for_unequal_sample_sizes_and_variances() -> None:
    current, baseline = list(range(100, 120)), list(range(80, 125, 2))
    result = run_significance_test("welch", current, baseline)
    assert result.test_method == "welch_t"
    assert (result.current_n, result.baseline_n) == (20, 23)
    assert result.p_value == pytest.approx(ttest_ind(current, baseline, equal_var=False).pvalue)


@pytest.mark.parametrize("current", [[1.0] * 19, [1.0] * 20])
def test_welch_leaves_small_or_degenerate_samples_untested(current: list[float]) -> None:
    result = run_significance_test("welch", current, [1.0] * 20)
    assert result.test_method == "insufficient_sample"
    assert result.p_value is None
