"""Verify the paired synthetic signal and isolation for the complete replay."""

from datetime import date
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

import duckdb
import pytest

from data.generate_data import BASELINE_DB, GROUND_TRUTH_PATH, REPLAY_DB, SCENARIO_DATES, generate_fixtures
from src.agent import nodes
from src.agent.graph import run_diagnosis
from src.contracts.schemas import DiagnosisRequest
from src.monitoring.dq_checks import run_dq_gate

ROOT = Path(__file__).resolve().parents[1]
TABLE_DATES = {
    "fact_traffic": "date",
    "fact_ad_spend": "date",
    "fact_orders": "order_date",
    "data_refresh_log": "data_date",
    "dim_channel": None,
    "dim_region": None,
    "dim_product": None,
    "metric_definitions": None,
}


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "data.generate_data", *args], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )


@pytest.fixture(scope="module")
def full8(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("full8-fixtures") / "paired"
    run = _cli("--scenario-set", "full8", "--output-dir", str(output))
    assert run.returncode == 0, run.stderr
    assert "full8.duckdb" in run.stdout
    return output


def _labels(root: Path) -> dict[str, Any]:
    return json.loads((root / GROUND_TRUTH_PATH).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cases(full8: Path) -> dict[str, Any]:
    return {entry["scenario_id"]: entry for entry in _labels(full8)["scenarios"]}


def _open(path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=True, config={"threads": "2"})


def _assert_same_rows(
    left: duckdb.DuckDBPyConnection, right: duckdb.DuckDBPyConnection, query: str,
    bindings: Sequence[object] = (),
) -> None:
    left.execute(query, bindings)
    right.execute(query, bindings)
    while rows := left.fetchmany(512):
        assert right.fetchmany(512) == rows, query
    assert right.fetchmany(512) == [], query


def _assert_same_replay_rows(
    left: duckdb.DuckDBPyConnection, right: duckdb.DuckDBPyConnection, *,
    dates: Sequence[date] = (), exclude: bool = False,
) -> None:
    for table, column in TABLE_DATES.items():
        if column and dates:
            placeholders = ", ".join("?" for _ in dates)
            match = "NOT IN" if exclude else "IN"
            _assert_same_rows(left, right, f"SELECT * FROM {table} WHERE {column} {match} ({placeholders}) ORDER BY ALL", dates)
        else:
            _assert_same_rows(left, right, f"SELECT * FROM {table} ORDER BY ALL")


def test_full8_has_frozen_dates_and_changes_only_injection_partitions(
    full8: Path, cases: dict[str, Any],
) -> None:
    assert _labels(full8)["scenario_set"] == "full8"
    assert [(key, case["target_date"]) for key, case in cases.items()] == [
        ("S1", "2026-10-20"), ("S2", "2026-10-28"), ("S3", "2026-11-07"), ("S4", "2026-11-13"),
        ("S5", "2026-11-16"), ("S6", "2026-11-19"), ("S7", "2026-11-23"), ("S8", "2026-11-29"),
    ]
    with _open(full8 / BASELINE_DB) as baseline, _open(full8 / "full8.duckdb") as replay:
        dates = [day for key, day in SCENARIO_DATES.items() if key != "S8"]
        _assert_same_replay_rows(baseline, replay, dates=dates, exclude=True)
        assert replay.execute("SELECT COUNT(DISTINCT date) FROM fact_traffic").fetchone() == (90,)
        assert {table for (table,) in replay.execute("SHOW TABLES").fetchall()} == set(TABLE_DATES)


def test_s1_and_s6_match_the_slice1_replay(full8: Path, cases: dict[str, Any], tmp_path: Path) -> None:
    original = generate_fixtures(tmp_path / "slice1")
    days = [SCENARIO_DATES["S1"], SCENARIO_DATES["S6"]]
    with _open(original / REPLAY_DB) as slice1, _open(full8 / "full8.duckdb") as full:
        _assert_same_replay_rows(slice1, full, dates=days)
    assert [cases[key] for key in ("S1", "S6")] == _labels(original)["scenarios"]
    assert cases["S1"]["observed"]["gmv_cny"] == 49378
    assert cases["S6"]["loaded_order_rows"] == 170 and cases["S6"]["expected_order_rows"] == 487
    result = run_dq_gate(full8 / "full8.duckdb", SCENARIO_DATES["S6"])
    assert not result["dq_passed"]
    assert result["table_checks"]["fact_orders"]["refresh_status"] == "delayed"


def test_s2_halves_east_cvr_with_unchanged_traffic_and_order_prices(
    full8: Path, cases: dict[str, Any],
) -> None:
    day = SCENARIO_DATES["S2"]
    before, after = (cases["S2"][key]["east"] for key in ("baseline", "observed"))
    assert before["sessions"] == after["sessions"]
    assert after["cvr"] / before["cvr"] == pytest.approx(0.5, abs=0.02)
    assert after["aov_cny"] / before["aov_cny"] == pytest.approx(1, abs=0.08)
    assert cases["S2"]["observed"]["overall"]["gmv_cny"] < cases["S2"]["baseline"]["overall"]["gmv_cny"]
    with _open(full8 / BASELINE_DB) as clean, _open(full8 / "full8.duckdb") as replay:
        for table in ("fact_traffic", "fact_ad_spend"):
            _assert_same_rows(clean, replay, f"SELECT * FROM {table} WHERE date = ? ORDER BY ALL", [day])
        _assert_same_rows(clean, replay, "SELECT * FROM fact_orders WHERE order_date = ? AND region_id <> 'east' ORDER BY ALL", [day])
        query = "SELECT * FROM fact_orders WHERE order_date = ? AND region_id = 'east'"
        clean_orders = set(clean.execute(query, [day]).fetchall())
        replay_orders = set(replay.execute(query, [day]).fetchall())
        assert replay_orders < clean_orders
    assert run_dq_gate(full8 / "full8.duckdb", day)["dq_passed"]


def test_s3_stockout_changes_electronics_aov_while_preserving_conversion(
    full8: Path, cases: dict[str, Any],
) -> None:
    case = cases["S3"]
    before, after = (case[key]["electronics"] for key in ("baseline", "observed"))
    assert before["sessions"] == after["sessions"]
    assert before["valid_orders"] == after["valid_orders"] and before["cvr"] == after["cvr"]
    assert after["aov_cny"] / before["aov_cny"] == pytest.approx(0.65, abs=0.04)
    day = SCENARIO_DATES["S3"]
    with _open(full8 / BASELINE_DB) as clean, _open(full8 / "full8.duckdb") as replay:
        _assert_same_rows(clean, replay, "SELECT * FROM fact_traffic WHERE date = ? ORDER BY ALL", [day])
        _assert_same_rows(clean, replay, "SELECT * EXCLUDE (sku_id, order_amount) FROM fact_orders WHERE order_date = ? ORDER BY ALL", [day])
        _assert_same_rows(clean, replay, """
            SELECT o.* FROM fact_orders AS o JOIN dim_product AS p USING (sku_id)
            WHERE order_date = ? AND p.category <> 'electronics' ORDER BY ALL
        """, [day])
        assert replay.execute("""
            SELECT DISTINCT p.unit_price, o.order_amount = p.unit_price * o.quantity
            FROM fact_orders AS o JOIN dim_product AS p USING (sku_id)
            WHERE order_date = ? AND p.category = 'electronics'
        """, [day]).fetchall() == [(200, True)]
    assert run_dq_gate(full8 / "full8.duckdb", day)["dq_passed"]


def test_s4_injects_both_traffic_shifts_and_preserves_funnel_grain(
    full8: Path, cases: dict[str, Any],
) -> None:
    case = cases["S4"]
    before, after = case["baseline"], case["observed"]
    for channel, factor in (("social_kol", 1.45), ("paid_search", 0.75)):
        assert after[channel]["sessions"] / before[channel]["sessions"] == pytest.approx(factor, abs=0.003)
    assert after["overall"]["gmv_cny"] == 61574 and before["overall"]["gmv_cny"] == 60651
    day = SCENARIO_DATES["S4"]
    with _open(full8 / BASELINE_DB) as clean, _open(full8 / "full8.duckdb") as replay:
        for table, column in (("fact_traffic", "date"), ("fact_ad_spend", "date"), ("fact_orders", "order_date")):
            _assert_same_rows(clean, replay, f"""
                SELECT * FROM {table} WHERE {column} = ? AND channel_id NOT IN ('paid_search', 'social_kol')
                ORDER BY ALL
            """, [day])
        assert replay.execute("""
            WITH traffic AS (
                SELECT date, channel_id, region_id, SUM(sessions) AS sessions
                FROM fact_traffic GROUP BY date, channel_id, region_id
            )
            SELECT COUNT(*) FROM fact_ad_spend AS a LEFT JOIN traffic USING (date, channel_id, region_id)
            WHERE a.date = ? AND (sessions IS NULL OR sessions <> ROUND(a.clicks * 0.80))
        """, [day]).fetchone() == (0,)
    assert run_dq_gate(full8 / "full8.duckdb", day)["dq_passed"]


def test_s5_raises_only_paid_search_cpc_and_reduces_roas(
    full8: Path, cases: dict[str, Any],
) -> None:
    case = cases["S5"]
    before, after = (case[key]["paid_search"] for key in ("baseline", "observed"))
    assert before["clicks"] == after["clicks"] and before["paid_gmv_cny"] == after["paid_gmv_cny"]
    assert after["cpc_cny"] / before["cpc_cny"] == pytest.approx(1.85, abs=0.0001)
    assert after["paid_roas"] / before["paid_roas"] == pytest.approx(1 / 1.85, abs=0.0001)
    assert case["observed"]["overall"]["paid_roas"] < case["baseline"]["overall"]["paid_roas"]
    day = SCENARIO_DATES["S5"]
    with _open(full8 / BASELINE_DB) as clean, _open(full8 / "full8.duckdb") as replay:
        _assert_same_rows(clean, replay, "SELECT * FROM fact_traffic WHERE date = ? ORDER BY ALL", [day])
        _assert_same_rows(clean, replay, "SELECT * FROM fact_orders WHERE order_date = ? ORDER BY ALL", [day])
        _assert_same_rows(clean, replay, "SELECT * EXCLUDE ad_spend FROM fact_ad_spend WHERE date = ? ORDER BY ALL", [day])
        _assert_same_rows(clean, replay, "SELECT * FROM fact_ad_spend WHERE date = ? AND channel_id <> 'paid_search' ORDER BY ALL", [day])
    assert run_dq_gate(full8 / "full8.duckdb", day)["dq_passed"]


def test_s7_duplicate_ids_halt_the_graph_before_any_diagnosis(
    full8: Path, cases: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = cases["S7"]
    database = full8 / "full8.duckdb"
    day = SCENARIO_DATES["S7"]
    baseline, inflated = (case[key]["overall"]["gmv_cny"] for key in ("baseline", "observed"))
    assert inflated / baseline == pytest.approx(1.90, abs=0.006)
    dq = run_dq_gate(database, day)
    assert not dq["dq_passed"]
    assert dq["table_checks"]["fact_orders"]["refresh_status"] == "ready"
    assert dq["table_checks"]["fact_orders"]["duplicate_rows"] == case["duplicate_order_rows"] > 0
    assert [issue["check"] for issue in dq["failed_checks"]] == ["duplicate_order_id"]

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("S7 must stop before semantics, SQL or attribution")

    for name in ("SemanticRetriever", "decompose_gmv_shapley", "rank_dimension_contribution"):
        monkeypatch.setattr(nodes, name, forbidden)
    monkeypatch.setattr(nodes.SafeSQLExecutor, "execute", forbidden)
    monkeypatch.setattr(nodes.DeterministicPlanner, "plan", forbidden)
    report = run_diagnosis(database, DiagnosisRequest(
        request_id="duplicate-block", trigger_source="manual_query", metric_name="gmv", target_date=day.isoformat(),
    ))
    assert report.status == "halted_dq_issue" and report.validation_passed
    assert report.metric_decomposition is None and report.top_contributors == []
    assert [item.tool_name for item in report.evidence_list] == ["dq_gate"]


def test_s8_remains_an_unmodified_sunday_control(full8: Path, cases: dict[str, Any]) -> None:
    s8 = cases["S8"]
    assert s8["injected"] is False and s8["expected_alert"] is False
    assert s8["baseline"] == s8["observed"]
    day = SCENARIO_DATES["S8"]
    with _open(full8 / BASELINE_DB) as clean, _open(full8 / "full8.duckdb") as replay:
        _assert_same_replay_rows(clean, replay, dates=[day])
    assert run_dq_gate(full8 / "full8.duckdb", day)["dq_passed"]


def test_clean_mode_has_identical_facts_and_no_scenario_labels(tmp_path: Path, full8: Path) -> None:
    output = tmp_path / "clean"
    run = _cli("--scenario-set", "clean", "--output-dir", str(output))
    assert run.returncode == 0, run.stderr
    assert _labels(output)["scenarios"] == []
    with _open(output / BASELINE_DB) as paired, _open(output / "clean.duckdb") as clean, _open(full8 / BASELINE_DB) as reference:
        _assert_same_replay_rows(paired, clean)
        _assert_same_replay_rows(reference, clean)


@pytest.mark.parametrize("scenario", ["S2", "S7", "S8"])
def test_single_replay_changes_only_its_target_day(
    tmp_path: Path, full8: Path, scenario: str,
) -> None:
    output = tmp_path / scenario
    run = _cli("--scenario-set", "single", "--scenario", scenario, "--output-dir", str(output))
    assert run.returncode == 0, run.stderr
    assert [case["scenario_id"] for case in _labels(output)["scenarios"]] == [scenario]
    target = SCENARIO_DATES[scenario]
    with (
        _open(output / BASELINE_DB) as clean,
        _open(output / f"single-{scenario}.duckdb") as isolated,
        _open(full8 / "full8.duckdb") as continuous,
    ):
        _assert_same_replay_rows(clean, isolated, dates=[target], exclude=True)
        _assert_same_replay_rows(continuous, isolated, dates=[target])


@pytest.mark.parametrize("mode", [("single",), ("full8", "--scenario", "S2")])
def test_cli_rejects_missing_or_conflicting_scenario_selection(
    tmp_path: Path, mode: tuple[str, ...],
) -> None:
    output = tmp_path / "invalid"
    run = _cli("--scenario-set", *mode, "--output-dir", str(output))
    assert run.returncode == 2
    assert "--scenario" in run.stderr
    assert not output.exists()


def test_full8_can_reproduce_rows_and_labels(full8: Path, tmp_path: Path) -> None:
    regenerated = generate_fixtures(tmp_path / "repeat", scenario_set="full8")
    for filename in (BASELINE_DB, "full8.duckdb"):
        with _open(full8 / filename) as first, _open(regenerated / filename) as second:
            _assert_same_replay_rows(first, second)
    assert (full8 / GROUND_TRUTH_PATH).read_bytes() == (regenerated / GROUND_TRUTH_PATH).read_bytes()
