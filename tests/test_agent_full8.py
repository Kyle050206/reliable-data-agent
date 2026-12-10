"""Exercise the generic diagnosis workflow on development replays and shifted dimensions."""

from __future__ import annotations

from datetime import date
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from urllib.request import Request

import duckdb
import pytest

from data.generate_data import BASELINE_DB, SCENARIO_DATES, generate_fixtures
from src.agent import prompts
from src.agent.graph import build_graph, render_markdown, run_diagnosis
from src.agent.prompts import MAX_STEPS, DeterministicPlanner, OpenAICompatiblePlanner, PlanStep
from src.contracts.schemas import AgentState, DiagnosisReport, DiagnosisRequest, MetricName, ToolEvidence
from src.monitoring.anomaly_detector import detect_anomaly
from src.validation.evidence_checker import summarize_traffic_shift, validate_diagnosis_report


@pytest.fixture(scope="module")
def full_replay(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generate_fixtures(tmp_path_factory.mktemp("agent-full8") / "replay", seed=42, scenario_set="full8")


def manual(metric: MetricName, day: date) -> DiagnosisRequest:
    return DiagnosisRequest(request_id=f"manual-{metric}-{day}", metric_name=metric, target_date=day.isoformat(),
                            trigger_source="manual_query")


def evidence_of(report: DiagnosisReport, tool_name: str) -> ToolEvidence:
    evidence, = [item for item in report.evidence_list if item.tool_name == tool_name and item.execution_status == "success"]
    return evidence


@pytest.mark.parametrize(("case", "metric"), [("S1", "gmv"), ("S2", "cvr"), ("S3", "aov"), ("S4", "gmv"), ("S5", "paid_roas")])
def test_business_cases_use_generic_evidence(full_replay: Path, case: str, metric: MetricName) -> None:
    db = full_replay / "full8.duckdb"
    day = SCENARIO_DATES[case]
    request = detect_anomaly(db, metric, day).to_diagnosis_request() if case == "S1" else manual(metric, day)
    assert request is not None
    state = build_graph(db).invoke({"request": request})
    report = state["draft_report"]
    assert report.status == "completed" and report.validation_passed and not state["validation_errors"]
    assert state["current_step"] <= MAX_STEPS and state["sql_retry_count"] == 0
    scan = evidence_of(report, "dimension_scan")
    by_id = {item.evidence_id: item for item in report.evidence_list}
    ranks = [by_id[key] for key in scan.parameters["ranking_ids"]]
    assert all(item.comparison_window == scan.comparison_window for item in ranks)
    assert all(item.summary_metrics["adjusted_alpha"] == scan.summary_metrics["adjusted_alpha"] for item in ranks)
    lead = report.top_contributors[0]

    if case == "S1":
        assert lead.segment == "paid_feed"
        assert report.metric_decomposition.traffic_effect / report.metric_decomposition.total_delta > 0.8
        assert evidence_of(report, "safe_sql").summary_metrics["ad_spend_delta"] < 0
    elif case == "S2":
        assert (lead.dimension, lead.segment, lead.test_method) == ("region_id", "east", "two_proportion_z")
        assert lead.is_significant and lead.contribution_value < 0
        assert scan.summary_metrics["planned_test_count"] == 16
        row = by_id[lead.evidence_id].preview_rows[0]
        assert row["current_segment_cvr"] < row["baseline_segment_cvr"]
    elif case == "S3":
        assert (lead.dimension, lead.segment, lead.test_method) == ("category", "electronics", "welch_t")
        assert lead.is_significant and lead.contribution_value < 0
        sample = by_id[lead.evidence_id].preview_rows[0]
        assert sample["current_sample_n"] == 79 and sample["baseline_sample_n"] == 486
        assert by_id[lead.evidence_id].parameters["variance_ddof"] == 1
        assert sample["current_order_mean"] < sample["baseline_order_mean"]
    elif case == "S4":
        assert min(report.top_contributors, key=lambda item: item.contribution_value).segment == "organic_search"
        assert scan.parameters["traffic_targets"] == ["social_kol", "paid_search"]
        query = evidence_of(report, "safe_sql")
        assert query.parameters["channel_ids"] == scan.parameters["traffic_targets"]
        assert "fact_traffic" in query.sql_query and "fact_ad_spend" in query.sql_query
        up, down = summarize_traffic_shift(query)
        assert up["traffic_delta"] == pytest.approx(807.5) and down["traffic_delta"] == pytest.approx(-546.3333333333333)
        assert up["current_ad_spend"] > up["baseline_ad_spend"]
        assert down["current_ad_spend"] < down["baseline_ad_spend"]
        markdown = render_markdown(report)
        table_rows = [line for line in markdown.splitlines() if line.startswith("| `")]
        assert len(table_rows) == len(report.top_contributors) == 5
        assert [line.split("`")[1] for line in table_rows] == [item.segment for item in report.top_contributors]
        organic = next(line for line in table_rows if "`organic_search`" in line)
        assert "-2,481.83" in organic and f"`{lead.evidence_id}`" in organic
        assert "social_kol 的访问量相对历史日均变化 +807.5" in markdown
        assert "paid_search 的访问量相对历史日均变化 -546.3" in markdown
    else:
        assert report.metric_decomposition is None
        source = evidence_of(report, "paid_roas_decomposition")
        summary = source.summary_metrics
        assert summary["dominant_factor"] == "ad_spend" and summary["driver_channel"] == "paid_search"
        assert summary["baseline_roas"] == pytest.approx(4.124425321)
        assert summary["current_roas"] == pytest.approx(2.950966128)
        assert summary["paid_gmv_effect"] + summary["ad_spend_effect"] == pytest.approx(summary["total_delta"])
        assert sum(row["roas_effect"] for row in source.preview_rows) == pytest.approx(summary["total_delta"])
        driver = source.preview_rows[0]
        assert driver["ad_spend_delta_share"] > 0.9 and driver["current_cpc"] > driver["baseline_cpc"]
        assert "paid_search" in report.executive_summary and f"[{source.evidence_id}]" in report.executive_summary
        markdown = render_markdown(report)
        assert "## 描述性成本拆解（非统计假设检验）" in markdown
        assert f"`paid_search` 占总花费增量 **94.9%** [{source.evidence_id}]" in markdown
        rejected = report.model_copy(update={"validation_passed": False})
        assert "描述性成本拆解" not in render_markdown(rejected)


@pytest.mark.parametrize("case", ["S6", "S7"])
def test_full_replay_dq_blocks_all_agent_work(full_replay: Path, case: str) -> None:
    class UnreachablePlanner(DeterministicPlanner):
        def plan(self, state: AgentState) -> PlanStep:
            pytest.fail("The planner was called before a DQ halt.")

    report = run_diagnosis(full_replay / "full8.duckdb", manual("gmv", SCENARIO_DATES[case]), planner=UnreachablePlanner())
    assert report.status == "halted_dq_issue" and report.validation_passed
    assert [item.tool_name for item in report.evidence_list] == ["dq_gate"]
    assert report.metric_decomposition is None and not report.top_contributors


@pytest.mark.parametrize(("metric", "day", "dimension", "segment", "change"), [
    ("cvr", date(2026, 10, 29), "channel_id", "organic_search", "order_status = 'cancelled', paid_date = NULL"),
    ("aov", date(2026, 11, 8), "region_id", "central", "order_amount = order_amount * 0.2"),
])
def test_focus_follows_a_shift_to_another_dimension(
    full_replay: Path, tmp_path: Path, metric: MetricName, day: date, dimension: str, segment: str, change: str,
) -> None:
    db = tmp_path / "shift.duckdb"
    copyfile(full_replay / BASELINE_DB, db)
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            f"UPDATE fact_orders SET {change} WHERE paid_date = ? AND {dimension} = ? "
            "AND order_status = 'paid' AND is_test_account = FALSE",
            [day, segment],
        )
    report = run_diagnosis(db, manual(metric, day))
    assert report.status == "completed" and report.validation_passed
    scan = evidence_of(report, "dimension_scan")
    assert (scan.summary_metrics["focus_dimension"], scan.summary_metrics["focus_segment"]) == (dimension, segment)
    lead = report.top_contributors[0]
    assert lead.segment == segment and lead.is_significant and lead.contribution_value < 0


def test_welch_is_recomputed_even_when_report_and_evidence_agree(full_replay: Path) -> None:
    report = run_diagnosis(full_replay / "full8.duckdb", manual("aov", SCENARIO_DATES["S3"]))
    lead = report.top_contributors[0]
    source = next(item for item in report.evidence_list if item.evidence_id == lead.evidence_id)
    fake_p = 1e-8
    ranking = source.model_copy(update={"preview_rows": [{**source.preview_rows[0], "p_value": fake_p}, *source.preview_rows[1:]]})
    tampered = report.model_copy(update={
        "evidence_list": [ranking if item == source else item for item in report.evidence_list],
        "top_contributors": [lead.model_copy(update={"p_value": fake_p}), *report.top_contributors[1:]],
    })
    valid, errors = validate_diagnosis_report(tampered)
    assert not valid and any("Welch p-value" in error for error in errors)


def test_openai_adapter_receives_both_observed_targets(full_replay: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def fake_http(request: Request, **_kwargs: object) -> BytesIO:
        assert request.data is not None
        message = json.loads(request.data)["messages"][-1]
        payload = json.loads(message["content"])
        calls.append(payload)
        steps = payload.get("steps_already_taken")
        if steps is None:
            assert "social_kol 的访问量上升" in payload["qualitative_findings"]
            assert "paid_search 的访问量下降" in payload["qualitative_findings"]
            output = {"executive_summary": "渠道访问量呈反向变化。", "unverified_hypotheses": ["核查对应的投放记录。"]}
        elif not steps:
            output = {"tool": "shapley"}
        elif steps == ["shapley"]:
            output = {"tool": "rank_dimension"}
        elif steps == ["shapley", "rank_dimension"]:
            assert payload["traffic_targets"] == ["social_kol", "paid_search"]
            assert "fact_traffic" in payload["ad_spend_query"]
            output = {"tool": "ad_spend", "sql": payload["ad_spend_query"]}
        else:
            output = {"tool": "finish"}
        return BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(output)}}]}).encode())

    monkeypatch.setattr(prompts, "urlopen", fake_http)
    planner = OpenAICompatiblePlanner(model="offline-test", api_key="test-key", base_url="https://example.invalid/v1")
    report = run_diagnosis(full_replay / "full8.duckdb", manual("gmv", SCENARIO_DATES["S4"]), planner=planner)
    assert report.status == "completed" and report.validation_passed and len(calls) == 5


def test_dual_drill_retries_with_both_original_bindings(full_replay: Path) -> None:
    class RepairPair(DeterministicPlanner):
        def plan(self, state: AgentState) -> PlanStep:
            action = super().plan(state)
            if action.tool == "ad_spend" and not state["last_error"]:
                return PlanStep(tool="ad_spend", sql="SELEC sessions FROM fact_traffic")
            return action

    request = manual("gmv", SCENARIO_DATES["S4"])
    state = build_graph(full_replay / "full8.duckdb", planner=RepairPair()).invoke({"request": request})
    report = state["draft_report"]
    assert report.status == "completed" and report.validation_passed
    assert state["sql_retry_count"] == 1 and state["current_step"] == 4
    failed, succeeded = [item for item in report.evidence_list if item.parameters.get("purpose") == "traffic_shift"]
    assert (failed.execution_status, succeeded.execution_status) == ("error", "success")
    assert failed.parameters["bindings"] == succeeded.parameters["bindings"]
    assert succeeded.parameters["channel_ids"] == ["social_kol", "paid_search"]


def test_paid_roas_rejects_a_fabricated_factor(full_replay: Path) -> None:
    report = run_diagnosis(full_replay / "full8.duckdb", manual("paid_roas", SCENARIO_DATES["S5"]))
    paid = evidence_of(report, "paid_roas_decomposition")
    updated = paid.model_copy(update={"summary_metrics": {**paid.summary_metrics, "ad_spend_effect": 0.0}})
    altered = report.model_copy(update={"evidence_list": [updated if item == paid else item for item in report.evidence_list]})
    valid, errors = validate_diagnosis_report(altered)
    assert not valid and any("do not match the aligned inputs" in error for error in errors)
