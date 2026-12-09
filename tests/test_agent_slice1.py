"""Replay the first slice with deterministic planners and no network credentials."""

from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request

import pytest

from data.generate_data import ORDER_DELAY_DATE, REPLAY_DB, TRAFFIC_DROP_DATE, generate_fixtures
from src.agent import nodes, prompts
from src.agent.graph import build_graph, render_markdown, run_diagnosis
from src.agent.prompts import MAX_STEPS, DeterministicPlanner, OpenAICompatiblePlanner, PlanStep, ReportNarrative
from src.contracts.schemas import AgentState, DiagnosisReport, DiagnosisRequest
from src.monitoring.anomaly_detector import detect_anomaly
from src.validation.evidence_checker import validate_diagnosis_report


@pytest.fixture(scope="module")
def replay_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generate_fixtures(tmp_path_factory.mktemp("graph-slice1") / "paired") / REPLAY_DB


@pytest.fixture(scope="module")
def alert_request(replay_db: Path) -> DiagnosisRequest:
    request = detect_anomaly(replay_db, "gmv", TRAFFIC_DROP_DATE).to_diagnosis_request()
    assert request is not None and request.anomaly_event is not None
    return request


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_http(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Slice tests must not make real model requests.")

    monkeypatch.setattr(prompts, "urlopen", unexpected_http)


def test_day_50_alert_to_validated_spend_and_attribution(
    replay_db: Path, alert_request: DiagnosisRequest,
) -> None:
    graph = build_graph(replay_db)
    state = graph.invoke({"request": alert_request})
    report = state["draft_report"]
    assert report.status == "completed" and report.validation_passed
    assert state["validation_errors"] == []
    assert report.event_id == alert_request.anomaly_event.event_id
    assert state["plan_steps"] == ["shapley", "rank_dimension", "ad_spend"]
    assert report.monitoring_baseline == 57392 and report.attribution_baseline == 58616
    result = report.metric_decomposition
    assert result is not None and result.traffic_effect < 0
    assert result.total_delta == -9238 and result.traffic_effect / result.total_delta > 0.8
    leader = report.top_contributors[0]
    assert leader.segment == "paid_feed" and leader.contribution_pct > 1
    assert any(item.contribution_pct < 0 for item in report.top_contributors)
    assert leader.is_significant

    evidence = {item.evidence_id: item for item in report.evidence_list}
    assert evidence[result.evidence_id].summary_metrics["traffic_effect"] == result.traffic_effect
    assert evidence[leader.evidence_id].parameters["significance_target"] == "traffic_share"
    assert "访问占比检验（traffic_share" in report.executive_summary
    spend = next(item for item in evidence.values() if item.parameters.get("purpose") == "ad_spend")
    assert spend.tool_name == "safe_sql" and spend.execution_status == "success"
    assert spend.sql_query and "fact_ad_spend" in spend.sql_query
    assert spend.filters_applied["channel_id"] == leader.segment
    assert spend.summary_metrics["current_ad_spend"] == 2364.25
    assert spend.summary_metrics["baseline_ad_spend"] > spend.summary_metrics["current_ad_spend"]
    assert spend.summary_metrics["ad_spend_delta"] < 0
    assert f"[{spend.evidence_id}]" in report.executive_summary
    assert "正向因素合计抵消 6,341.91 元" in report.executive_summary
    assert validate_diagnosis_report(DiagnosisReport.model_validate_json(report.model_dump_json())) == (True, [])
    assert "fact_ad_spend" in render_markdown(report)

    changed = spend.model_copy(update={"summary_metrics": {**spend.summary_metrics, "current_ad_spend": 0}})
    tampered = report.model_copy(update={
        "evidence_list": [changed if record.evidence_id == spend.evidence_id else record for record in report.evidence_list],
    })
    valid, errors = validate_diagnosis_report(tampered)
    assert not valid and any("Ad-spend current_ad_spend" in error for error in errors)


def test_day_80_dq_halts_without_planning_sql_or_attribution(
    replay_db: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_call(*_args: object, **_kwargs: object) -> None:
        pytest.fail("A DQ-blocked request reached a diagnostic node.")

    for name in ("SemanticRetriever", "decompose_gmv_shapley", "rank_dimension_contribution"):
        monkeypatch.setattr(nodes, name, unexpected_call)
    monkeypatch.setattr(nodes.SafeSQLExecutor, "execute", unexpected_call)
    monkeypatch.setattr(DeterministicPlanner, "plan", unexpected_call)
    monkeypatch.setattr(DeterministicPlanner, "compose", unexpected_call)

    request = DiagnosisRequest(
        request_id="manual-day80", trigger_source="manual_query", metric_name="gmv",
        target_date=ORDER_DELAY_DATE.isoformat(),
    )
    report = run_diagnosis(replay_db, request)
    assert report.status == "halted_dq_issue" and report.validation_passed
    assert report.metric_decomposition is None and report.top_contributors == []
    assert report.monitoring_baseline is None and report.attribution_baseline is None
    assert [source.tool_name for source in report.evidence_list] == ["dq_gate"]
    dq = report.evidence_list[0]
    assert dq.summary_metrics["fact_orders.actual_rows"] == 170
    assert dq.summary_metrics["fact_orders.expected_min_rows"] == 487
    assert "delayed" in report.executive_summary
    assert "170" in report.executive_summary and "487" in report.executive_summary
    assert detect_anomaly(replay_db, "gmv", ORDER_DELAY_DATE).detector_status == "halted_dq_issue"


class RepairPlanner(DeterministicPlanner):
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.sql_feedback: list[str | None] = []

    def plan(self, state: AgentState) -> PlanStep:
        decision = super().plan(state)
        if decision.tool == "ad_spend":
            self.sql_feedback.append(state.get("last_error"))
            if len(self.sql_feedback) <= self.failures:
                return PlanStep(tool="ad_spend", sql="SELEC ad_spend FROM fact_ad_spend")
        return decision


def test_sql_error_reaches_the_planner_and_one_correction_recovers(
    replay_db: Path, alert_request: DiagnosisRequest,
) -> None:
    planner = RepairPlanner(failures=1)
    state = build_graph(replay_db, planner=planner).invoke({"request": alert_request})
    report = state["draft_report"]
    assert report.status == "completed" and report.validation_passed
    assert state["sql_retry_count"] == 1
    assert state["current_step"] == 4
    sql = [item for item in report.evidence_list if item.tool_name == "safe_sql"]
    assert [item.execution_status for item in sql] == ["error", "success"]
    assert sql[0].summary_metrics["error_code"] == "sql_rejected"
    assert planner.sql_feedback == [None, sql[0].error_message]


def test_sql_stops_after_initial_failure_and_three_failed_corrections(
    replay_db: Path, alert_request: DiagnosisRequest,
) -> None:
    planner = RepairPlanner(failures=10)
    state = build_graph(replay_db, planner=planner).invoke({"request": alert_request})
    report = state["draft_report"]
    assert report.status == "failed_max_retries" and report.validation_passed
    assert report.metric_decomposition is None and report.top_contributors == []
    assert report.confidence_level == "low"
    assert state["sql_retry_count"] == 3 and state["current_step"] == MAX_STEPS
    sql = [item for item in report.evidence_list if item.tool_name == "safe_sql"]
    assert len(sql) == 4 and all(item.execution_status == "error" for item in sql)
    assert planner.sql_feedback == [None, *[item.error_message for item in sql[:-1]]]


def test_step_budget_applies_when_a_planner_keeps_requesting_tools(replay_db: Path) -> None:
    class RepeatingPlanner(DeterministicPlanner):
        def plan(self, state: AgentState) -> PlanStep:
            return PlanStep(tool="rank_dimension", dimension="channel_id")

    request = DiagnosisRequest(
        request_id="budget", trigger_source="manual_query", metric_name="traffic",
        target_date=TRAFFIC_DROP_DATE.isoformat(),
    )
    state = build_graph(replay_db, planner=RepeatingPlanner()).invoke({"request": request})
    assert state["current_step"] == MAX_STEPS == len(state["plan_steps"])
    assert state["sql_retry_count"] == 0


def test_bad_model_narration_downgrades_the_report(replay_db: Path, alert_request: DiagnosisRequest) -> None:
    class UnreliableNarrator(DeterministicPlanner):
        def compose(self, findings: str) -> ReportNarrative:
            return ReportNarrative(
                executive_summary="已证明是唯一根因，收入变化 999999 元。",
                unverified_hypotheses=["复查原始记录。"],
            )

    state = build_graph(replay_db, planner=UnreliableNarrator()).invoke({"request": alert_request})
    report = state["draft_report"]
    assert report.status == "insufficient_evidence" and report.confidence_level == "low"
    assert not report.validation_passed and report.metric_decomposition is None
    assert not report.top_contributors
    assert any("Quantitative prose" in error for error in state["validation_errors"])


def test_openai_compatible_adapter_plans_and_composes_with_mocked_transport(
    replay_db: Path, alert_request: DiagnosisRequest, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_http(request: Request, *, timeout: float) -> BytesIO:
        assert request.full_url == "https://model.invalid/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer offline-fixture"
        assert timeout == 20
        body = json.loads(request.data)
        assert body["model"] == "demo-model"
        assert body["response_format"] == {"type": "json_object"}
        payload = json.loads(body["messages"][1]["content"])
        calls.append(payload)
        if "verified_findings" in payload:
            assert "traffic_share" in payload["verified_findings"]
            output = {"executive_summary": "流量变动与成交额变动同时出现。", "unverified_hypotheses": ["核查投放日志。"]}
        else:
            steps = payload["steps_already_taken"]
            if not steps:
                output = {"tool": "shapley"}
            elif steps == ["shapley"]:
                output = {"tool": "rank_dimension", "dimension": "channel_id"}
            elif steps == ["shapley", "rank_dimension"]:
                assert payload["leading_channel"] == "paid_feed"
                output = {"tool": "ad_spend", "sql": payload["ad_spend_query"]}
            else:
                output = {"tool": "finish"}
        return BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(output)}}]}).encode())

    monkeypatch.setattr(prompts, "urlopen", fake_http)
    planner = OpenAICompatiblePlanner(
        model="demo-model", api_key="offline-fixture", base_url="https://model.invalid/v1",
    )
    report = run_diagnosis(replay_db, alert_request, planner=planner)
    assert report.status == "completed" and report.validation_passed
    assert len(calls) == 5
    assert report.unverified_hypotheses == ["核查投放日志。"]
