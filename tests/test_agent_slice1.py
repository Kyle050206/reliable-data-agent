"""Replay the first slice with deterministic planners and no network credentials."""

from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from data.generate_data import ORDER_DELAY_DATE, REPLAY_DB, TRAFFIC_DROP_DATE, generate_fixtures
from src.agent import graph, nodes, prompts
from src.agent.graph import build_graph, render_markdown, run_diagnosis
from src.agent.prompts import MAX_STEPS, DeterministicPlanner, OpenAICompatiblePlanner, PlanStep, ReportNarrative
from src.contracts.schemas import AgentState, DiagnosisReport, DiagnosisRequest
from src.monitoring.anomaly_detector import detect_anomaly
from src.validation.evidence_checker import validate_diagnosis_report

FIXTURE_KEY = "offline-fixture"
MODEL_ENDPOINT = "https://model.invalid/v1"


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


def _mock_model(
    monkeypatch: pytest.MonkeyPatch, *, model: str = "gpt-6-luna", repair_sql: bool = False,
    failure: str | None = None,
) -> list[dict]:
    calls = []

    def fake_http(request: Request, *, timeout: float) -> BytesIO:
        assert request.full_url == f"{MODEL_ENDPOINT}/chat/completions"
        assert request.get_header("Authorization") == f"Bearer {FIXTURE_KEY}"
        assert timeout == 20
        body = json.loads(request.data)
        assert body["model"] == model
        payload = json.loads(body["messages"][1]["content"])
        calls.append(payload)
        number = len(calls)
        if "qualitative_findings" in payload:
            assert body["response_format"] == {"type": "json_object"}
            facts = payload["qualitative_findings"]
            assert set(payload) == {"qualitative_findings"}
            assert "成交额下降的主导贡献因素为流量" in facts
            assert "转化率和客单价的贡献方向为正向" in facts
            assert "paid_feed 的广告花费下降" in facts
            assert "traffic_share" in facts
            assert not any(character.isdigit() for character in facts)
            if failure == "synthesize_http":
                raise HTTPError(request.full_url, 503, f"Authorization: Bearer {FIXTURE_KEY}", None, None)
            output = {"executive_summary": "流量变动与成交额变动同时出现。", "unverified_hypotheses": ["核查投放日志。"]}
            if failure == "synthesize_schema":
                output = {"executive_summary": FIXTURE_KEY}
            if failure == "synthesize_quantitative":
                output["executive_summary"] = f"与前 6 个合格周二相比，成交额下降。{FIXTURE_KEY}" + "待核查记录" * 60
                output["unverified_hypotheses"] = [f"核查投放日志。Authorization: Bearer {FIXTURE_KEY}"]
        else:
            response_format = body["response_format"]
            assert response_format["type"] == "json_schema"
            assert response_format["json_schema"]["strict"] is True
            schema = response_format["json_schema"]["schema"]
            assert schema["additionalProperties"] is False
            assert set(schema["required"]) == {"tool", "dimension", "sql"}
            steps = payload["steps_already_taken"]
            if not steps:
                output = {"tool": "unknown", "sql": FIXTURE_KEY} if failure == "plan_schema" else {"tool": "shapley"}
            elif steps == ["shapley"]:
                output = {"tool": "rank_dimension", "dimension": "channel_id"}
            elif steps == ["shapley", "rank_dimension"]:
                assert payload["leading_channel"] == "paid_feed"
                query = f"SELEC '{FIXTURE_KEY}'" if repair_sql else payload["ad_spend_query"]
                output = {"tool": "ad_spend", "sql": query}
            elif repair_sql and payload["last_error"]:
                assert payload["remaining_sql_retries"] == 3
                output = {"tool": "ad_spend", "sql": payload["ad_spend_query"]}
                if failure == "repair_format" and "format_correction" not in payload:
                    output["channels"] = [payload["leading_channel"]]
            else:
                output = {"tool": "finish"}
        return BytesIO(json.dumps({
            "choices": [{"message": {"content": json.dumps(output)}}],
            "usage": {
                "prompt_tokens": 100 + number,
                "completion_tokens": 10 + number,
                "total_tokens": 110 + number * 2,
                "prompt_tokens_details": {"cached_tokens": number * 2},
            },
        }).encode())

    monkeypatch.setattr(prompts, "urlopen", fake_http)
    return calls


def test_openai_compatible_adapter_plans_and_composes_with_mocked_transport(
    replay_db: Path, alert_request: DiagnosisRequest, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _mock_model(monkeypatch, model="demo-model")
    planner = OpenAICompatiblePlanner(
        model="demo-model", api_key=FIXTURE_KEY, base_url=MODEL_ENDPOINT,
    )
    report = run_diagnosis(replay_db, alert_request, planner=planner)
    assert report.status == "completed" and report.validation_passed
    assert len(calls) == 5
    assert report.unverified_hypotheses == ["核查投放日志。"]


@pytest.fixture
def cli_args(
    replay_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> list[str]:
    monkeypatch.setattr(graph, "REPORTS_ROOT", tmp_path / ".cache" / "datapilot" / "reports")
    monkeypatch.setattr(graph, "os", SimpleNamespace(environ={
        "OPENAI_API_KEY": FIXTURE_KEY, "OPENAI_BASE_URL": MODEL_ENDPOINT,
    }))
    return ["--db", str(replay_db), "--metric", "gmv", "--llm-model", "gpt-6-luna"]


def _read_saved_run(directory: Path) -> tuple[DiagnosisReport, dict]:
    assert {item.name for item in directory.iterdir()} == {"report.json", "report.md", "trace.json"}
    for path in directory.iterdir():
        content = path.read_text(encoding="utf-8")
        assert FIXTURE_KEY not in content and "Authorization" not in content
    report = DiagnosisReport.model_validate_json((directory / "report.json").read_text(encoding="utf-8"))
    trace = json.loads((directory / "trace.json").read_text(encoding="utf-8"))
    assert trace["status"] == report.status
    assert trace["validation_passed"] is report.validation_passed
    assert trace["elapsed_seconds"] >= 0
    return report, trace


def test_day_50_cli_saves_usage_report_and_tool_retries(
    cli_args: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    calls = _mock_model(monkeypatch, repair_sql=True)
    graph.main([*cli_args, "--date", TRAFFIC_DROP_DATE.isoformat(), "--auto"])

    directory, = graph.REPORTS_ROOT.iterdir()
    report, trace = _read_saved_run(directory)
    assert report.status == "completed" and report.validation_passed
    assert (directory / "report.md").read_text(encoding="utf-8").startswith("# DataPilot 诊断报告")
    assert TRAFFIC_DROP_DATE.isoformat() in directory.name and "gpt-6-luna" in directory.name
    assert len(calls) == trace["llm_call_count"] == trace["usage_reported_call_count"] == 6
    assert trace["prompt_tokens"] == 621
    assert trace["completion_tokens"] == 81
    assert trace["total_tokens"] == 702
    assert trace["cached_tokens"] == 42
    assert [item["phase"] for item in trace["llm_calls"]] == ["plan"] * 5 + ["synthesize"]
    assert all(item["success"] and item["elapsed_seconds"] >= 0 for item in trace["llm_calls"])
    assert trace["sql_retry_count"] == 1 and trace["validation_errors"] == []
    assert trace["format_retry_count"] == 0 and trace["planner_validation_errors"] == []
    first, retry = [item for item in trace["tool_calls"] if item["tool_name"] == "safe_sql"]
    assert first["is_retry"] is False and first["execution_status"] == "error"
    assert retry["is_retry"] is True and retry["execution_status"] == "success"
    assert retry["parameters"]["channel_id"] == "paid_feed"
    assert trace["fallback_used"] is False and trace["fallback_events"] == []
    assert report.metric_decomposition.total_delta == -9238.0
    assert f"[{report.metric_decomposition.evidence_id}]" in report.executive_summary
    summary = capsys.readouterr().out
    assert str(directory.resolve()) in summary
    assert "621 / 81 / 702" in summary
    assert "SQL 重试 1 次" in summary
    assert FIXTURE_KEY not in summary and "Authorization" not in summary


@pytest.mark.parametrize(
    ("failure", "call_error", "fallback_error", "expected_total", "reported_count"),
    [
        ("synthesize_schema", "ValidationError", "ValidationError", 580, 5),
        ("synthesize_http", "HTTPError", "PlannerUnavailable", 460, 4),
    ],
)
def test_day_50_cli_reports_actual_synthesis_fallback(
    cli_args: list[str], monkeypatch: pytest.MonkeyPatch, failure: str, call_error: str,
    fallback_error: str, expected_total: int, reported_count: int,
) -> None:
    _mock_model(monkeypatch, failure=failure)
    graph.main([*cli_args, "--date", TRAFFIC_DROP_DATE.isoformat(), "--auto"])

    directory, = graph.REPORTS_ROOT.iterdir()
    report, trace = _read_saved_run(directory)
    assert report.status == "completed" and report.validation_passed
    assert trace["llm_call_count"] == 5 and trace["usage_reported_call_count"] == reported_count
    assert trace["total_tokens"] == expected_total
    assert trace["fallback_used"] is True
    event, = trace["fallback_events"]
    assert event["phase"] == "synthesize" and event["exception_type"] == fallback_error
    assert event["reason"]
    last_call = trace["llm_calls"][-1]
    assert last_call["success"] is False and last_call["phase"] == "synthesize"
    assert last_call["error"]["exception_type"] == call_error


def test_failed_planning_is_visible_without_counting_it_as_a_fallback(
    cli_args: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_model(monkeypatch, failure="plan_schema")
    graph.main([*cli_args, "--date", TRAFFIC_DROP_DATE.isoformat(), "--auto"])
    directory, = graph.REPORTS_ROOT.iterdir()
    report, trace = _read_saved_run(directory)
    assert report.status == "insufficient_evidence"
    assert trace["llm_call_count"] == 2
    assert all(not item["success"] and item["phase"] == "plan" for item in trace["llm_calls"])
    assert trace["format_retry_count"] == 1 and trace["sql_retry_count"] == 0
    first, second = trace["planner_validation_errors"]
    assert first["step_id"] == second["step_id"] == 1
    assert (first["attempt"], second["attempt"]) == (1, 2)
    assert first["retry_attempted"] and not first["recovered"] and not second["retry_attempted"]
    assert all("[redacted]" in item["rejected_action"] for item in (first, second))
    assert trace["fallback_used"] is False and trace["fallback_events"] == []


def test_format_correction_does_not_spend_the_sql_retry_budget(
    cli_args: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _mock_model(monkeypatch, repair_sql=True, failure="repair_format")
    graph.main([*cli_args, "--date", TRAFFIC_DROP_DATE.isoformat(), "--auto"])
    directory, = graph.REPORTS_ROOT.iterdir()
    report, trace = _read_saved_run(directory)
    assert report.status == "completed" and report.validation_passed
    assert len(calls) == 7
    assert trace["format_retry_count"] == trace["sql_retry_count"] == 1
    event, = trace["planner_validation_errors"]
    assert event["recovered"] and event["extra_fields"] == ["channels"]
    correction, = [call for call in calls if "format_correction" in call]
    assert correction["last_error"] and correction["remaining_sql_retries"] == 3
    assert correction["format_correction"]["allowed_fields"] == ["tool", "dimension", "sql"]


def test_model_quantitative_prose_still_fails_the_final_evidence_gate(
    cli_args: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_model(monkeypatch, failure="synthesize_quantitative")
    graph.main([*cli_args, "--date", TRAFFIC_DROP_DATE.isoformat(), "--auto"])
    directory, = graph.REPORTS_ROOT.iterdir()
    report, trace = _read_saved_run(directory)
    assert report.status == "insufficient_evidence" and not report.validation_passed
    assert trace["validation_errors"] == ["Quantitative prose must come from verified evidence."]
    assert trace["llm_calls"][-1]["phase"] == "synthesize" and trace["llm_calls"][-1]["success"] is True
    assert trace["fallback_used"] is False
    assert report.metric_decomposition is None and report.top_contributors == []
    rejected, = trace["rejected_drafts"]
    assert rejected["executive_summary"].startswith("与前 6 个合格周二相比，成交额下降。[redacted]")
    assert len(rejected["executive_summary"]) == graph._REJECTED_FRAGMENT_LIMIT
    assert rejected["unverified_hypotheses"] == ["核查投放日志。[redacted header]"]
    assert "与前 6 个" not in report.executive_summary


def test_day_80_cli_saves_independent_runs_with_zero_calls(
    cli_args: list[str], capsys: pytest.CaptureFixture[str],
) -> None:
    args = [*cli_args, "--date", ORDER_DELAY_DATE.isoformat(), "--format", "json"]
    for _ in range(2):
        graph.main(args)
        capture = capsys.readouterr()
        assert json.loads(capture.out)["status"] == "halted_dq_issue"
        assert "LLM 调用 0 次" in capture.err

    directories = list(graph.REPORTS_ROOT.iterdir())
    assert len(directories) == 2
    for directory in directories:
        report, trace = _read_saved_run(directory)
        assert report.status == "halted_dq_issue" and report.validation_passed
        assert trace["trigger_source"] == "manual_query"
        assert trace["llm_call_count"] == trace["total_tokens"] == trace["sql_retry_count"] == 0
        assert trace["prompt_tokens"] == trace["completion_tokens"] == 0
        assert trace["llm_calls"] == [] and trace["fallback_used"] is False
        assert trace["format_retry_count"] == 0 and trace["planner_validation_errors"] == []
        assert [item["tool_name"] for item in trace["tool_calls"]] == ["dq_gate"]
