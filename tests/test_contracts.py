from pathlib import Path
from typing import get_args

import pytest
import yaml
from langgraph.graph import StateGraph
from pydantic import ValidationError

from src.contracts.schemas import (
    AgentState,
    AnomalyEvent,
    Contributor,
    DiagnosisReport,
    DiagnosisRequest,
    MetricDecomposition,
    MetricName,
    ToolEvidence,
)


@pytest.fixture
def event_fields() -> dict:
    return {
        "event_id": "gmv-2026-10-20",
        "metric_name": "gmv",
        "target_date": "2026-10-20",
        "current_value": 850.0,
        "monitoring_baseline": 1000.0,
        "delta_pct": -0.15,
        "robust_z_score": -4.0,
        "detector_status": "alert",
        "severity": "medium",
    }


@pytest.fixture
def request_fields() -> dict:
    return {
        "request_id": "req-01",
        "trigger_source": "manual_query",
        "metric_name": "gmv",
        "target_date": "2026-10-20",
    }


@pytest.fixture
def evidence_fields() -> dict:
    return {
        "evidence_id": "ev-01",
        "step_id": 1,
        "tool_name": "gmv_decomposition",
        "parameters": {},
        "filters_applied": {"channel": "all"},
        "comparison_window": {
            "target_date": "2026-10-20",
            "baseline_dates": ["2026-10-13"],
        },
        "unit": "CNY",
        "summary_metrics": {"baseline_gmv": 1000.0, "current_gmv": 850.0},
        "execution_status": "success",
    }


@pytest.fixture
def report_fields() -> dict:
    return {
        "request_id": "req-01",
        "status": "completed",
        "dq_summary": {"passed": True},
        "executive_summary": "GMV declined.",
        "confidence_level": "medium",
        "unverified_hypotheses": ["Check changes in the campaign schedule."],
        "validation_passed": True,
    }


def test_registry_and_contract_accept_the_same_metrics() -> None:
    registry_path = Path(__file__).resolve().parents[1] / "configs" / "metrics.yaml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    assert set(get_args(MetricName)) == set(registry["metrics"])


def test_manual_request_has_no_required_event(request_fields: dict) -> None:
    request = DiagnosisRequest(**request_fields)
    assert request.anomaly_event is None
    assert DiagnosisRequest.model_validate_json(request.model_dump_json()) == request


def test_graph_accepts_state_with_only_an_initial_request(request_fields: dict) -> None:
    def pass_dq(_state: AgentState) -> dict[str, bool]:
        return {"dq_passed": True}

    graph = StateGraph(AgentState)
    graph.add_node("dq", pass_dq)
    graph.set_entry_point("dq")
    graph.set_finish_point("dq")
    state = graph.compile().invoke({"request": DiagnosisRequest(**request_fields)})
    assert state["dq_passed"] is True
    assert state["request"].request_id == "req-01"


@pytest.mark.parametrize("target_date", ["2026-02-29", "2026-9-1", "2026-W01-1"])
def test_request_rejects_invalid_calendar_date(request_fields: dict, target_date: str) -> None:
    with pytest.raises(ValidationError, match="target_date"):
        DiagnosisRequest(**(request_fields | {"target_date": target_date}))


def test_auto_request_requires_an_actionable_event(
    request_fields: dict, event_fields: dict
) -> None:
    auto_request = request_fields | {"trigger_source": "auto_monitor"}
    with pytest.raises(ValidationError, match="requires an actionable event"):
        DiagnosisRequest(**auto_request)

    normal = AnomalyEvent(**(event_fields | {"detector_status": "normal"}))
    with pytest.raises(ValidationError, match="requires an actionable event"):
        DiagnosisRequest(**auto_request, anomaly_event=normal)

    alert = AnomalyEvent(**event_fields)
    assert DiagnosisRequest(**auto_request, anomaly_event=alert).anomaly_event == alert


@pytest.mark.parametrize("mismatch", [{"target_date": "2026-10-21"}, {"metric_name": "cvr"}])
def test_request_checks_event_date_and_metric(
    request_fields: dict, event_fields: dict, mismatch: dict
) -> None:
    with pytest.raises(ValidationError, match="same metric and date"):
        DiagnosisRequest(**(request_fields | mismatch), anomaly_event=AnomalyEvent(**event_fields))


@pytest.mark.parametrize(("change", "actionable"), [(-0.08, True), (-0.079, False)])
def test_zero_mad_fallback_uses_the_relative_rule(
    event_fields: dict, change: float, actionable: bool
) -> None:
    values = {"detector_status": "mad_zero_fallback", "delta_pct": change, "robust_z_score": None}
    assert AnomalyEvent(**(event_fields | values)).is_actionable is actionable


def test_zero_baseline_requires_null_relative_change(event_fields: dict) -> None:
    fields = event_fields | {"monitoring_baseline": 0.0, "detector_status": "normal"}
    with pytest.raises(ValidationError, match="null for a zero monitoring baseline"):
        AnomalyEvent(**fields)
    assert AnomalyEvent(**(fields | {"delta_pct": None, "robust_z_score": None})).delta_pct is None


@pytest.mark.parametrize("bad_number", [float("nan"), float("inf")])
def test_event_rejects_non_finite_numbers(event_fields: dict, bad_number: float) -> None:
    with pytest.raises(ValidationError, match="finite number"):
        AnomalyEvent(**(event_fields | {"current_value": bad_number}))


def test_tool_evidence_caps_preview_rows(evidence_fields: dict) -> None:
    rows = [{"gmv": 850.0}] * 20
    assert len(ToolEvidence(**evidence_fields, preview_rows=rows).preview_rows) == 20
    with pytest.raises(ValidationError, match="preview_rows"):
        ToolEvidence(**evidence_fields, preview_rows=rows + [{}])


def test_tool_failure_requires_error_text(evidence_fields: dict) -> None:
    failure = evidence_fields | {"execution_status": "error"}
    with pytest.raises(ValidationError, match="error message is required"):
        ToolEvidence(**failure)
    assert ToolEvidence(**failure, error_message="Query timed out").execution_status == "error"


def test_completed_report_round_trips_with_anchored_baselines(
    report_fields: dict, evidence_fields: dict
) -> None:
    evidence = ToolEvidence(**evidence_fields)
    decomposition = MetricDecomposition(
        traffic_effect=-140.0,
        cvr_effect=-5.0,
        aov_effect=-5.0,
        total_delta=-150.0,
        baseline_gmv=1000.0,
        current_gmv=850.0,
        evidence_id=evidence.evidence_id,
    )
    contributor = Contributor(
        dimension="channel_id",
        segment="paid_feed",
        current_val=250.0,
        baseline_val=400.0,
        contribution_value=-150.0,
        contribution_pct=1.0,
        p_value=None,
        test_method="not_applicable",
        is_significant=False,
        evidence_id=evidence.evidence_id,
    )
    report = DiagnosisReport(
        **report_fields,
        evidence_list=[evidence],
        monitoring_baseline=1010.0,
        monitoring_baseline_evidence_id=evidence.evidence_id,
        attribution_baseline=1000.0,
        attribution_baseline_evidence_id=evidence.evidence_id,
        metric_decomposition=decomposition,
        top_contributors=[contributor],
    )
    assert DiagnosisReport.model_validate_json(report.model_dump_json()) == report


def test_report_rejects_a_baseline_without_its_evidence_id(report_fields: dict) -> None:
    with pytest.raises(ValidationError, match="baseline requires its evidence ID"):
        DiagnosisReport(**report_fields, monitoring_baseline=1000.0)


def test_report_rejects_duplicate_evidence(report_fields: dict, evidence_fields: dict) -> None:
    evidence = ToolEvidence(**evidence_fields)
    with pytest.raises(ValidationError, match="evidence IDs must be unique"):
        DiagnosisReport(**report_fields, evidence_list=[evidence, evidence])


@pytest.mark.parametrize("failed_evidence", [False, True])
def test_report_only_accepts_references_to_successful_evidence(
    report_fields: dict, evidence_fields: dict, failed_evidence: bool
) -> None:
    failure = evidence_fields | {"execution_status": "error", "error_message": "Timed out"}
    with pytest.raises(ValidationError, match="missing successful evidence for ev-01"):
        DiagnosisReport(
            **report_fields,
            monitoring_baseline=1000.0,
            monitoring_baseline_evidence_id="ev-01",
            evidence_list=[ToolEvidence(**failure)] if failed_evidence else [],
        )


def test_day_80_report_can_validate_a_dq_halt_without_an_event(
    report_fields: dict, evidence_fields: dict
) -> None:
    dq_evidence = ToolEvidence(
        **(
            evidence_fields
            | {
                "tool_name": "dq_gate",
                "comparison_window": {"target_date": "2026-11-19"},
                "unit": "rows",
                "summary_metrics": {"actual_orders": 35, "expected_orders": 100},
            }
        )
    )
    halted = report_fields | {
        "status": "halted_dq_issue",
        "dq_summary": {"passed": False, "actual_orders": 35, "evidence_id": "ev-01"},
        "executive_summary": "Order data did not finish loading.",
        "unverified_hypotheses": [],
    }
    report = DiagnosisReport(**halted, evidence_list=[dq_evidence])
    assert report.event_id is None
    assert report.metric_decomposition is None
    assert report.top_contributors == []
    assert report.validation_passed
    with pytest.raises(ValidationError, match="DQ-halted reports have no metric baselines"):
        DiagnosisReport(
            **halted,
            evidence_list=[dq_evidence],
            monitoring_baseline=1000.0,
            monitoring_baseline_evidence_id="ev-01",
        )


def test_quantitative_dq_summary_requires_evidence(report_fields: dict) -> None:
    fields = report_fields | {"dq_summary": {"rows": {"expected": 100}}}
    with pytest.raises(ValidationError, match="data quality summary requires an evidence ID"):
        DiagnosisReport(**fields)
