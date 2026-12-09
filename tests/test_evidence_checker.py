"""Exercise report integrity independently of model responses and graph routing."""

from datetime import date, timedelta

import pytest

from src.contracts.schemas import Contributor, DiagnosisReport, EvidenceRecord, MetricDecomposition, ToolEvidence
from src.monitoring.dq_checks import _load_metric_registry
from src.validation.evidence_checker import render_findings, validate_diagnosis_report

DAY = date(2026, 10, 20)
CUTOFF = "2026-10-20T23:59:59.999999+08:00"


def _dq(passed: bool) -> tuple[EvidenceRecord, ToolEvidence]:
    actual = 510 if passed else 170
    profile: EvidenceRecord = {
        "passed": passed, "actual_rows": actual, "expected_min_rows": 487,
        "refresh_status": "ready" if passed else "delayed",
    }
    summary: EvidenceRecord = {
        "target_date": DAY.isoformat(), "as_of": CUTOFF, "evidence_id": "dq",
        "dq_passed": passed, "table_checks": {"fact_orders": profile},
    }
    return summary, ToolEvidence(
        evidence_id="dq", step_id=0, tool_name="dq_gate", parameters={"tables": ["fact_orders"]},
        filters_applied={"data_date": DAY.isoformat()},
        comparison_window={"target_date": DAY.isoformat(), "as_of": CUTOFF}, unit="rows",
        summary_metrics={"fact_orders.actual_rows": actual, "fact_orders.expected_min_rows": 487, "dq_passed": int(passed)},
        preview_rows=[summary], execution_status="success",
    )


@pytest.fixture
def verified_report() -> DiagnosisReport:
    dq_summary, dq_evidence = _dq(True)
    window: EvidenceRecord = {
        "target_date": DAY.isoformat(), "as_of": CUTOFF,
        "baseline_dates": [(DAY - timedelta(weeks=week)).isoformat() for week in range(1, 7)],
    }
    filters = {"valid_order": _load_metric_registry()["filters"]["valid_order"]}
    decomposition = MetricDecomposition(
        traffic_effect=-30, cvr_effect=5, aov_effect=5, total_delta=-20,
        baseline_gmv=120, current_gmv=100, evidence_id="shapley",
    )
    shapley = ToolEvidence(
        evidence_id="shapley", step_id=1, tool_name="gmv_shapley", parameters={},
        filters_applied=filters, comparison_window=window, unit="CNY",
        summary_metrics=decomposition.model_dump(exclude={"evidence_id"}), execution_status="success",
    )
    contributors = [
        Contributor(
            dimension="channel_id", segment="paid_feed", current_val=60, baseline_val=90,
            contribution_value=-30, contribution_pct=1.5, p_value=0.001,
            test_method="two_proportion_z", is_significant=True, evidence_id="rank",
        ),
        Contributor(
            dimension="channel_id", segment="organic_search", current_val=40, baseline_val=30,
            contribution_value=10, contribution_pct=-0.5, p_value=None,
            test_method="not_applicable", is_significant=False, evidence_id="rank",
        ),
    ]
    rank = ToolEvidence(
        evidence_id="rank", step_id=2, tool_name="dimension_contribution",
        parameters={"metric": "gmv", "dimension": "channel_id", "significance_target": "traffic_share"},
        filters_applied=filters, comparison_window=window, unit="CNY",
        summary_metrics={"total_delta": -20, "significance_target": "traffic_share", "adjusted_alpha": 0.025},
        preview_rows=[
            {**contributors[0].model_dump(), "current_sample_n": 540, "baseline_sample_n": 3000},
            contributors[1].model_dump(),
        ],
        execution_status="success",
    )
    report = DiagnosisReport(
        request_id="completed", status="completed", dq_summary=dq_summary,
        executive_summary="成交额下降，渠道贡献存在抵消。",
        attribution_baseline=120, attribution_baseline_evidence_id="shapley",
        metric_decomposition=decomposition, top_contributors=contributors,
        confidence_level="medium", evidence_list=[dq_evidence, shapley, rank],
        unverified_hypotheses=["核查渠道预算和交易记录。"], validation_passed=True,
    )
    return report.model_copy(update={"executive_summary": f"{report.executive_summary}\n{render_findings(report)}"})


def test_accepts_positive_over_one_and_negative_signed_shares(verified_report: DiagnosisReport) -> None:
    assert [item.contribution_pct for item in verified_report.top_contributors] == [1.5, -0.5]
    assert validate_diagnosis_report(verified_report) == (True, [])


def test_rejects_fabricated_shapley_values_and_broken_closure(verified_report: DiagnosisReport) -> None:
    original = verified_report.metric_decomposition
    fabricated = original.model_copy(update={"traffic_effect": -31.0})
    valid, errors = validate_diagnosis_report(verified_report.model_copy(update={"metric_decomposition": fabricated}))
    assert not valid
    assert any("traffic_effect" in error for error in errors)
    assert any("do not close" in error for error in errors)


def test_rejects_missing_or_failed_references(verified_report: DiagnosisReport) -> None:
    original = verified_report.top_contributors[0]
    missing = original.model_copy(update={"evidence_id": "unknown"})
    failed_sources = [
        item.model_copy(update={"execution_status": "error", "error_message": "Unavailable"})
        if item.evidence_id == "rank" else item
        for item in verified_report.evidence_list
    ]
    for changed in (
        verified_report.model_copy(update={"top_contributors": [missing]}),
        verified_report.model_copy(update={"evidence_list": failed_sources}),
    ):
        valid, errors = validate_diagnosis_report(changed)
        assert not valid and any("missing successful evidence" in error for error in errors)


@pytest.mark.parametrize("summary", [
    "已经证明付费渠道变更导致成交额下滑。",
    "确定唯一根因是投放预算。",
    "We found the proven causal root cause.",
])
def test_rejects_definitive_causal_phrases(verified_report: DiagnosisReport, summary: str) -> None:
    report = verified_report.model_copy(update={"executive_summary": summary + "\n" + render_findings(verified_report)})
    valid, errors = validate_diagnosis_report(report)
    assert not valid and any("definitive causal claim" in error for error in errors)


def test_rejects_unbound_prose_and_traffic_share_overclaim(verified_report: DiagnosisReport) -> None:
    report = verified_report.model_copy(update={"executive_summary": "流量显著下降，减少了 999 次访问。"})
    valid, errors = validate_diagnosis_report(report)
    assert not valid
    assert "Quantitative prose must come from verified evidence." in errors
    assert "Traffic-share significance must be identified as traffic_share." in errors


def test_rejects_tampered_contribution_and_wrong_provenance(verified_report: DiagnosisReport) -> None:
    contributor = verified_report.top_contributors[0].model_copy(update={"contribution_pct": 0.99})
    rank = verified_report.evidence_list[-1]
    wrong_rank = rank.model_copy(update={"unit": "sessions", "filters_applied": {}})
    report = verified_report.model_copy(update={
        "top_contributors": [contributor],
        "evidence_list": [*verified_report.evidence_list[:-1], wrong_rank],
    })
    valid, errors = validate_diagnosis_report(report)
    assert not valid
    assert any("dimensions, filters or units" in error for error in errors)
    assert any("inconsistent signed share" in error for error in errors)


def test_dq_halt_rejects_attribution_and_diagnostic_records(verified_report: DiagnosisReport) -> None:
    dq, source = _dq(False)
    blocked = DiagnosisReport(
        request_id="halted", status="halted_dq_issue", dq_summary=dq, executive_summary="数据尚未到齐。",
        confidence_level="low", evidence_list=[source], validation_passed=True,
    )
    assert validate_diagnosis_report(blocked) == (True, [])
    shapley = verified_report.evidence_list[1]
    with_attribution = blocked.model_copy(update={
        "metric_decomposition": verified_report.metric_decomposition, "evidence_list": [source, shapley],
    })
    with_sql = blocked.model_copy(update={"evidence_list": [source, shapley.model_copy(update={
        "tool_name": "safe_sql", "sql_query": "SELECT 1",
    })]})
    for forged in (with_attribution, with_sql):
        valid, errors = validate_diagnosis_report(forged)
        assert not valid and any("attribution" in error for error in errors)


@pytest.mark.parametrize("status", ["failed_max_retries", "insufficient_evidence"])
def test_unsuccessful_reports_require_low_confidence(status: str) -> None:
    dq, source = _dq(True)
    report = DiagnosisReport(
        request_id="unsuccessful", status=status, dq_summary=dq, executive_summary="诊断尚未完成。",
        confidence_level="high", evidence_list=[source], unverified_hypotheses=["核查缺失的证据。"],
        validation_passed=False,
    )
    valid, errors = validate_diagnosis_report(report)
    assert not valid and any("requires low confidence" in error for error in errors)
    assert validate_diagnosis_report(report.model_copy(update={"confidence_level": "low"})) == (True, [])
