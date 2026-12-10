"""LangGraph nodes for a bounded, evidence-first DataPilot diagnosis."""

from __future__ import annotations

from datetime import datetime
from os import PathLike
from typing import Literal, NotRequired, TypedDict

import duckdb
from langgraph.types import Command
from pydantic import ValidationError

from src.agent.prompts import (
    MAX_FORMAT_RETRIES, MAX_SQL_RETRIES, MAX_STEPS, DeterministicPlanner, ModelFailure, ModelPhase, PlanFormatError,
    PlanIssue, PlannerAdapter, PlannerUnavailable, PlanStep, channel_ranking, describe_model_failure,
    latest_dimension_scan, observed_channel_targets,
)
from src.contracts.schemas import (
    AgentState, Contributor, DiagnosisReport, EvidenceRecord, MetricDecomposition, MetricName,
    ReportStatus, ToolEvidence,
)
from src.monitoring.anomaly_detector import _metric_sql, detect_anomaly
from src.monitoring.dq_checks import _load_metric_registry, build_dq_evidence, run_dq_gate
from src.semantic.retriever import SemanticRetriever
from src.tools.attribution import decompose_gmv_shapley, rank_dimension_contribution, scan_dimensions
from src.tools.sql_executor import SafeSQLExecutor, _bounded_select
from src.validation.evidence_checker import (
    ad_spend_sql, render_findings, summarize_ad_spend, summarize_traffic_shift, traffic_shift_sql,
    validate_diagnosis_report,
)

_AUTO_EVENT_VALUES = ("current_value", "monitoring_baseline", "delta_pct", "robust_z_score", "detector_status")


class FallbackEvent(ModelFailure):
    phase: ModelPhase


class RejectedDraft(TypedDict):
    executive_summary: str
    unverified_hypotheses: list[str]


class PlannerValidationEvent(TypedDict):
    step_id: int
    attempt: int
    violations: list[PlanIssue]
    extra_fields: list[str]
    rejected_action: str | None
    retry_attempted: bool
    recovered: bool


class PlanningState(AgentState):
    """Private LangGraph channels for the current run's planning diagnostics."""

    format_retry_count: NotRequired[int]
    planner_validation_errors: NotRequired[list[PlannerValidationEvent]]


def _planner_validation_event(
    error: PlanFormatError, step: int, attempt: int, *, retry_attempted: bool = False,
) -> PlannerValidationEvent:
    return {
        "step_id": step, "attempt": attempt, "violations": error.issues,
        "extra_fields": list(dict.fromkeys(issue["field"] for issue in error.issues if issue["code"] == "extra_forbidden")),
        "rejected_action": error.rejected_action, "retry_attempted": retry_attempted, "recovered": False,
    }


def _base_report(state: AgentState, status: ReportStatus, summary: str) -> DiagnosisReport:
    request = state["request"]
    return DiagnosisReport(
        request_id=request.request_id,
        event_id=request.anomaly_event.event_id if request.anomaly_event else None,
        status=status,
        dq_summary=state["dq_summary"],
        executive_summary=summary,
        confidence_level="medium" if status == "completed" else "low",
        evidence_list=state["evidence_store"],
        unverified_hypotheses=(
            ["核查缺失证据及相关业务记录。"] if status in ("completed", "insufficient_evidence") else []
        ),
        validation_passed=False,
    )


def _sql_failed(evidence: list[ToolEvidence]) -> bool:
    return bool(evidence and evidence[-1].tool_name == "safe_sql" and evidence[-1].execution_status == "error")


def _direction(delta: float) -> str:
    if delta > 0:
        return "上升"
    if delta < 0:
        return "下降"
    return "持平"


def _qualitative_findings(
    metric: MetricName, report: DiagnosisReport, ranking: ToolEvidence, spend: ToolEvidence | None,
) -> str:
    """Describe observed directions for the narrator without the report's numeric citations."""
    lines = []
    result = report.metric_decomposition
    if result is None:
        delta = ranking.summary_metrics.get("total_delta")
        if type(delta) in (int, float):
            lines.append(f"{metric} 相对合格历史基线{_direction(delta)}。")
    else:
        effects = {
            "流量": result.traffic_effect, "转化率": result.cvr_effect, "客单价": result.aov_effect,
        }
        if result.total_delta != 0:
            pick = min if result.total_delta < 0 else max
            dominant, _ = pick(effects.items(), key=lambda factor: factor[1])
            lines.append(f"成交额{_direction(result.total_delta)}的主导贡献因素为{dominant}。")
        for sign, condition in (("正向", 1), ("负向", -1)):
            factors = [name for name, effect in effects.items() if effect * condition > 0]
            if factors:
                lines.append(f"{'和'.join(factors)}的贡献方向为{sign}。")

    if report.top_contributors:
        leader = report.top_contributors[0]
        lines.append(f"{leader.segment} 排在细分项贡献首位。")
        target = ranking.summary_metrics.get("significance_target")
        if leader.is_significant and target in ("traffic_share", "cvr", "segment_aov"):
            label = {"traffic_share": "访问占比（traffic_share）", "cvr": "转化率", "segment_aov": "客单价"}[target]
            lines.append(f"{leader.segment} 的{label}差异通过显著性检验。")
    if spend is not None:
        if spend.parameters.get("purpose") == "traffic_shift":
            for channel in summarize_traffic_shift(spend):
                lines.append(f"{channel['channel_id']} 的访问量{_direction(channel['traffic_delta'])}。")
        else:
            spend_delta = spend.summary_metrics.get("ad_spend_delta")
            if type(spend_delta) in (int, float):
                lines.append(f"{spend.parameters['channel_id']} 的广告花费{_direction(spend_delta)}。")
    for source in report.evidence_list:
        if source.tool_name == "paid_roas_decomposition" and source.execution_status == "success":
            factor = "广告花费" if source.summary_metrics.get("dominant_factor") == "ad_spend" else "付费成交额"
            lines.append(f"广告回报的主要变动贡献来自{factor}，重点渠道为 {source.summary_metrics['driver_channel']}。")
    return "\n".join(lines)


class DiagnosisNodes:
    """Use one database, one injected planner, and the frozen graph state."""

    def __init__(
        self, db_path: str | PathLike[str], planner: PlannerAdapter, *, as_of: datetime | None = None,
        fallback_events: list[FallbackEvent] | None = None,
        rejected_drafts: list[RejectedDraft] | None = None,
    ) -> None:
        self.db_path = db_path
        self.planner = planner
        self.as_of = as_of
        self.sql = SafeSQLExecutor(db_path)
        self.fallback_events = fallback_events
        self.rejected_drafts = rejected_drafts

    def dq_gate(self, state: AgentState) -> dict[str, object]:
        result = run_dq_gate(self.db_path, state["request"].target_date, as_of=self.as_of)
        summary: EvidenceRecord = dict(result)
        dq = build_dq_evidence(result)
        source = dq.model_copy(update={
            "summary_metrics": {**dq.summary_metrics, "dq_passed": int(result["dq_passed"])},
            "preview_rows": [summary],
        })
        return {"dq_passed": result["dq_passed"], "dq_summary": summary, "evidence_store": [source]}

    def halt_report(self, state: AgentState) -> dict[str, object]:
        report = _base_report(state, "halted_dq_issue", "数据质量检查未通过，已停止后续诊断。")
        findings = render_findings(report)
        if findings:
            report = report.model_copy(update={"executive_summary": f"{report.executive_summary}\n{findings}"})
        return {"draft_report": report}

    def load_semantic_context(self, state: AgentState) -> dict[str, object]:
        request = state["request"]
        context = SemanticRetriever().retrieve(request.user_question, metric_name=request.metric_name)
        return {
            "semantic_context": context, "plan_steps": [], "current_step": 0,
            "sql_retry_count": 0, "last_error": None,
        }

    def _check_ad_spend(self, state: AgentState, action: PlanStep, step: int) -> ToolEvidence:
        ranking = channel_ranking(state["evidence_store"])
        if ranking is None:
            raise ValueError("Rank the channels before requesting ad spend.")
        channels = observed_channel_targets(state["evidence_store"], ranking)
        window = ranking.comparison_window
        day = state["request"].target_date
        history = window["baseline_dates"]
        if not channels or not isinstance(history, list):
            raise ValueError("Ad spend requires an observed channel and its comparison dates.")
        days = [day, *history]
        pair = len(channels) == 2
        if pair:
            template = traffic_shift_sql(len(history))
            scope = {"channel_ids": channels}
            parameters = {"purpose": "traffic_shift", **scope, "ranking_id": ranking.evidence_id}
        else:
            template = ad_spend_sql(len(history))
            scope = {"channel_id": channels[0]}
            parameters = {"purpose": "ad_spend", **scope}
        result = self.sql.execute(
            action.sql or template, bindings=[*channels, *days], evidence_id=f"ad-spend-{step}-{day}",
            step_id=step, filters_applied={**scope, "date": days}, comparison_window=window,
            unit="sessions, CNY" if pair else "CNY",
        )
        result = result.model_copy(update={
            "parameters": {**result.parameters, **parameters},
        })
        if result.execution_status == "error":
            return result
        expected, _ = _bounded_select(template)
        if result.sql_query != expected:
            return result.model_copy(update={
                "summary_metrics": {"error_code": "sql_scope_mismatch"},
                "preview_rows": [],
                "execution_status": "error",
                "error_message": "Use the supplied bound SQL for the aligned ad-spend comparison.",
            })
        if pair:
            if summarize_traffic_shift(result):
                return result
            return result.model_copy(update={
                "summary_metrics": {"error_code": "incomplete_traffic_shift"}, "execution_status": "error",
                "error_message": "Both observed channels require complete comparison-date traffic rows.",
            })
        return result.model_copy(update={
            "summary_metrics": {**result.summary_metrics, **summarize_ad_spend(result)},
        })

    def _execute(self, state: AgentState, action: PlanStep, step: int) -> list[ToolEvidence]:
        request = state["request"]
        if action.tool == "shapley":
            if request.metric_name != "gmv":
                raise ValueError("Shapley requires a GMV diagnosis.")
            _, result = decompose_gmv_shapley(
                self.db_path, request.target_date, as_of=self.as_of, step_id=step,
            )
            return [result]
        if action.tool == "rank_dimension":
            dimensions = state["semantic_context"]["metrics"][request.metric_name]["dimensions"]
            if action.dimension is not None and action.dimension not in dimensions:
                raise ValueError(f"Unsupported dimension {action.dimension} for {request.metric_name}.")
            if action.dimension is None or latest_dimension_scan(state["evidence_store"]) is None:
                return scan_dimensions(self.db_path, request.target_date, request.metric_name, as_of=self.as_of, step_id=step)
            _, result = rank_dimension_contribution(
                self.db_path, request.target_date, action.dimension, metric_name=request.metric_name,
                test_traffic_share=request.metric_name in ("gmv", "traffic") and action.dimension == "channel_id",
                as_of=self.as_of, step_id=step,
            )
            return [result]
        return [self._check_ad_spend(state, action, step)]

    def _plan_with_format_repair(self, state: PlanningState, step: int, updates: dict[str, object]) -> PlanStep:
        try:
            return self.planner.plan(state)
        except (PlanFormatError, ValidationError) as error:
            rejection = error if isinstance(error, PlanFormatError) else PlanFormatError(error)

        count = state.get("format_retry_count", 0)
        event = _planner_validation_event(rejection, step, 1, retry_attempted=count < MAX_FORMAT_RETRIES)
        events = [*state.get("planner_validation_errors", []), event]
        updates["planner_validation_errors"] = events
        if not event["retry_attempted"]:
            raise rejection from None

        updates["format_retry_count"] = count + 1
        try:
            repair = getattr(self.planner, "repair_plan", None)
            action = repair(state, rejection) if callable(repair) else self.planner.plan(state)
        except (PlanFormatError, ValidationError) as error:
            failed_repair = error if isinstance(error, PlanFormatError) else PlanFormatError(error)
            events.append(_planner_validation_event(failed_repair, step, 2))
            raise failed_repair from None

        event["recovered"] = True
        return action

    def plan_and_execute(self, state: PlanningState) -> Command[Literal["plan_and_execute", "synthesize_report"]]:
        step = state["current_step"] + 1
        retries = state["sql_retry_count"]
        evidence = state["evidence_store"]
        retrying = _sql_failed(evidence)
        if step > MAX_STEPS or (retrying and retries >= MAX_SQL_RETRIES):
            return Command(goto="synthesize_report")
        planner_updates: dict[str, object] = {}
        try:
            action = self._plan_with_format_repair(state, step, planner_updates)
            if retrying and action.tool != "ad_spend":
                raise ValueError("Repair the failed diagnostic SQL before choosing another tool.")
            if action.tool == "finish":
                return Command(update=planner_updates or None, goto="synthesize_report")
            results = self._execute(state, action, step)
        except (PlannerUnavailable, ValueError, duckdb.Error) as error:
            return Command(update={**planner_updates, "last_error": str(error)}, goto="synthesize_report")

        result = results[-1]
        retries += int(retrying)
        update = {
            **planner_updates,
            "plan_steps": [*state["plan_steps"], action.tool],
            "current_step": step,
            "sql_retry_count": retries,
            "evidence_store": [*evidence, *results],
            "last_error": result.error_message,
        }
        stop = step == MAX_STEPS or (
            result.execution_status == "error" and (result.tool_name != "safe_sql" or retries == MAX_SQL_RETRIES)
        )
        return Command(update=update, goto="synthesize_report" if stop else "plan_and_execute")

    def _monitor_evidence(self, state: AgentState) -> ToolEvidence | None:
        request = state["request"]
        detection = detect_anomaly(self.db_path, request.metric_name, request.target_date, as_of=self.as_of)
        if detection.monitoring_baseline is None:
            return None
        event = request.anomaly_event
        if event is not None and any(
            getattr(detection, name) != getattr(event, name) for name in _AUTO_EVENT_VALUES
        ):
            return None
        registry = _load_metric_registry()
        query, binding_count = _metric_sql(registry, request.metric_name)
        return ToolEvidence(
            evidence_id=f"monitor-{request.metric_name}-{request.target_date}",
            step_id=0,
            tool_name="monitoring_baseline",
            parameters={"metric": request.metric_name, "bindings_per_day": binding_count, "method": "same_weekday_median"},
            sql_query=query,
            filters_applied=state["semantic_context"]["filters"],
            comparison_window={
                "target_date": request.target_date, "baseline_dates": list(detection.history_dates),
                "as_of": detection.dq_summary["as_of"],
            },
            unit=registry["metrics"][request.metric_name]["unit"],
            summary_metrics={
                "monitoring_baseline": detection.monitoring_baseline, "current_value": detection.current_value,
                "robust_z_score": detection.robust_z_score, "delta_pct": detection.delta_pct,
            },
            execution_status="success",
        )

    def synthesize_report(self, state: AgentState) -> dict[str, object]:
        evidence = state["evidence_store"]
        if _sql_failed(evidence) and state["sql_retry_count"] >= MAX_SQL_RETRIES:
            return {"draft_report": _base_report(state, "failed_max_retries", "诊断查询修正达到上限。")}

        successful = [item for item in evidence if item.execution_status == "success"]
        shapley = next((item for item in reversed(successful) if item.tool_name == "gmv_shapley"), None)
        scan = latest_dimension_scan(successful)
        focus = scan.summary_metrics.get("focus_evidence_id") if scan is not None else None
        ranking = next((item for item in successful if item.evidence_id == focus), None)
        pair = scan is not None and bool(scan.parameters.get("traffic_targets"))
        purpose = "traffic_shift" if pair else "ad_spend"
        spend = next((item for item in reversed(successful) if item.parameters.get("purpose") == purpose), None)
        gmv = state["request"].metric_name == "gmv"
        if ranking is None or (gmv and shapley is None) or ((gmv or pair) and spend is None) or state.get("last_error"):
            return {"draft_report": _base_report(state, "insufficient_evidence", "诊断证据不足，暂无法列出归因。")}

        monitoring = self._monitor_evidence(state)
        if monitoring is None and state["request"].anomaly_event is not None:
            return {"draft_report": _base_report(state, "insufficient_evidence", "当前数据无法复核告警的监控口径。")}

        decomposition = None if shapley is None else MetricDecomposition(
            evidence_id=shapley.evidence_id,
            **{key: shapley.summary_metrics[key] for key in MetricDecomposition.model_fields if key != "evidence_id"},
        )
        contributors = [
            Contributor.model_validate({key: row[key] for key in Contributor.model_fields})
            for row in ranking.preview_rows
        ]
        evidence = [*evidence, monitoring] if monitoring is not None else evidence
        report = _base_report(state, "completed", "已整理诊断证据。").model_copy(update={
            "monitoring_baseline": monitoring.summary_metrics["monitoring_baseline"] if monitoring else None,
            "monitoring_baseline_evidence_id": monitoring.evidence_id if monitoring else None,
            "attribution_baseline": decomposition.baseline_gmv if decomposition else None,
            "attribution_baseline_evidence_id": decomposition.evidence_id if decomposition else None,
            "metric_decomposition": decomposition,
            "top_contributors": contributors,
            "evidence_list": evidence,
        })
        findings = render_findings(report)
        qualitative_findings = _qualitative_findings(state["request"].metric_name, report, ranking, spend)
        try:
            narrative = self.planner.compose(qualitative_findings)
        except (PlannerUnavailable, ValidationError) as error:
            narrative = DeterministicPlanner().compose(qualitative_findings)
            if self.fallback_events is not None:
                self.fallback_events.append({"phase": "synthesize", **describe_model_failure(error)})
        summary = f"{narrative.executive_summary}\n{findings}".strip()
        return {"evidence_store": evidence, "draft_report": report.model_copy(update={
            "executive_summary": summary, "unverified_hypotheses": narrative.unverified_hypotheses,
        })}

    def validate_evidence(self, state: AgentState) -> dict[str, object]:
        report = state["draft_report"]
        if report is None:
            raise RuntimeError("The diagnosis graph reached validation without a report.")
        valid, errors = validate_diagnosis_report(report)
        if not valid:
            if self.rejected_drafts is not None:
                findings = render_findings(report)
                summary = report.executive_summary.removesuffix(findings).rstrip() if findings else report.executive_summary
                self.rejected_drafts.append({"executive_summary": summary, "unverified_hypotheses": report.unverified_hypotheses})
            status = report.status if report.status == "halted_dq_issue" else "insufficient_evidence"
            report = _base_report(state, status, "报告未通过证据核验。")
        return {
            "draft_report": report.model_copy(update={"validation_passed": valid}),
            "validation_errors": errors,
        }
