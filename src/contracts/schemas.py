"""DataPilot diagnostic interfaces shared by monitor, tools and graph."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)
from typing_extensions import NotRequired, TypedDict

MetricName = Literal["gmv", "traffic", "cvr", "aov", "paid_roas"]
Level = Literal["low", "medium", "high"]
DetectorStatus = Literal["alert", "normal", "insufficient_history", "mad_zero_fallback"]
ReportStatus = Literal[
    "completed", "halted_dq_issue", "insufficient_evidence", "failed_max_retries"
]
TestMethod = Literal[
    "two_proportion_z", "fisher_exact", "welch_t", "insufficient_sample", "not_applicable"
]
EvidenceRecord = dict[str, JsonValue]
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
RELATIVE_CHANGE_THRESHOLD = 0.08


def _validate_calendar_date(value: str) -> str:
    date.fromisoformat(value)
    return value


CalendarDate = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"),
    AfterValidator(_validate_calendar_date),
]


class Contract(BaseModel):
    """Validated external data with JSON-compatible declared fields."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class AnomalyEvent(Contract):
    event_id: NonEmptyText
    metric_name: MetricName
    target_date: CalendarDate
    current_value: float
    monitoring_baseline: float
    delta_pct: float | None
    robust_z_score: float | None
    detector_status: DetectorStatus
    severity: Level

    @model_validator(mode="after")
    def _check_detector_fields(self) -> Self:
        if self.monitoring_baseline == 0 and self.delta_pct is not None:
            raise ValueError("delta_pct must be null for a zero monitoring baseline")
        if self.detector_status == "alert" and (
            self.delta_pct is None or self.robust_z_score is None
        ):
            raise ValueError("a standard alert requires both a relative change and a score")
        if self.detector_status == "mad_zero_fallback" and self.robust_z_score is not None:
            raise ValueError("the zero-MAD fallback has no z-score")
        return self

    @property
    def is_actionable(self) -> bool:
        return self.detector_status == "alert" or (
            self.detector_status == "mad_zero_fallback"
            and self.delta_pct is not None
            and abs(self.delta_pct) >= RELATIVE_CHANGE_THRESHOLD
        )


class DiagnosisRequest(Contract):
    request_id: NonEmptyText
    trigger_source: Literal["auto_monitor", "manual_query"]
    metric_name: MetricName
    target_date: CalendarDate
    user_question: str | None = None
    anomaly_event: AnomalyEvent | None = None

    @model_validator(mode="after")
    def _check_trigger(self) -> Self:
        event = self.anomaly_event
        if self.trigger_source == "auto_monitor" and (
            event is None or not event.is_actionable
        ):
            raise ValueError("an auto-monitor request requires an actionable event")
        if event is not None and (event.metric_name, event.target_date) != (
            self.metric_name,
            self.target_date,
        ):
            raise ValueError("the request and anomaly event must have the same metric and date")
        return self


class ToolEvidence(Contract):
    evidence_id: NonEmptyText
    step_id: Annotated[int, Field(ge=0)]
    tool_name: NonEmptyText
    parameters: EvidenceRecord
    sql_query: str | None = None
    filters_applied: EvidenceRecord
    comparison_window: EvidenceRecord
    unit: NonEmptyText
    summary_metrics: dict[str, float | int | str | None]
    preview_rows: Annotated[list[EvidenceRecord], Field(max_length=20)] = Field(
        default_factory=list
    )
    execution_status: Literal["success", "error"]
    error_message: NonEmptyText | None = None

    @model_validator(mode="after")
    def _check_error(self) -> Self:
        if (self.execution_status == "error") != (self.error_message is not None):
            raise ValueError("an error message is required exactly when execution fails")
        return self


class MetricDecomposition(Contract):
    traffic_effect: float
    cvr_effect: float
    aov_effect: float
    total_delta: float
    baseline_gmv: float
    current_gmv: float
    evidence_id: NonEmptyText


class Contributor(Contract):
    dimension: NonEmptyText
    segment: NonEmptyText
    current_val: float
    baseline_val: float
    contribution_value: float
    contribution_pct: float | None
    p_value: Annotated[float, Field(ge=0, le=1)] | None
    test_method: TestMethod
    is_significant: bool
    evidence_id: NonEmptyText

    @model_validator(mode="after")
    def _check_test_result(self) -> Self:
        untested = self.test_method in {"insufficient_sample", "not_applicable"}
        if untested != (self.p_value is None):
            raise ValueError("a p-value is required exactly when a test was performed")
        if untested and self.is_significant:
            raise ValueError("an untested contribution cannot be flagged as significant")
        return self


def _contains_number(record: JsonValue) -> bool:
    if isinstance(record, dict):
        return any(_contains_number(value) for value in record.values())
    if isinstance(record, list):
        return any(_contains_number(value) for value in record)
    return type(record) in (int, float)


class DiagnosisReport(Contract):
    request_id: NonEmptyText
    event_id: NonEmptyText | None = None
    status: ReportStatus
    dq_summary: Annotated[EvidenceRecord, Field(min_length=1)]
    executive_summary: NonEmptyText
    monitoring_baseline: float | None = None
    monitoring_baseline_evidence_id: NonEmptyText | None = None
    attribution_baseline: float | None = None
    attribution_baseline_evidence_id: NonEmptyText | None = None
    metric_decomposition: MetricDecomposition | None = None
    top_contributors: list[Contributor] = Field(default_factory=list)
    confidence_level: Level
    evidence_list: list[ToolEvidence] = Field(default_factory=list)
    unverified_hypotheses: list[NonEmptyText] = Field(default_factory=list)
    validation_passed: bool

    @model_validator(mode="after")
    def _check_status(self) -> Self:
        if self.status != "completed" and (
            self.metric_decomposition is not None or self.top_contributors
        ):
            raise ValueError("attribution is only populated for completed reports")
        if self.status == "halted_dq_issue" and (
            self.attribution_baseline is not None or self.monitoring_baseline is not None
        ):
            raise ValueError("DQ-halted reports have no metric baselines")
        if (
            self.status in {"completed", "insufficient_evidence"}
            and not self.unverified_hypotheses
        ):
            raise ValueError("include at least one unverified hypothesis or next check")
        return self

    @model_validator(mode="after")
    def _check_evidence_references(self) -> Self:
        evidence_by_id = {item.evidence_id: item for item in self.evidence_list}
        if len(evidence_by_id) != len(self.evidence_list):
            raise ValueError("evidence IDs must be unique within the report")

        references = {contributor.evidence_id for contributor in self.top_contributors}
        if self.metric_decomposition is not None:
            references.add(self.metric_decomposition.evidence_id)
        for value, evidence_id in (
            (self.monitoring_baseline, self.monitoring_baseline_evidence_id),
            (self.attribution_baseline, self.attribution_baseline_evidence_id),
        ):
            if (value is None) != (evidence_id is None):
                raise ValueError("each populated baseline requires its evidence ID")
            if evidence_id is not None:
                references.add(evidence_id)

        dq_evidence_id = self.dq_summary.get("evidence_id")
        if _contains_number(self.dq_summary) or (
            self.status == "halted_dq_issue" and self.validation_passed
        ):
            if dq_evidence_id is None:
                raise ValueError("the data quality summary requires an evidence ID")
        if dq_evidence_id is not None:
            if not isinstance(dq_evidence_id, str) or not dq_evidence_id.strip():
                raise ValueError("the data quality evidence ID must be a nonempty string")
            references.add(dq_evidence_id)

        successful_ids = {
            item.evidence_id for item in self.evidence_list if item.execution_status == "success"
        }
        if missing := references - successful_ids:
            raise ValueError(f"missing successful evidence for {', '.join(sorted(missing))}")
        return self


class AgentState(TypedDict):
    """Internal LangGraph state populated by successive nodes."""

    request: DiagnosisRequest
    dq_passed: NotRequired[bool]
    dq_summary: NotRequired[EvidenceRecord]
    semantic_context: NotRequired[EvidenceRecord]
    plan_steps: NotRequired[list[str]]
    current_step: NotRequired[int]
    sql_retry_count: NotRequired[int]
    evidence_store: NotRequired[list[ToolEvidence]]
    last_error: NotRequired[str | None]
    draft_report: NotRequired[DiagnosisReport | None]
    validation_errors: NotRequired[list[str]]
