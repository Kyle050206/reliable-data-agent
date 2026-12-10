"""Build and run the DataPilot diagnosis graph, or replay it from the CLI."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal, Sequence
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import JsonValue

from src.agent.nodes import DiagnosisNodes, FallbackEvent, RejectedDraft
from src.agent.prompts import TOKEN_FIELDS, DeterministicPlanner, ModelCall, OpenAICompatiblePlanner, PlannerAdapter
from src.contracts.schemas import AgentState, DiagnosisReport, DiagnosisRequest, EvidenceRecord, ToolEvidence
from src.monitoring.anomaly_detector import detect_anomaly
from src.monitoring.dq_checks import BUSINESS_TIME_ZONE

REPORTS_ROOT = Path(".cache/datapilot/reports")
_SECRET_FIELDS = {"authorization", "proxy-authorization", "openai_api_key"}
_AUTH_HEADER = re.compile(r"(?i)\b(?:proxy-)?authorization\s*:[^\r\n]*")
_REJECTED_FRAGMENT_LIMIT = 240


def _after_dq(state: AgentState) -> Literal["load_semantic_context", "halt_report"]:
    return "load_semantic_context" if state["dq_passed"] else "halt_report"


def build_graph(
    db_path: str | PathLike[str], *,
    planner: PlannerAdapter | None = None, as_of: datetime | None = None,
    fallback_events: list[FallbackEvent] | None = None,
    rejected_drafts: list[RejectedDraft] | None = None,
) -> CompiledStateGraph:
    """Compile the graph with a fixed database and an optional planning adapter."""
    nodes = DiagnosisNodes(
        db_path, planner if planner is not None else DeterministicPlanner(),
        as_of=as_of, fallback_events=fallback_events, rejected_drafts=rejected_drafts,
    )
    workflow = StateGraph(AgentState)
    workflow.add_node("dq_gate", nodes.dq_gate)
    workflow.add_node("halt_report", nodes.halt_report)
    workflow.add_node("load_semantic_context", nodes.load_semantic_context)
    workflow.add_node("plan_and_execute", nodes.plan_and_execute)
    workflow.add_node("synthesize_report", nodes.synthesize_report)
    workflow.add_node("validate_evidence", nodes.validate_evidence)
    workflow.add_edge(START, "dq_gate")
    workflow.add_conditional_edges("dq_gate", _after_dq)
    workflow.add_edge("halt_report", "validate_evidence")
    workflow.add_edge("load_semantic_context", "plan_and_execute")
    workflow.add_edge("synthesize_report", "validate_evidence")
    workflow.add_edge("validate_evidence", END)
    return workflow.compile()


def run_diagnosis(
    db_path: str | PathLike[str], request: DiagnosisRequest, *,
    planner: PlannerAdapter | None = None, as_of: datetime | None = None,
) -> DiagnosisReport:
    """Return the final report from either the monitoring or manual entry point."""
    return build_graph(db_path, planner=planner, as_of=as_of).invoke({"request": request})["draft_report"]


def render_markdown(report: DiagnosisReport) -> str:
    """Render the same structured report and its SQL evidence for human review."""
    lines = [
        "# DataPilot 诊断报告 / Diagnosis Report", "",
        f"- 请求（Request）`{report.request_id}`",
        f"- 状态（Status）`{report.status}`",
        f"- 证据校验（Evidence validation）`{str(report.validation_passed).lower()}`",
        "", report.executive_summary, "",
    ]
    if report.status == "completed" and report.validation_passed:
        lines.extend(_verified_markdown_details(report))
    if report.unverified_hypotheses:
        lines.extend(["## 待核查 / Next checks", "", *[f"- {item}" for item in report.unverified_hypotheses], ""])
    lines.extend(["## 证据 / Evidence", ""])
    for item in report.evidence_list:
        lines.append(f"- `{item.evidence_id}` · `{item.tool_name}` · `{item.execution_status}`")
        if item.sql_query:
            lines.extend(["", "```sql", item.sql_query, "```", ""])
    return "\n".join(lines).rstrip() + "\n"


def _verified_markdown_details(report: DiagnosisReport) -> list[str]:
    details: list[str] = []
    channels = [item for item in report.top_contributors if item.dimension == "channel_id"]
    if report.metric_decomposition is not None and channels:
        details.extend([
            "## GMV 渠道贡献 / GMV contribution by channel", "",
            "| 渠道 | 历史日均（元） | 目标日（元） | GMV 贡献（元） | 占净变化 | 证据 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ])
        for item in channels:
            share = f"{item.contribution_pct:+.1%}" if item.contribution_pct is not None else "—"
            details.append(
                f"| `{item.segment}` | {item.baseline_val:,.2f} | {item.current_val:,.2f} | "
                f"{item.contribution_value:+,.2f} | {share} | `{item.evidence_id}` |"
            )
        details.append("")

    cost_split = next((
        item for item in reversed(report.evidence_list)
        if item.tool_name == "paid_roas_decomposition" and item.execution_status == "success"
        and item.summary_metrics.get("dominant_factor") == "ad_spend" and item.preview_rows
    ), None)
    if cost_split is not None:
        driver = cost_split.preview_rows[0]
        share = driver.get("ad_spend_delta_share")
        if type(share) in (int, float):
            current = cost_split.summary_metrics["current_ad_spend"]
            baseline = cost_split.summary_metrics["baseline_ad_spend"]
            change = "增量" if current > baseline else "变动"
            details.extend([
                "## 描述性成本拆解（非统计假设检验）", "",
                f"`{driver['channel_id']}` 占总花费{change} **{share:.1%}** [{cost_split.evidence_id}]。", "",
            ])
    return details


def _tool_calls(evidence: Sequence[ToolEvidence]) -> list[EvidenceRecord]:
    steps = []
    previous_sql_failed = False
    for item in evidence:
        is_sql = item.tool_name == "safe_sql"
        steps.append({
            "step_id": item.step_id,
            "evidence_id": item.evidence_id,
            "tool_name": item.tool_name,
            "parameters": item.parameters,
            "execution_status": item.execution_status,
            "is_retry": is_sql and previous_sql_failed,
            "error_message": item.error_message,
        })
        previous_sql_failed = is_sql and item.execution_status == "error"
    return steps


def _token_totals(calls: Sequence[ModelCall]) -> dict[str, int | None]:
    totals = {}
    for field in (*TOKEN_FIELDS, "cached_tokens"):
        values = [call["usage"][field] for call in calls if field in call["usage"]]
        totals[field] = sum(values) if values or not calls else None
    return totals


def _redact_text(text: str, key: str | None) -> str:
    if key:
        text = text.replace(key, "[redacted]")
    return _AUTH_HEADER.sub("[redacted header]", text)


def _redact_json(value: JsonValue, key: str | None) -> JsonValue:
    if isinstance(value, str):
        return _redact_text(value, key)
    if isinstance(value, dict):
        return {
            _redact_text(name, key): _redact_json(item, key)
            for name, item in value.items() if name.casefold() not in _SECRET_FIELDS
        }
    if isinstance(value, list):
        return [_redact_json(item, key) for item in value]
    return value


def _save_run(
    started_at: datetime, target_date: str, model: str, files: dict[str, str],
) -> Path:
    label = re.sub(r"[^a-zA-Z0-9._-]+", "-", model).strip(".-")[:60] or "model"
    timestamp = started_at.strftime("%Y%m%dT%H%M%S%z")
    target = REPORTS_ROOT / f"{timestamp}_{target_date}_{label}_{uuid4().hex[:8]}"
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".run-", dir=REPORTS_ROOT) as temporary:
        staging = Path(temporary) / "reports"
        staging.mkdir(mode=0o700)
        for filename, content in files.items():
            (staging / filename).write_text(content, encoding="utf-8")
        staging.rename(target)
    return target.resolve()


def main(argv: Sequence[str] | None = None) -> None:
    """Replay a request with an offline planner or an explicitly configured model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="DuckDB replay file")
    parser.add_argument("--date", required=True, help="Target date in YYYY-MM-DD")
    parser.add_argument("--metric", default="gmv", choices=("gmv", "traffic", "cvr", "aov", "paid_roas"))
    parser.add_argument("--question", help="Optional manual diagnostic question")
    parser.add_argument("--auto", action="store_true", help="Start from the monitoring event for this date")
    parser.add_argument("--format", choices=("json", "markdown"), help="Also print the full report to stdout")
    parser.add_argument("--llm-model", help="Use a Chat Completions model instead of the local planner")
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error("The DuckDB replay file does not exist.")

    started = perf_counter()
    started_at = datetime.now(BUSINESS_TIME_ZONE)
    model = args.llm_model or "offline"
    key = None
    llm_calls: list[ModelCall] = []
    fallback_events: list[FallbackEvent] = []
    rejected_drafts: list[RejectedDraft] = []
    planner = None
    if args.llm_model:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            parser.error("--llm-model requires OPENAI_API_KEY.")
        planner = OpenAICompatiblePlanner(
            model=args.llm_model, api_key=key,
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            call_records=llm_calls,
        )

    if args.auto:
        event = detect_anomaly(args.db, args.metric, args.date).to_diagnosis_request()
        if event is None:
            parser.error("The monitor did not emit an actionable event for this date.")
        request = event
    else:
        request = DiagnosisRequest(
            request_id=f"manual-{args.metric}-{args.date}", trigger_source="manual_query",
            metric_name=args.metric, target_date=args.date, user_question=args.question,
        )
    state = build_graph(
        args.db, planner=planner, fallback_events=fallback_events, rejected_drafts=rejected_drafts,
    ).invoke({"request": request})
    elapsed = perf_counter() - started
    report = state["draft_report"]
    sql_retry_count = state.get("sql_retry_count", 0)
    totals = _token_totals(llm_calls)
    usage_reported = sum(all(field in call["usage"] for field in TOKEN_FIELDS) for call in llm_calls)
    fallback_used = bool(fallback_events)
    trace = {
        "started_at": started_at.isoformat(),
        "elapsed_seconds": elapsed,
        "request_id": request.request_id,
        "target_date": request.target_date,
        "trigger_source": request.trigger_source,
        "metric_name": request.metric_name,
        "model": model,
        "status": report.status,
        "validation_passed": report.validation_passed,
        "validation_errors": state.get("validation_errors", []),
        "rejected_drafts": [
            {
                "executive_summary": _redact_text(draft["executive_summary"], key)[:_REJECTED_FRAGMENT_LIMIT],
                "unverified_hypotheses": [
                    _redact_text(text, key)[:_REJECTED_FRAGMENT_LIMIT] for text in draft["unverified_hypotheses"]
                ],
            }
            for draft in rejected_drafts
        ],
        "sql_retry_count": sql_retry_count,
        "plan_steps": state.get("plan_steps", []),
        "tool_calls": _tool_calls(state["evidence_store"]),
        "last_error": state.get("last_error"),
        "llm_call_count": len(llm_calls),
        "llm_calls": llm_calls,
        "usage_reported_call_count": usage_reported,
        **totals,
        "fallback_used": fallback_used,
        "fallback_events": fallback_events,
    }
    files = {
        "report.json": json.dumps(_redact_json(report.model_dump(mode="json"), key), ensure_ascii=False, indent=2) + "\n",
        "report.md": _redact_text(render_markdown(report), key),
        "trace.json": json.dumps(_redact_json(trace, key), ensure_ascii=False, indent=2) + "\n",
    }
    directory = _save_run(started_at, request.target_date, _redact_text(model, key), files)
    token_counts = " / ".join(str(totals[field]) if totals[field] is not None else "未返回" for field in TOKEN_FIELDS)
    cached = totals["cached_tokens"] if totals["cached_tokens"] is not None else "未返回"
    summary = (
        f"报告目录 {directory}\n"
        f"状态 {report.status} · 校验 {str(report.validation_passed).lower()} · 总耗时 {elapsed:.3f} 秒\n"
        f"LLM 调用 {len(llm_calls)} 次 · Token 输入 / 输出 / 合计 {token_counts} · 缓存 {cached} "
        f"· 完整用量 {usage_reported}/{len(llm_calls)} 次\n"
        f"SQL 重试 {sql_retry_count} 次 · 本地回退 {str(fallback_used).lower()}"
    )
    if args.format is None:
        print(summary)
    else:
        print(summary, file=sys.stderr)
        print(files["report.json" if args.format == "json" else "report.md"].rstrip())


if __name__ == "__main__":
    main()
