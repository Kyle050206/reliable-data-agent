"""Build and run the DataPilot diagnosis graph, or replay it from the CLI."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from os import PathLike
from pathlib import Path
from typing import Literal, Sequence

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agent.nodes import DiagnosisNodes
from src.agent.prompts import DeterministicPlanner, OpenAICompatiblePlanner, PlannerAdapter
from src.contracts.schemas import AgentState, DiagnosisReport, DiagnosisRequest
from src.monitoring.anomaly_detector import detect_anomaly


def _after_dq(state: AgentState) -> Literal["load_semantic_context", "halt_report"]:
    return "load_semantic_context" if state["dq_passed"] else "halt_report"


def build_graph(
    db_path: str | PathLike[str], *,
    planner: PlannerAdapter | None = None, as_of: datetime | None = None,
) -> CompiledStateGraph:
    """Compile the graph with a fixed database and an optional planning adapter."""
    nodes = DiagnosisNodes(db_path, planner if planner is not None else DeterministicPlanner(), as_of=as_of)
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
    if report.unverified_hypotheses:
        lines.extend(["## 待核查 / Next checks", "", *[f"- {item}" for item in report.unverified_hypotheses], ""])
    lines.extend(["## 证据 / Evidence", ""])
    for item in report.evidence_list:
        lines.append(f"- `{item.evidence_id}` · `{item.tool_name}` · `{item.execution_status}`")
        if item.sql_query:
            lines.extend(["", "```sql", item.sql_query, "```", ""])
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """Replay a request with an offline planner or an explicitly configured model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="DuckDB replay file")
    parser.add_argument("--date", required=True, help="Target date in YYYY-MM-DD")
    parser.add_argument("--metric", default="gmv", choices=("gmv", "traffic", "cvr", "aov", "paid_roas"))
    parser.add_argument("--question", help="Optional manual diagnostic question")
    parser.add_argument("--auto", action="store_true", help="Start from the monitoring event for this date")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    parser.add_argument("--llm-model", help="Use a Chat Completions model instead of the local planner")
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error("The DuckDB replay file does not exist.")

    planner = None
    if args.llm_model:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            parser.error("--llm-model requires OPENAI_API_KEY.")
        planner = OpenAICompatiblePlanner(
            model=args.llm_model, api_key=key,
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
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
    report = run_diagnosis(args.db, request, planner=planner)
    print(report.model_dump_json(indent=2) if args.format == "json" else render_markdown(report).rstrip())


if __name__ == "__main__":
    main()
