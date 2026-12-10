"""Run paired diagnosis and SQL ablations over synthetic DataPilot replays."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from http.client import HTTPException
from io import BytesIO
import json
from math import isclose, isfinite
import os
from pathlib import Path
import re
from shutil import copyfile
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated, Any, Literal, Self, get_args
from unittest.mock import patch
from urllib.request import Request
from uuid import uuid4

import duckdb
from pydantic import Field, ValidationError, field_validator

from data.generate_data import BASELINE_DB, DEVELOPMENT_SEED, GROUND_TRUTH_PATH, SCENARIO_DATES, DataSplit, generate_fixtures
from eval.replay_support import (
    BASELINE_REVISION, BASELINE_TAG, PUBLIC_REPORTS, protocol_revision, verify_baseline,
    write_json_atomic, write_text_atomic,
)
from eval.run_monitoring_multiseed import DEV_SEEDS
from src.agent.graph import _token_totals, build_graph
from src.agent.prompts import (
    MAX_FORMAT_RETRIES, MAX_STEPS, ModelCall, ModelPhase, ModelReply, OpenAICompatiblePlanner,
    PlanStep, PlannerUnavailable, ReportNarrative, _redact_text, describe_model_failure,
)
from src.contracts.schemas import AgentState, Contract, DiagnosisReport, DiagnosisRequest, MetricName, NonEmptyText, ToolEvidence
from src.monitoring.anomaly_detector import _daily_value, _metric_sql
from src.monitoring.dq_checks import BUSINESS_TIME_ZONE, _load_metric_registry, _read_connection
from src.semantic.retriever import DIAGNOSTIC_TABLES, SemanticRetriever
from src.tools.sql_executor import SafeSQLExecutor, _bounded_select, _RejectedQuery
from src.validation.evidence_checker import summarize_traffic_shift

OUTPUT_ROOT = Path(".cache/datapilot/eval")
MODEL = "gpt-6-luna"
MAX_CORRECTIONS = 2
BUSINESS_CASES: tuple[tuple[str, MetricName], ...] = (
    ("S1", "gmv"), ("S2", "cvr"), ("S3", "aov"), ("S4", "gmv"), ("S5", "paid_roas"),
)
# The registry table contains executable metric definitions. Both free-SQL arms
# receive the same fact and dimension tables, and get semantics only via context.
QUERY_TABLES = DIAGNOSTIC_TABLES - {"metric_definitions"}
QUERY_PROMPT = """Write one DuckDB SELECT to calculate the requested daily metric.
Use the supplied tables and the requested date. Return exactly one row and one
column called metric_value with the numeric result (or NULL when undefined).
Return a JSON object with a single string field named sql. If a previous query
and DuckDB execution error are supplied, correct that query for the same task."""
PRICING_URL = "https://developers.openai.com/api/docs/models/gpt-6-luna"
ReplayMode = Literal["continuous", "isolated"]
Result = dict[str, Any]
SQL_SMOKE_CASES = (BUSINESS_CASES[0], BUSINESS_CASES[-1])
_FENCE = re.compile(r"```(?:sql|duckdb|json)?[ \t]*\r?\n(.*?)\r?\n```", re.IGNORECASE | re.DOTALL)
_SQL_START = re.compile(r"(?:SELECT|WITH)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Case:
    """The expected mechanism stays with the scorer, outside the request."""

    key: str
    metric: MetricName
    day: date
    database: Path
    targets: dict[str, Any]
    as_of: datetime | None = None


@dataclass(frozen=True)
class Prices:
    """USD per million input and output tokens at standard processing rates."""

    input_rate: float = 0.10
    output_rate: float = 0.50

    def estimate(self, input_tokens: int | float, output_tokens: int | float) -> float:
        """Estimate cost at uncached input rates."""
        return round((input_tokens * self.input_rate + output_tokens * self.output_rate) / 1_000_000, 8)


def _unwrap_fence(text: str) -> str:
    text = text.strip()
    fenced = _FENCE.fullmatch(text)
    return fenced[1].strip() if fenced else text


class QueryProposal(Contract):
    """Accept one JSON/sql payload and leave statement validation to the executor."""

    sql: Annotated[NonEmptyText, Field(max_length=8000)]

    @field_validator("sql", mode="before")
    @classmethod
    def clean_sql(cls, value: object) -> object:
        """Remove presentation formatting without selecting or dropping statements."""
        return _unwrap_fence(value).removesuffix(";").rstrip() if isinstance(value, str) else value

    @classmethod
    def model_validate_json(cls, json_data: str | bytes | bytearray, /, **kwargs: Any) -> Self:
        """Accept a whole-message JSON fence or an unambiguous standalone SELECT."""
        if isinstance(json_data, str):
            json_data = _unwrap_fence(json_data)
            if _SQL_START.match(json_data):
                json_data = json.dumps({"sql": json_data})
        return super().model_validate_json(json_data, **kwargs)


class EvaluationModel(OpenAICompatiblePlanner):
    """Keep transport failures in the experiment as failed attempts."""

    def __init__(self, *, api_key: str, call_records: list[ModelCall]) -> None:
        super().__init__(model=MODEL, api_key=api_key, call_records=call_records)
        self.transport_failures = 0

    def _chat(
        self, phase: ModelPhase, instructions: str, payload: dict[str, object],
        response_type: type[ModelReply],
    ) -> ModelReply:
        try:
            return super()._chat(phase, instructions, payload, response_type)
        except (PlannerUnavailable, OSError, HTTPException) as error:
            cause = error.__cause__ if isinstance(error, PlannerUnavailable) else error
            if isinstance(cause, (OSError, HTTPException)):
                self.transport_failures += 1
            if isinstance(error, PlannerUnavailable):
                raise
            raise PlannerUnavailable(describe_model_failure(error)["reason"]) from error


class FixedPlanner:
    """Choose the predeclared sequence for the requested metric family."""

    def __init__(self, narrator: OpenAICompatiblePlanner) -> None:
        self.narrator = narrator

    def plan(self, state: AgentState) -> PlanStep:
        """Use the same bound SQL and retry step available to dynamic planning."""
        actions = ("shapley", "rank_dimension", "ad_spend") if state["request"].metric_name == "gmv" else ("rank_dimension",)
        step = state["current_step"]
        if state.get("last_error") and state["plan_steps"][-1:] == ["ad_spend"]:
            return PlanStep(tool="ad_spend")
        return PlanStep(tool=actions[step] if step < len(actions) else "finish")

    def compose(self, findings: str) -> ReportNarrative:
        """Use the same model and narration prompt as the dynamic graph."""
        return self.narrator.compose(findings)


def _fixture_cases(scratch: Path, seed: int, split: DataSplit, replay: ReplayMode, *, sql_smoke: bool) -> list[Case]:
    cases: list[Case] = []
    for key, metric in (SQL_SMOKE_CASES if sql_smoke else BUSINESS_CASES):
        if replay == "isolated" or not cases:
            fixture = generate_fixtures(
                scratch / (key if replay == "isolated" else "full8"),
                seed=seed, data_split=split, scenario_set="single" if replay == "isolated" else "full8",
                scenarios=[key] if replay == "isolated" else None,
            )
            labels = json.loads((fixture / GROUND_TRUTH_PATH).read_text(encoding="utf-8"))
        label = next(item for item in labels["scenarios"] if item["scenario_id"] == key)
        targets = {
            "S1": {"channel": label.get("expected_top_channel")},
            "S2": {"dimension": "region_id", "segment": "east"},
            "S3": {"dimension": "category", "segment": "electronics"},
            "S4": {"directions": {name: multiplier > 1 for name, multiplier in label.get(
                "configured_click_multipliers", {},
            ).items()}},
            "S5": {"channel": label.get("expected_top_channel")},
        }[key]
        cases.append(Case(
            key, metric, SCENARIO_DATES[key], fixture / labels["replay_db"], targets,
            datetime.fromisoformat(label["as_of"]),
        ))

    if sql_smoke:
        return cases

    swaps = (
        ("swap_cvr_channel", "cvr", date(2026, 10, 29), "channel_id", "organic_search",
         "order_status = 'cancelled', paid_date = NULL"),
        ("swap_aov_region", "aov", date(2026, 11, 8), "region_id", "central", "order_amount = order_amount * 0.2"),
    )
    for key, metric, day, dimension, segment, update in swaps:
        database = scratch / f"{key}.duckdb"
        copyfile(fixture / BASELINE_DB, database)
        with closing(duckdb.connect(str(database))) as conn:
            conn.execute(
                f"UPDATE fact_orders SET {update} WHERE paid_date = ? AND {dimension} = ? "
                "AND order_status = 'paid' AND is_test_account = FALSE",
                [day, segment],
            )
        cases.append(Case(key, metric, day, database, {"dimension": dimension, "segment": segment}))
    return cases


def _canonical_value(case: Case) -> float | None:
    sql, count = _metric_sql(_load_metric_registry(), case.metric)
    with _read_connection(case.database) as conn:
        return _daily_value(conn, sql, count, case.day)


def _semantic_challenges(cases: Sequence[Case]) -> dict[str, float | None]:
    """Expose invalid-order filter omissions without changing valid metric values."""
    expected = {case.key: _canonical_value(case) for case in cases}
    for case in cases:
        with closing(duckdb.connect(str(case.database))) as conn:
            invalid = conn.execute(
                """
                SELECT o.order_id FROM fact_orders o JOIN dim_channel c USING (channel_id)
                WHERE o.order_date = ? AND o.paid_date IS NULL AND o.order_status <> 'paid'
                  AND c.channel_type = 'paid'
                ORDER BY o.order_id LIMIT 2
                """,
                [case.day],
            ).fetchall()
            if len(invalid) != 2:
                raise ValueError(f"{case.key} needs two existing invalid orders for the semantic probes.")
            for (order_id,), test in zip(invalid, (False, True), strict=True):
                conn.execute(
                    "UPDATE fact_orders SET paid_date = order_date, order_status = ?, is_test_account = ? "
                    "WHERE order_id = ? AND order_date = ?",
                    ["paid" if test else "refunded", test, order_id, case.day],
                )

    if any(not _same_value(_canonical_value(case), expected[case.key]) for case in cases):
        raise ValueError("Semantic challenge rows must preserve the canonical daily results.")
    return expected


def _ddl(database: Path) -> str:
    """Extract physical columns and types without descriptions or formulas."""
    with _read_connection(database) as conn:
        columns = conn.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'main' ORDER BY table_name, ordinal_position"
        ).fetchall()
    tables: dict[str, list[str]] = defaultdict(list)
    for table, name, data_type in columns:
        if table in QUERY_TABLES:
            tables[table].append(f"  {name} {data_type}")
    separator = ",\n"
    return "\n".join(f"CREATE TABLE {table} (\n{separator.join(fields)}\n);" for table, fields in tables.items())


def _number(value: object) -> float | None:
    # The executor serializes DuckDB DECIMAL columns as strings.
    if type(value) not in (int, float, str, Decimal):
        return None
    try:
        result = float(Decimal(str(value)))
    except (InvalidOperation, OverflowError, ValueError):
        return None
    return result if isfinite(result) else None


def _same_value(actual: float | None, expected: float | None) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    return isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6)


def repeated_queries(evidence: Sequence[ToolEvidence]) -> list[Result]:
    """Return groups with identical executed SQL text and ordered parameters."""
    executions: dict[tuple[str, str], list[str]] = defaultdict(list)
    for item in evidence:
        if item.execution_status != "success" and item.summary_metrics.get("error_code") not in (
            "sql_scope_mismatch", "incomplete_traffic_shift",
        ):
            continue
        for sql, bindings in (
            (item.sql_query, item.parameters.get("bindings")),
            (item.parameters.get("sample_sql"), item.parameters.get("sample_bindings")),
        ):
            if isinstance(sql, str) and isinstance(bindings, list):
                executions[sql, json.dumps(bindings, sort_keys=True)].append(item.evidence_id)
    return [
        {"sql": _redact_text(sql, None), "bindings": json.loads(bindings), "evidence_ids": ids, "duplicates": len(ids) - 1}
        for (sql, bindings), ids in executions.items() if len(ids) > 1
    ]


def _evidence(report: DiagnosisReport, tool: str, *, purpose: str | None = None) -> ToolEvidence | None:
    return next((
        item for item in reversed(report.evidence_list)
        if item.tool_name == tool and item.execution_status == "success"
        and (purpose is None or item.parameters.get("purpose") == purpose)
    ), None)


def _hit(case: Case, report: DiagnosisReport) -> bool:
    """Score verified mechanism and target hits without using narrator text."""
    if report.status != "completed" or not report.validation_passed:
        return False
    lead = next(iter(report.top_contributors), None)
    if case.key == "S1":
        mix = report.metric_decomposition
        spend = _evidence(report, "safe_sql", purpose="ad_spend")
        return bool(
            lead and lead.segment == case.targets["channel"] and lead.contribution_value < 0 and mix
            and -mix.traffic_effect > max(abs(mix.cvr_effect), abs(mix.aov_effect))
            and spend and spend.parameters.get("channel_id") == case.targets["channel"]
            and (_number(spend.summary_metrics.get("ad_spend_delta")) or 0) < 0
        )
    if case.key == "S4":
        pair = _evidence(report, "safe_sql", purpose="traffic_shift")
        directions = {} if pair is None else {
            row["channel_id"]: row["traffic_delta"] > 0 for row in summarize_traffic_shift(pair)
            if row["traffic_delta"] != 0
        }
        return bool(case.targets["directions"]) and directions == case.targets["directions"]
    if case.key == "S5":
        split = _evidence(report, "paid_roas_decomposition")
        return bool(
            split and split.summary_metrics.get("dominant_factor") == "ad_spend"
            and split.summary_metrics.get("driver_channel") == case.targets["channel"]
            and (_number(split.summary_metrics.get("ad_spend_effect")) or 0) < 0
        )

    return bool(
        lead and (lead.dimension, lead.segment) == (case.targets["dimension"], case.targets["segment"])
        and lead.contribution_value < 0 and lead.is_significant
    )


def _model_usage(calls: Sequence[ModelCall], prices: Prices) -> Result:
    token_totals = _token_totals(calls)
    complete = sum(all(key in call["usage"] for key in ("prompt_tokens", "completion_tokens")) for call in calls)
    cost = None
    if complete == len(calls):
        cost = prices.estimate(token_totals["prompt_tokens"] or 0, token_totals["completion_tokens"] or 0)
    return {"requests": len(calls), "requests_with_usage": complete, "tokens": token_totals, "estimated_usd": cost}


def _diagnose(case: Case, make_client: Callable[[list[ModelCall]], EvaluationModel],
              prices: Prices, *, fixed: bool) -> Result:
    calls: list[ModelCall] = []
    client = make_client(calls)
    fallback_events = []
    started = perf_counter()
    graph = build_graph(
        case.database, as_of=case.as_of, planner=FixedPlanner(client) if fixed else client,
        fallback_events=fallback_events,
    )
    request = {
        "request_id": f"eval-{case.metric}-{case.day.isoformat()}", "target_date": case.day.isoformat(),
        "trigger_source": "manual_query", "metric_name": case.metric,
    }
    state = graph.invoke({"request": DiagnosisRequest.model_validate(request)})
    elapsed = perf_counter() - started
    report = state["draft_report"]
    duplicates = repeated_queries(state.get("evidence_store", ()))
    monitored = _evidence(report, "monitoring_baseline")
    lead = next(iter(report.top_contributors), None)
    return {
        "case": case.key, "metric": case.metric, "date": case.day.isoformat(),
        "status": report.status, "validation_passed": report.validation_passed,
        "completed": report.status == "completed" and report.validation_passed, "mechanism_hit": _hit(case, report),
        "leading_contributor": None if lead is None else {"dimension": lead.dimension, "segment": lead.segment},
        "expected_target": case.targets,
        "step_count": state["current_step"], "plan_steps": state["plan_steps"],
        "duplicate_queries": sum(group["duplicates"] for group in duplicates), "duplicate_query_groups": duplicates,
        "sql_retry_count": state["sql_retry_count"], "format_retry_count": state.get("format_retry_count", 0),
        "validation_errors": [_redact_text(error, None) for error in state.get("validation_errors", ())],
        "monitor_value": None if monitored is None else _number(monitored.summary_metrics.get("current_value")),
        "monitor_sql_present": monitored is not None, "fallback_used": bool(fallback_events),
        "transport_failures": client.transport_failures,
        "model_errors": [{"phase": call["phase"], **call["error"]} for call in calls if call["error"]],
        "elapsed_seconds": round(elapsed, 6), **_model_usage(calls, prices),
    }



def _sql_attempt(
    case: Case, context: Result, expected: float | None,
    make_client: Callable[[list[ModelCall]], EvaluationModel], prices: Prices,
    *, previous: Result | None = None,
) -> Result:
    calls: list[ModelCall] = []
    client = make_client(calls)
    started = perf_counter()
    payload = dict(context)
    if previous is not None:
        payload["previous_query"] = previous["sql"]
        payload["execution_error"] = previous["error"][:600]

    def finish(**result: Any) -> Result:
        return {
            "sql": None, "executed": False, "result_shape_valid": False,
            "metric_value": None, "correct": False, "error_code": None, "error": None,
            **result, "transport_failures": client.transport_failures,
            "elapsed_seconds": round(perf_counter() - started, 6), **_model_usage(calls, prices),
        }

    try:
        query = client._chat("synthesize", QUERY_PROMPT, payload, QueryProposal).sql
    except (PlannerUnavailable, ValidationError) as error:
        reason = "Query proposal did not match the output schema." if isinstance(error, ValidationError) else str(error)
        code = "api_transport_error" if client.transport_failures else "proposal_error"
        return finish(error_code=code, error=_redact_text(reason, None))

    try:
        _, tables = _bounded_select(query)
    except _RejectedQuery as error:
        return finish(sql=_redact_text(query, None), error_code="sql_rejected", error=str(error))
    if not tables or tables - QUERY_TABLES:
        return finish(
            sql=_redact_text(query, None), error_code="sql_rejected",
            error="Use the supplied fact and dimension tables to compute the requested metric.",
        )
    record = SafeSQLExecutor(case.database).execute(
        query, comparison_window={"target_date": case.day.isoformat()},
    )
    if record.execution_status != "success":
        return finish(
            sql=_redact_text(query, None), error_code=record.summary_metrics["error_code"],
            error=_redact_text(record.error_message or "", None),
        )
    shape_ok = (
        record.summary_metrics["returned_row_count"] == 1 and len(record.preview_rows) == 1
        and set(record.preview_rows[0]) == {"metric_value"}
    )
    raw_value = record.preview_rows[0]["metric_value"] if shape_ok else None
    value = _number(raw_value)
    shape_ok = shape_ok and (raw_value is None or value is not None)
    return finish(
        sql=_redact_text(query, None), executed=True, result_shape_valid=shape_ok, metric_value=value,
        correct=shape_ok and _same_value(value, expected),
    )


def _correct_query(first: Result, attempt: Callable[[Result], Result], *, max_retries: int) -> list[Result]:
    """Extend the shared first attempt only after an actual DuckDB execution error."""
    attempts = [first]
    for _ in range(max_retries):
        if attempts[-1]["error_code"] != "sql_execution_error":
            break
        attempts.append(attempt(attempts[-1]))
    return attempts


def _fake_openai(request: Request, **_: object) -> BytesIO:
    """Serve deterministic model responses and exercise the real adapter offline."""
    body = json.loads(request.data or b"{}")
    payload = json.loads(body["messages"][-1]["content"])
    if "steps_already_taken" in payload:
        if body["response_format"]["type"] != "json_schema" or not body["response_format"]["json_schema"]["strict"]:
            raise AssertionError("The dynamic baseline must request its frozen strict plan format.")
        steps = payload["steps_already_taken"]
        metric = payload["metric"]
        tool = "finish"
        if metric == "gmv" and not steps:
            tool = "shapley"
        elif "rank_dimension" not in steps:
            tool = "rank_dimension"
        elif metric == "gmv" and "ad_spend" not in steps:
            tool = "ad_spend"
        elif metric == "paid_roas" and steps.count("ad_spend") < 2:
            tool = "ad_spend"  # Replay the shape of the observed redundant spend lookup.
        answer = {"tool": tool, "sql": None, "dimension": None}
    elif "qualitative_findings" in payload:
        answer = {"executive_summary": "已对照历史数据整理诊断证据。", "unverified_hypotheses": ["核查相关业务记录。"]}
    else:
        answer = {"sql": _fake_sql(payload)}

    text = json.dumps(answer, ensure_ascii=False)
    # Fixed synthetic usage fixtures test summation without estimating live consumption from this run.
    return BytesIO(json.dumps({
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }).encode())


def _fake_sql(payload: Result) -> str:
    day = date.fromisoformat(payload["target_date"])
    metric = payload["metric"]
    sql_date = f"DATE '{day.isoformat()}'"
    if "semantic_context" not in payload and metric == "gmv":
        return f"SELECT SUM(order_amount) AS metric_value FROM fact_orders WHERE paid_date = {sql_date}"
    if "semantic_context" not in payload and metric == "paid_roas":
        return f"""
            SELECT SUM(o.order_amount) / NULLIF(SUM(a.ad_spend), 0) AS metric_value
            FROM fact_orders o JOIN fact_ad_spend a
              ON o.paid_date = a.date AND o.channel_id = a.channel_id AND o.region_id = a.region_id
            WHERE a.date = {sql_date} AND o.order_status = 'paid' AND o.is_test_account = FALSE
        """
    if metric == "gmv" and day == SCENARIO_DATES["S1"] and "execution_error" not in payload:
        return f"SELECT SUM(unknown_amount) AS metric_value FROM fact_orders WHERE paid_date = {sql_date}"
    query, _ = _metric_sql(_load_metric_registry(), metric)
    return f"SELECT metric_value FROM ({query.replace('?', sql_date)}) AS calculated(metric_value)"


def _sum_usage(items: Sequence[Result]) -> Result:
    tokens = {}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens"):
        values = [item["tokens"][field] for item in items if item["tokens"][field] is not None]
        tokens[field] = sum(values) if values or not items else None
    costs = [item["estimated_usd"] for item in items]
    return {
        "requests": sum(item["requests"] for item in items),
        "transport_failures": sum(item.get("transport_failures", 0) for item in items),
        "requests_with_usage": sum(item["requests_with_usage"] for item in items),
        "tokens": tokens, "estimated_usd": None if None in costs else round(sum(costs), 8),
    }


def _diagnosis_summary(rows: Sequence[Result]) -> Result:
    count = len(rows)
    return {
        "tasks": count, "completed": sum(row["completed"] for row in rows),
        "mechanism_hits": sum(row["mechanism_hit"] for row in rows),
        "validation_passed": sum(row["validation_passed"] for row in rows),
        "fallbacks": sum(row["fallback_used"] for row in rows),
        "average_steps": sum(row["step_count"] for row in rows) / count,
        "duplicate_queries": sum(row["duplicate_queries"] for row in rows),
        "average_seconds": sum(row["elapsed_seconds"] for row in rows) / count,
        **_sum_usage(rows),
    }


def _semantic_summary(rows: Sequence[Result]) -> Result:
    return {
        "tasks": len(rows), "sql_succeeded": sum(row["executed"] for row in rows),
        "metric_accurate": sum(row["correct"] for row in rows),
        "evidence_passed": sum(row["evidence_passed"] for row in rows),
        "proposal_errors": sum(row.get("error_code") == "proposal_error" for row in rows),
        "guard_rejections": sum(row.get("error_code") == "sql_rejected" for row in rows),
        "transport_errors": sum(row.get("error_code") == "api_transport_error" for row in rows),
    }


def _retry_summary(chains: Sequence[Sequence[Result]]) -> Result:
    first = [chain[0] for chain in chains]
    terminal = [chain[-1] for chain in chains]
    eligible = [chain for chain in chains if chain[0]["error_code"] == "sql_execution_error"]
    extra = [item for chain in chains for item in chain[1:]]
    recovered = sum(chain[-1]["executed"] for chain in eligible)
    return {
        "tasks": len(chains), "first_duckdb_errors": len(eligible),
        "first_guard_rejections": sum(item["error_code"] == "sql_rejected" for item in first),
        "first_timeouts": sum(item["error_code"] == "sql_timeout" for item in first),
        "first_proposal_errors": sum(item["error_code"] == "proposal_error" for item in first),
        "first_transport_errors": sum(item["error_code"] == "api_transport_error" for item in first),
        "recovered": recovered, "recovery_rate": recovered / len(eligible) if eligible else None,
        "sql_succeeded": sum(item["executed"] for item in terminal),
        "metric_accurate": sum(item["correct"] for item in terminal),
        "extra": {
            **_sum_usage(extra),
            "average_seconds_per_task": sum(item["elapsed_seconds"] for item in extra) / len(chains),
            "average_tokens_per_task": (
                sum(item["tokens"]["total_tokens"] or 0 for item in extra) / len(chains)
                if all(item["tokens"]["total_tokens"] is not None for item in extra) else None
            ),
        },
    }


def _estimate_budget(prices: Prices) -> Result:
    # Six earlier real diagnoses recorded 23 requests, including zero on the DQ halt.
    observed_requests, observed_input, observed_output = 23, 33_837, 5_264
    seeds, swaps, business = 2, 2, len(BUSINESS_CASES)
    diagnoses = business + swaps
    typical_dynamic = observed_requests + 4 * swaps
    typical_per_seed = typical_dynamic + diagnoses + 2 * business
    typical_requests = typical_per_seed * seeds
    free_sql_corrections = business * MAX_CORRECTIONS * seeds
    # A graph can execute six tool steps, or finish earlier. A finish decision is
    # counted in the same ceiling because it is only requested before step six.
    request_ceiling = seeds * (
        diagnoses * (MAX_STEPS + MAX_FORMAT_RETRIES + 2) + 2 * business
    ) + free_sql_corrections

    def project(requests: int) -> Result:
        return {
            "requests": requests,
            "usd_at_prior_usage": prices.estimate(
                requests * observed_input / observed_requests, requests * observed_output / observed_requests,
            ),
        }

    return {
        "seeds": seeds, "replay_modes_per_estimate": 1,
        "prior_model_requests": observed_requests, "prior_prompt_tokens": observed_input,
        "prior_completion_tokens": observed_output,
        "input_usd_per_million": prices.input_rate, "output_usd_per_million": prices.output_rate,
        "pricing_reference": PRICING_URL,
        "both_replay_modes": {
            "without_free_sql_corrections": project(2 * typical_requests),
            "with_all_free_sql_corrections": project(2 * (typical_requests + free_sql_corrections)),
            "request_ceiling": project(2 * request_ceiling),
        },
        "without_free_sql_corrections": project(typical_requests),
        "with_all_free_sql_corrections": project(typical_requests + free_sql_corrections),
        "request_ceiling": project(request_ceiling),
    }


@contextmanager
def _exclusive_run(output: Path) -> Iterator[None]:
    """Prevent two processes from measuring the same unfinished paid item."""
    target = output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.parent / f".{target.name}.lock"
    with closing(sqlite3.connect(lock, timeout=0)) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            raise ValueError(f"Could not lock the run directory: {output}") from error
        yield


class RunProgress:
    """Store finished items so that resuming never retries a recorded outcome."""

    def __init__(self, output: Path, settings: Result, *, resume: bool) -> None:
        self.checkpoints = output / "checkpoints"
        manifest = output / "run.json"
        if output.exists():
            if not resume or not manifest.is_file():
                raise FileExistsError(f"Choose a new report directory or resume a compatible run: {output}")
            self.manifest = json.loads(manifest.read_text(encoding="utf-8"))
            if self.manifest["settings"] != settings:
                raise ValueError("Resume requires the same evaluation code, mode, seeds, and options.")
        else:
            output.mkdir(parents=True, mode=0o700)
            self.manifest = {
                "run_id": uuid4().hex, "started_at": datetime.now(BUSINESS_TIME_ZONE).isoformat(),
                "settings": settings,
            }
            write_json_atomic(manifest, self.manifest)
        self.checkpoints.mkdir(exist_ok=True)

    def record(self, seed: int, case: str, arm: str, measure: Callable[[], Result]) -> Result:
        """Load a finished item or save the outcome before moving to the next."""
        target = self.checkpoints / f"{seed}-{case}-{arm}.json"
        if target.is_file():
            return json.loads(target.read_text(encoding="utf-8"))
        result = measure()
        write_json_atomic(target, result)
        return result


def _evaluate_seed(
    seed: int, split: DataSplit, replay: ReplayMode, scratch: Path,
    make_client: Callable[[list[ModelCall]], EvaluationModel], prices: Prices,
    progress: RunProgress, *, sql_smoke: bool,
) -> Result:
    cases = _fixture_cases(scratch, seed, split, replay, sql_smoke=sql_smoke)
    probes = cases[:len(BUSINESS_CASES)]
    expected = _semantic_challenges(probes)
    fixed, dynamic = [], []
    if not sql_smoke:
        for case in cases:
            fixed.append(progress.record(seed, case.key, "fixed", lambda: _diagnose(case, make_client, prices, fixed=True)))
            dynamic.append(progress.record(seed, case.key, "dynamic", lambda: _diagnose(case, make_client, prices, fixed=False)))
    dynamics = {row["case"]: row for row in dynamic}

    retriever = SemanticRetriever()
    ddl = _ddl(probes[0].database)
    bare, semantic, production, repaired = [], [], [], []
    for case in probes:
        gold = expected[case.key]
        prompt_input = {"metric": case.metric, "target_date": case.day.isoformat(), "ddl": ddl}
        with_context = {**prompt_input, "semantic_context": retriever.retrieve(metric_name=case.metric)}
        first_bare = progress.record(
            seed, case.key, "ddl-only", lambda: _sql_attempt(case, prompt_input, gold, make_client, prices),
        )
        first_semantic = progress.record(
            seed, case.key, "with-semantics", lambda: _sql_attempt(case, with_context, gold, make_client, prices),
        )

        correction_number = 0

        def try_correction(previous: Result) -> Result:
            nonlocal correction_number
            correction_number += 1
            return progress.record(
                seed, case.key, f"sql-repair-{correction_number}",
                lambda: _sql_attempt(case, with_context, gold, make_client, prices, previous=previous),
            )

        corrections = _correct_query(first_semantic, try_correction, max_retries=MAX_CORRECTIONS)
        for tier, attempt in ((bare, first_bare), (semantic, first_semantic)):
            tier.append({"case": case.key, "expected_value": gold, **attempt, "evidence_passed": attempt["correct"]})
        if diagnosis := dynamics.get(case.key):
            adopted = diagnosis["monitor_sql_present"]
            correct = adopted and _same_value(diagnosis["monitor_value"], gold)
            production.append({
                "case": case.key, "expected_value": gold, "executed": adopted,
                "metric_value": diagnosis["monitor_value"], "correct": correct,
                "evidence_passed": correct and diagnosis["completed"],
            })
        repaired.append({"case": case.key, "expected_value": gold, "attempts": corrections})

    # Tier 3 and the paired retry arms share runs. Each physical call is counted once.
    incurred = _sum_usage([*fixed, *dynamic, *bare, *semantic, *(
        correction for row in repaired for correction in row["attempts"][1:]
    )])
    return {
        "seed": seed,
        "scheduling": {"fixed": fixed, "dynamic": dynamic},
        "semantics": {"ddl_only": bare, "semantic_context": semantic, "production_reference": production},
        "sql_repair": repaired, "usage": incurred,
    }


def _public_results(results: Result) -> Result:
    """Keep the metrics and case outcomes without SQL, bindings or error text."""
    header = {name: results[name] for name in (
        "baseline", "protocol", "run_id", "started_at", "mode", "scope", "model", "data_split", "replay", "seeds",
        "prices", "api_requests", "api_usd_estimate", "usage", "held_out_budget", "summary", "prior_real_smoke",
    )}
    diagnosis_fields = (
        "case", "metric", "date", "status", "validation_passed", "completed", "mechanism_hit",
        "step_count", "duplicate_queries", "elapsed_seconds", "requests", "transport_failures", "tokens",
        "format_retry_count", "sql_retry_count", "fallback_used",
    )
    sql_fields = (
        "case", "executed", "result_shape_valid", "correct", "error_code",
        "evidence_passed", "elapsed_seconds", "requests", "transport_failures", "tokens",
    )

    def pick(row: Result, fields: Sequence[str]) -> Result:
        return {name: row[name] for name in fields if name in row}

    return {
        **header,
        "runs": [
            {
                "seed": run["seed"],
                "scheduling": {
                    arm: [pick(row, diagnosis_fields) for row in rows]
                    for arm, rows in run["scheduling"].items()
                },
                "semantics": {
                    tier: [pick(row, sql_fields) for row in rows]
                    for tier, rows in run["semantics"].items()
                },
                "sql_repair": [
                    {"case": row["case"], "attempts": [pick(attempt, sql_fields) for attempt in row["attempts"]]}
                    for row in run["sql_repair"]
                ],
            }
            for run in results["runs"]
        ],
    }


def _publish_results(output: Path, results: Result, markdown: str) -> None:
    """Archive a redacted result pair using a new directory."""
    public = _public_results(results)
    if output.exists():
        existing = output / "results.json"
        if existing.is_file() and json.loads(existing.read_text(encoding="utf-8")) == public:
            return
        raise FileExistsError(f"Choose a fresh archive path under eval/reports: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ablation-archive-", dir=output.parent) as temporary:
        staging = Path(temporary) / "report"
        staging.mkdir()
        write_json_atomic(staging / "results.json", public)
        write_text_atomic(staging / "report.md", markdown)
        staging.rename(output)


def run_ablations(
    output: Path, *, seeds: Sequence[int] = (DEVELOPMENT_SEED,), split: DataSplit = "development",
    replay: ReplayMode = "continuous", dry_run: bool = True, prices: Prices = Prices(),
    sql_smoke: bool = False, resume: bool = False, publish_dir: Path | None = None,
) -> Result:
    """Run the paired experiments with local checkpoints and an optional redacted archive."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one seed, with no duplicate seeds.")
    if dry_run and split != "development":
        raise ValueError("The scripted dry run is for development data.")
    if split == "development" and set(seeds) - set(DEV_SEEDS):
        raise ValueError(f"Use a development seed from {DEV_SEEDS}.")
    if split == "held_out" and set(seeds).intersection(DEV_SEEDS):
        raise ValueError("A held-out run requires seeds outside the development set.")
    if sql_smoke and (split != "development" or tuple(seeds) != (DEVELOPMENT_SEED,)):
        raise ValueError("The SQL smoke run uses development seed 42.")
    if output.resolve().is_relative_to(PUBLIC_REPORTS.resolve()):
        raise ValueError("Keep raw evaluation output outside eval/reports. Use --publish-dir for redacted results.")
    if publish_dir is not None:
        if not publish_dir.resolve().is_relative_to(PUBLIC_REPORTS.resolve()) or publish_dir.resolve() == PUBLIC_REPORTS.resolve():
            raise ValueError("Use a dedicated --publish-dir under eval/reports.")
        if publish_dir.exists() and not resume:
            raise FileExistsError(f"Choose a fresh archive path: {publish_dir}")
    if any(not isfinite(rate) or rate < 0 for rate in (prices.input_rate, prices.output_rate)):
        raise ValueError("Prices must be finite and nonnegative.")
    if not dry_run:
        verify_baseline()
    protocol = protocol_revision(held_out=split == "held_out")
    key = "offline-placeholder" if dry_run else os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY for a live run.")

    def client(calls: list[ModelCall]) -> EvaluationModel:
        return EvaluationModel(api_key=key, call_records=calls)

    settings = {
        "protocol": protocol, "model": MODEL, "replay": replay, "data_split": split, "seeds": list(seeds),
        "mode": "offline_simulation" if dry_run else "live", "scope": "sql_smoke" if sql_smoke else "all",
        "prices": {"input": prices.input_rate, "output": prices.output_rate},
    }
    with _exclusive_run(output):
        progress = RunProgress(output, settings, resume=resume)
        with _model_transport(dry_run), TemporaryDirectory(prefix="datapilot-ablation-") as temporary:
            runs = [
                _evaluate_seed(seed, split, replay, Path(temporary) / str(seed), client, prices, progress, sql_smoke=sql_smoke)
                for seed in seeds
            ]

        fixed = [row for run in runs for row in run["scheduling"]["fixed"]]
        dynamic = [row for run in runs for row in run["scheduling"]["dynamic"]]
        chains = [row["attempts"] for run in runs for row in run["sql_repair"]]
        usage = _sum_usage([run["usage"] for run in runs])
        results = {
            **settings, "run_id": progress.manifest["run_id"], "started_at": progress.manifest["started_at"],
            "baseline": {"tag": BASELINE_TAG, "revision": BASELINE_REVISION},
            "api_requests": 0 if dry_run else usage["requests"], "api_usd_estimate": 0.0 if dry_run else usage["estimated_usd"],
            "usage": usage, "runs": runs, "held_out_budget": _estimate_budget(prices),
            "summary": {
                "exp1_scheduling": {} if sql_smoke else {"fixed": _diagnosis_summary(fixed), "dynamic": _diagnosis_summary(dynamic)},
                "exp2_semantics": {
                    tier: _semantic_summary([row for run in runs for row in run["semantics"][tier]])
                    for tier in ("ddl_only", "semantic_context", "production_reference")
                },
                "exp3_sql_repair": {"no_repair": _retry_summary([chain[:1] for chain in chains]),
                                    "up_to_two_repairs": _retry_summary(chains)},
            },
            "prior_real_smoke": {
                "source": "docs/BAD_CASES.md", "before_completed": 0, "after_completed": 5, "business_cases": 5,
                "after_first_pass_plan_schema": 18, "after_plan_requests": 18,
                "interpretation": "before_after_package_change",
            },
        }
        markdown = render_markdown(results)
        write_json_atomic(output / "results.json", results)
        write_text_atomic(output / "report.md", markdown)
        if publish_dir is not None:
            _publish_results(publish_dir, results, markdown)
        return results


@contextmanager
def _model_transport(dry_run: bool) -> Iterator[None]:
    if dry_run:
        with patch("src.agent.prompts.urlopen", _fake_openai):
            yield
    else:
        yield


def _usd(amount: float | None) -> str:
    return "待对账" if amount is None else f"${amount:.5f}"


def render_markdown(results: Result) -> str:
    """Render experiment metrics with denominators and scope qualifications."""
    mode = "离线模拟，API 支出为零" if results["mode"] == "offline_simulation" else "真实模型"
    summary = results["summary"]
    protocol = results["protocol"]
    commit = protocol["commit"] or "开发工作区"
    lines = [
        "# DataPilot 消融评测 / Ablation Evaluation", "",
        f"- 模式（Mode）{mode} · {results['scope']}",
        f"- 诊断基线（Baseline）{BASELINE_TAG} · {BASELINE_REVISION[:7]}",
        f"- 评测版本（Protocol）{commit} · {protocol['committed_at'] or '尚未预注册'}",
        f"- 数据（Data）{results['data_split']} · {results['replay']} · seeds {results['seeds']}",
        f"- 真实 API 请求 {results['api_requests']} 次 · 模型接口失败 {results['usage']['transport_failures']} 次"
        f" · 估算支出 {_usd(results['api_usd_estimate'])}",
    ]
    if summary["exp1_scheduling"]:
        lines.extend([
            "", "## Exp 1 调度与成本 / Scheduling and Cost", "",
            f"固定流程与动态调度共享工具、合法维度、口径、证据核验、成文模型及 {MAX_STEPS} 步上限。"
            "所有任务从人工入口发起，评价诊断表现。重复数按已执行的 SQL 文本与有序绑定逐次比较，第 2 次起计数。",
            "",
            "| 调度 | 验证完成 | 机制及对象命中 | 成文回退 | 平均工具步数 | 重复查询 | 模型请求 | 接口失败 | 输入 / 输出 Token | 估算费用 | 平均秒 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for arm, label in (("fixed", "固定流程"), ("dynamic", "受约束动态")):
            row = summary["exp1_scheduling"][arm]
            tokens = row["tokens"]
            lines.append(
                f"| {label} | {row['completed']}/{row['tasks']} | {row['mechanism_hits']}/{row['tasks']} | "
                f"{row['fallbacks']} | {row['average_steps']:.2f} | {row['duplicate_queries']} | "
                f"{row['requests']} | {row['transport_failures']} | {tokens['prompt_tokens']} / {tokens['completion_tokens']} | "
                f"{_usd(row['estimated_usd'])} | {row['average_seconds']:.3f} |"
            )
    if results["mode"] == "offline_simulation":
        lines.extend(["", "工具执行、评分和计时来自本地运行。模型动作与用量来自模拟。"])
    lines.extend([
        "", "## Exp 2 语义层 / Semantic Context", "",
        "前两组共享 DDL、提示、模型、只读安全执行器及首发预算，唯一输入差异是语义上下文。"
        "临时合成库调整了原本已无效的订单，专门暴露退款单与测试账号漏过滤。Paid ROAS 用例覆盖直接关联造成的花费重复计算。"
        "生产组复用动态 Agent 的同日指标证据和整份报告核验，作为系统参照。",
        "",
        "| 版本 | SQL 成功 | 业务口径准确 | 证据通过 | 提案错误 | SQL 校验拒绝 | 接口失败 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tier, label in (("ddl_only", "仅 DDL"), ("semantic_context", "DDL + 语义"),
                        ("production_reference", "冻结生产参照")):
        row = summary["exp2_semantics"][tier]
        count = row["tasks"]
        if count:
            lines.append(
                f"| {label} | {row['sql_succeeded']}/{count} | {row['metric_accurate']}/{count} | "
                f"{row['evidence_passed']}/{count} | {row['proposal_errors']} | {row['guard_rejections']} | {row['transport_errors']} |"
            )
    lines.extend([
        "", "## Exp 3 SQL 纠错 / SQL Repair", "",
        "每个任务复用同一个带语义首发查询。只有 DuckDB 执行报错才产生纠错机会。"
        "SQL 校验拒绝、执行超时、模型提案错误和接口失败单列。零机会记为 N/A。",
        "",
        "| 重试预算 | 首发 DuckDB 报错 | SQL 校验拒绝 / 超时 / 提案错误 / 接口失败 | 纠错恢复 | 最终 SQL 成功 | 最终口径准确 | 额外请求 | 额外 Token / 任务 | 额外秒 / 任务 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, label in (("no_repair", "0 次"), ("up_to_two_repairs", "最多 2 次")):
        row = summary["exp3_sql_repair"][arm]
        eligible, count, extra = row["first_duckdb_errors"], row["tasks"], row["extra"]
        recovery = f"{row['recovered']}/{eligible}" if eligible else "N/A"
        tokens = extra["average_tokens_per_task"]
        lines.append(
            f"| {label} | {eligible}/{count} | {row['first_guard_rejections']} / {row['first_timeouts']} / "
            f"{row['first_proposal_errors']} / {row['first_transport_errors']} | {recovery} | "
            f"{row['sql_succeeded']}/{count} | {row['metric_accurate']}/{count} | "
            f"{extra['requests']} | {tokens if tokens is not None else '—'} | {extra['average_seconds_per_task']:.3f} |"
        )
    if results["mode"] == "offline_simulation":
        lines.extend(["", "模拟模型在首发返回了一个列名错误，DuckDB 实际执行并报错。恢复结果用于验证计数与评分。"])
    budget = results["held_out_budget"]
    base, high, ceiling = (
        budget[key] for key in ("without_free_sql_corrections", "with_all_free_sql_corrections", "request_ceiling")
    )
    both_modes = budget["both_replay_modes"]
    both_base = both_modes["without_free_sql_corrections"]
    both_high = both_modes["with_all_free_sql_corrections"]
    lines.extend([
        "", "## 两个留出种子的预算 / Held-out Budget", "",
        f"每种回放模式预计 {base['requests']}–{high['requests']} 次请求，"
        f"按上批 23 次真实调用的平均 Token 用量估计为 {_usd(base['usd_at_prior_usage'])}–{_usd(high['usd_at_prior_usage'])} USD。",
        f"脚本请求上限为每种回放模式 {ceiling['requests']} 次，按同一用量折算为 "
        f"{_usd(ceiling['usd_at_prior_usage'])} USD。账单仍取决于实际 Token 用量。",
        f"如果分别跑连续回放与隔离回放，合计预计 {both_base['requests']}–{both_high['requests']} 次，"
        f"费用约 {_usd(both_base['usd_at_prior_usage'])}–{_usd(both_high['usd_at_prior_usage'])} USD。",
        f"按每百万输入 ${budget['input_usd_per_million']:.2f}、输出 ${budget['output_usd_per_million']:.2f}，"
        f"以未缓存的标准价估算。 [官方模型定价]({PRICING_URL})",
        "", "## 已归档的真实复测 / Prior Smoke Rerun", "",
        "规划接口修复前，业务场景完成 0/5。修复后完成 5/5，18/18 次规划请求首答通过。"
        "这次前后复测同时调整了接口约束和提示词，记录在 docs/BAD_CASES.md。",
    ])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """Run the offline scorer or explicitly request standard Luna API calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="Run with simulated model replies and real local DuckDB.")
    modes.add_argument("--llm-model", choices=(MODEL,), help="Run with the real model.")
    parser.add_argument("--seed", dest="seeds", type=int, action="append", help="Repeat for a paired run across seeds.")
    parser.add_argument("--data-split", choices=get_args(DataSplit), default="development")
    parser.add_argument("--replay", choices=(*get_args(ReplayMode), "both"), default="continuous")
    parser.add_argument("--sql-smoke", action="store_true", help="Run only the S1 and S5 free-SQL probes on seed 42.")
    parser.add_argument("--output-dir", type=Path, help="Directory for local reports and checkpoints.")
    parser.add_argument("--resume", action="store_true", help="Continue the same run from --output-dir.")
    parser.add_argument("--publish-dir", type=Path, help="Archive redacted JSON and Markdown under eval/reports.")
    parser.add_argument("--input-usd-per-million", type=float, default=Prices.input_rate)
    parser.add_argument("--output-usd-per-million", type=float, default=Prices.output_rate)
    args = parser.parse_args(argv)
    if args.resume and args.output_dir is None:
        parser.error("--resume needs the original --output-dir.")
    if args.sql_smoke and args.replay == "both":
        parser.error("Choose one replay mode for the small SQL smoke test.")

    now = datetime.now(BUSINESS_TIME_ZONE)
    mode = "dry" if args.dry_run else "live"
    output = args.output_dir or OUTPUT_ROOT / f"{now:%Y%m%dT%H%M%S%z}_{mode}_{args.replay}_{uuid4().hex[:8]}"
    replays = ("continuous", "isolated") if args.replay == "both" else (args.replay,)
    if args.replay == "both" and not args.resume:
        for root in (output, args.publish_dir):
            if root is not None and any((root / replay).exists() for replay in replays):
                parser.error(f"Choose a new run or archive directory: {root}")
    for replay in replays:
        target = output / replay if args.replay == "both" else output
        archive = args.publish_dir
        if archive is not None and args.replay == "both":
            archive = archive / replay
        try:
            result = run_ablations(
                target, seeds=args.seeds or (DEVELOPMENT_SEED,), split=args.data_split, replay=replay,
                dry_run=args.dry_run, prices=Prices(args.input_usd_per_million, args.output_usd_per_million),
                sql_smoke=args.sql_smoke, resume=args.resume, publish_dir=archive,
            )
        except (ValueError, FileExistsError) as error:
            parser.error(str(error))
        print(f"报告目录 {target.resolve()}")
        if archive is not None:
            print(f"脱敏归档 {archive.resolve()}")
        print(f"{result['mode']} · {replay} · seeds {result['seeds']} · API 请求 {result['api_requests']} 次")
        if args.sql_smoke:
            probes = [attempt for run in result["runs"] for row in run["sql_repair"] for attempt in row["attempts"][1:]]
            probes.extend(row for run in result["runs"] for tier in ("ddl_only", "semantic_context")
                          for row in run["semantics"][tier])
            parsing = sum(row["error_code"] == "proposal_error" for row in probes)
            transport = result["usage"]["transport_failures"]
            blocked = sum(row["error_code"] == "sql_rejected" for row in probes)
            print(f"自由 SQL 提案错误 {parsing} · 接口失败 {transport} · SQL 校验拒绝 {blocked}")
            if parsing or transport:
                parser.exit(1, "开发冒烟有失败条目，请先核对本地报告。\n")


if __name__ == "__main__":
    main()
