"""Local Streamlit replay of DataPilot reports and their verified evidence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import json
from math import isfinite
from pathlib import Path
from typing import Annotated, Any

import duckdb
from pydantic import BaseModel, ConfigDict, Field, ValidationError
import streamlit as st

from data.generate_data import SCENARIO_DATES
from demo.cloud_runtime import MODEL, NoMonitorEvent, begin_run, demo_data
from demo.nl_router import MAX_QUESTION_LENGTH, NLRouteResult
from demo.replay_validation import validate_archived_report
from src.contracts.schemas import DiagnosisReport, MetricName, ReportStatus, ToolEvidence
from src.validation.evidence_checker import summarize_traffic_shift, validate_diagnosis_report

ROOT = Path(__file__).resolve().parent
REPORTS_ROOT = ROOT / "demo_fixtures"
EVAL_REPORTS = ROOT / "eval/reports"
LUNA_STANDARD_RATES = (0.10, 0.50)  # USD per million uncached input and output tokens.
MetricCounts = Annotated[int, Field(ge=0)]

METRICS: dict[MetricName, str] = {
    "gmv": "成交额 GMV", "traffic": "访问流量", "cvr": "转化率 CVR",
    "aov": "客单价 AOV", "paid_roas": "付费 ROAS",
}
STATUSES = {
    "completed": ("诊断完成", "green"),
    "halted_dq_issue": ("质检阻断", "orange"),
    "insufficient_evidence": ("证据不足", "orange"),
    "failed_max_retries": ("达到重试上限", "red"),
}
TOOL_LABELS = {
    "dq_gate": "数据质检", "gmv_shapley": "Shapley 归因",
    "dimension_scan": "多维初筛", "dimension_contribution": "维度贡献",
    "paid_roas_decomposition": "ROAS 分子与分母拆解",
    "safe_sql": "只读 SQL 下钻", "monitoring_baseline": "监控基线复核",
}
TEST_LABELS = {
    "two_proportion_z": "双比例 Z", "fisher_exact": "Fisher 精确检验",
    "welch_t": "Welch t", "insufficient_sample": "样本不足", "not_applicable": "描述性比较",
}
TEST_TARGETS = {"traffic_share": "访问占比", "cvr": "分组转化率", "segment_aov": "分组客单价"}
UNIT_LABELS = {"CNY": "元", "pct_points": "百分点", "ratio": "倍", "sessions": "次访问"}


@dataclass(frozen=True)
class Scenario:
    """A development replay that can be selected without submitting a query."""

    label: str
    day: date
    metric: MetricName
    expected_status: ReportStatus = "completed"


SCENARIOS = {
    "S1": Scenario("付费流量下降", SCENARIO_DATES["S1"], "gmv"),
    "S2": Scenario("东区转化率下降", SCENARIO_DATES["S2"], "cvr"),
    "S3": Scenario("电子品类客单价下降", SCENARIO_DATES["S3"], "aov"),
    "S4": Scenario("渠道流量对冲", SCENARIO_DATES["S4"], "gmv"),
    "S5": Scenario("付费 ROAS 下滑", SCENARIO_DATES["S5"], "paid_roas"),
    "S6": Scenario("订单数据延迟", SCENARIO_DATES["S6"], "gmv", "halted_dq_issue"),
    "S7": Scenario("订单主键重复", SCENARIO_DATES["S7"], "gmv", "halted_dq_issue"),
}


class TraceStep(BaseModel):
    """The fields from a saved tool call that are useful in the timeline."""

    step_id: MetricCounts
    evidence_id: str
    tool_name: str
    execution_status: str
    is_retry: bool = False


class ReplayTrace(BaseModel):
    """Read only the trace fields that the demo displays or matches."""

    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    started_at: datetime
    target_date: date
    metric_name: MetricName
    request_id: str
    trigger_source: str
    model: str
    status: ReportStatus
    validation_passed: bool
    elapsed_seconds: Annotated[float, Field(ge=0)]
    llm_call_count: MetricCounts
    usage_reported_call_count: MetricCounts | None = None
    prompt_tokens: MetricCounts | None = None
    completion_tokens: MetricCounts | None = None
    total_tokens: MetricCounts | None = None
    fallback_used: bool = False
    sql_retry_count: MetricCounts = 0
    format_retry_count: MetricCounts = 0
    tool_calls: list[TraceStep]
    execution_engine: str | None = None
    detector_status: str | None = None


@dataclass(frozen=True)
class Replay:
    """A matched report and trace from one completed artifact write."""

    directory: Path
    report: DiagnosisReport
    trace: ReplayTrace


def load_replay(directory: Path) -> Replay | None:
    """Accept a complete, consistent report/trace pair and ignore malformed rows."""
    try:
        report = DiagnosisReport.model_validate_json((directory / "report.json").read_bytes())
        trace = ReplayTrace.model_validate_json((directory / "trace.json").read_bytes())
    except (OSError, ValidationError):
        return None
    if (trace.request_id != report.request_id or trace.status != report.status
            or trace.validation_passed != report.validation_passed
            or report.dq_summary.get("target_date") != trace.target_date.isoformat()):
        return None
    return Replay(directory, report, trace)


def find_replays(root: Path, scenario: Scenario) -> list[Replay]:
    """Prefer a verified sample with the expected outcome, then the latest run."""
    choices = []
    for path in root.glob("*/trace.json"):
        if path.parent.name.startswith(".") or path.parent.is_symlink():
            continue
        replay = load_replay(path.parent)
        if replay is not None and (replay.trace.target_date, replay.trace.metric_name) == (scenario.day, scenario.metric):
            choices.append(replay)
    return sorted(choices, key=lambda record: (
        record.report.validation_passed and record.report.status == scenario.expected_status,
        record.trace.model == MODEL, record.trace.started_at.timestamp(),
    ), reverse=True)


def _usd(trace: ReplayTrace) -> str:
    if trace.llm_call_count == 0:
        return "$0.00"
    if (trace.model != MODEL or trace.usage_reported_call_count != trace.llm_call_count
            or trace.prompt_tokens is None or trace.completion_tokens is None):
        return "—"
    price_in, price_out = LUNA_STANDARD_RATES
    return f"${(price_in * trace.prompt_tokens + price_out * trace.completion_tokens) / 1_000_000:.5f}"


def _number(value: object, unit: str = "", *, signed: bool = False) -> str:
    if type(value) not in (int, float) or not isfinite(value):
        return "—"
    pattern = "+,.2f" if signed else ",.2f"
    return f"{value:{pattern}} {UNIT_LABELS.get(unit, unit)}".strip()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return content if isinstance(content, dict) else {}


def _fraction(row: dict[str, Any], count: str, total: str = "tasks") -> str:
    return f"{row[count]}/{row[total]}"


def _evaluation_panel(root: Path) -> None:
    st.markdown("#### Phase 3 留出评测")
    measurements = {}
    for replay, label in (("continuous", "连续回放"), ("isolated", "隔离回放")):
        result = _read_json(root / "phase3-ablations" / replay / "results.json")
        try:
            output = result["summary"]
            fixed = output["exp1_scheduling"]["fixed"]
            dynamic = output["exp1_scheduling"]["dynamic"]
            bare = _fraction(output["exp2_semantics"]["ddl_only"], "metric_accurate")
            semantic = _fraction(output["exp2_semantics"]["semantic_context"], "metric_accurate")
            repair = output["exp3_sql_repair"]["up_to_two_repairs"]
            fixed_label = _fraction(fixed, "completed")
            if fixed["fallbacks"]:
                fixed_label += f"（{fixed['fallbacks']} 次回退）"
            opportunities = str(repair["first_duckdb_errors"])
            if repair["recovery_rate"] is None:
                opportunities += " · 恢复率 N/A"
            fixed_tokens = fixed["tokens"]["total_tokens"]
            dynamic_tokens = dynamic["tokens"]["total_tokens"]
            multiple = f"{dynamic_tokens / fixed_tokens:.2f} 倍" if fixed_tokens and dynamic_tokens is not None else "—"
            measurements[label] = {
                "口径正确 仅 DDL → 语义": f"{bare} → {semantic}",
                "诊断完成 固定 / 动态": f"{fixed_label} / {_fraction(dynamic, 'completed')}",
                "重复查询 固定 / 动态": f"{fixed['duplicate_queries']} / {dynamic['duplicate_queries']}",
                "Token 动态 / 固定": multiple,
                "首发 SQL 执行报错": opportunities,
            }
        except (KeyError, TypeError):
            continue
    if not measurements:
        st.caption("本机暂无正式留出报告。")
        return
    signals = next(iter(measurements.values()))
    rows = [{"指标": signal, **{mode: values[signal] for mode, values in measurements.items()}} for signal in signals]
    st.dataframe(rows, hide_index=True, width="stretch")
    monitoring = _read_json(root / "monitoring_holdout_report.json")
    try:
        summary = monitoring["summary"]
        false_alerts = summary["clean_false_positives"]["any_metric"]
        continuous = summary["replays"]["continuous"]
        s5 = continuous["scenario_detection"]["S5"]["metrics"]["paid_roas"]["downward"]
        sunday = continuous["sunday_control"]["any_metric"]
        dq = continuous["dq_halts"]
        st.caption(
            f"同一批种子的两种回放 · 任一指标误报 {_fraction(false_alerts, 'count', 'denominator')} · "
            f"S5 告警 {_fraction(s5, 'count', 'denominator')} · S6 / S7 质检阻断 "
            f"{_fraction(dq['S6'], 'count', 'denominator')} / {_fraction(dq['S7'], 'count', 'denominator')} · "
            f"S8 周日误报 {_fraction(sunday, 'count', 'denominator')}"
        )
    except (KeyError, TypeError):
        st.caption("本机暂无留出监控汇总。")


def _effect_chart(title: str, effects: list[tuple[str, float]], unit: str) -> None:
    labels = [label for label, _ in effects]
    st.markdown(f"#### {title}")
    st.vega_lite_chart(
        {
            "data": {"values": [{"项目": label, "贡献": value} for label, value in effects]},
            "mark": {"type": "bar", "cornerRadiusEnd": 4},
            "encoding": {
                "x": {"field": "贡献", "type": "quantitative", "title": f"贡献（{UNIT_LABELS.get(unit, unit)}）",
                      "scale": {"zero": True}},
                "y": {"field": "项目", "type": "nominal", "sort": labels, "title": None},
                "color": {"condition": {"test": "datum['贡献'] < 0", "value": "#be593a"}, "value": "#158178"},
                "tooltip": [{"field": "项目", "type": "nominal"},
                            {"field": "贡献", "type": "quantitative", "format": "+,.3f"}],
            },
            "height": max(98, 30 * len(effects)),
        },
        width="stretch",
    )
    st.caption(" · ".join(f"{label} {_number(value, unit, signed=True)}" for label, value in effects))


def _contribution_table(report: DiagnosisReport, sources: dict[str, ToolEvidence]) -> None:
    if not report.top_contributors:
        return
    rows = []
    for row in report.top_contributors:
        evidence = sources[row.evidence_id]
        target = evidence.parameters.get("significance_target")
        method = TEST_LABELS.get(row.test_method, row.test_method)
        if isinstance(target, str) and target in TEST_TARGETS:
            method = f"{TEST_TARGETS[target]} · {method}"
        rows.append({
            "分组": row.segment,
            "基线分摊": _number(row.baseline_val, evidence.unit),
            "当日分摊": _number(row.current_val, evidence.unit),
            "贡献": _number(row.contribution_value, evidence.unit, signed=True),
            "占净变化": "—" if row.contribution_pct is None else f"{row.contribution_pct:+.1%}",
            "检验": method,
            "p 值": "—" if row.p_value is None else f"{row.p_value:.3g}",
            "达显著门槛": "—" if row.p_value is None else ("是" if row.is_significant else "否"),
            "证据": row.evidence_id,
        })
    st.markdown("#### 维度贡献")
    st.dataframe(rows, hide_index=True, width="stretch")


def _attribution(report: DiagnosisReport, sources: dict[str, ToolEvidence]) -> None:
    decomposition = report.metric_decomposition
    roas = next((item for item in sources.values() if item.tool_name == "paid_roas_decomposition"), None)
    if decomposition is not None:
        effects = [("访问流量", decomposition.traffic_effect), ("转化率", decomposition.cvr_effect),
                   ("客单价", decomposition.aov_effect)]
        _effect_chart("成交额 Shapley 拆解", effects, "CNY")
        st.caption(f"归因基线 {_number(decomposition.baseline_gmv, 'CNY')} · "
                   f"净变化 {_number(decomposition.total_delta, 'CNY', signed=True)} · 证据 {decomposition.evidence_id}")
    elif roas is not None:
        values = roas.summary_metrics
        paid_gmv, ad_spend = values.get("paid_gmv_effect"), values.get("ad_spend_effect")
        if type(paid_gmv) in (float, int) and type(ad_spend) in (float, int):
            _effect_chart("付费 ROAS 描述性拆解", [("付费成交额", paid_gmv), ("广告花费", ad_spend)], "ratio")
        driver = values.get("driver_channel")
        for row in roas.preview_rows:
            if row.get("channel_id") == driver:
                share = row.get("ad_spend_delta_share")
                share_label = f"{share:.1%}" if type(share) in (int, float) else "—"
                st.dataframe([{
                    "成本驱动渠道": driver, "历史 CPC": _number(row.get("baseline_cpc"), "CNY"),
                    "当日 CPC": _number(row.get("current_cpc"), "CNY"),
                    "花费变化": _number(row.get("ad_spend_delta"), "CNY", signed=True),
                    "占总花费变化": share_label, "证据": roas.evidence_id,
                }], hide_index=True, width="stretch")
                break
    elif report.top_contributors:
        unit = sources[report.top_contributors[0].evidence_id].unit
        _effect_chart("分组贡献对比",
                      [(row.segment, row.contribution_value) for row in report.top_contributors], unit)

    _contribution_table(report, sources)
    dual = next((item for item in reversed(list(sources.values()))
                 if item.tool_name == "safe_sql" and item.parameters.get("purpose") == "traffic_shift"), None)
    if dual is not None:
        shifts = summarize_traffic_shift(dual)
        if shifts:
            st.markdown("#### 渠道流量对冲")
            st.dataframe([
                {
                    "渠道": row["channel_id"], "历史访问": _number(row["baseline_sessions"], "sessions"),
                    "当日访问": _number(row["current_sessions"], "sessions"),
                    "访问变化": _number(row["traffic_delta"], "sessions", signed=True),
                    "历史花费": _number(row["baseline_ad_spend"], "CNY"),
                    "当日花费": _number(row["current_ad_spend"], "CNY"),
                    "证据": dual.evidence_id,
                } for row in shifts
            ], hide_index=True, width="stretch")


def _evidence_drawer(sources: dict[str, ToolEvidence], *, key: str) -> None:
    if not sources:
        return
    st.markdown("**已核验的工具证据**")
    ids = sorted(sources, key=lambda key: (
        sources[key].tool_name != "safe_sql", not bool(sources[key].sql_query), sources[key].step_id,
    ))
    evidence_id = st.selectbox(
        "证据记录", ids,
        format_func=lambda key: f"{TOOL_LABELS.get(sources[key].tool_name, sources[key].tool_name)} · {key}",
        key=f"evidence-{key}",
    )
    evidence = sources[evidence_id]
    if evidence.sql_query:
        st.code(evidence.sql_query, language="sql")
    sample_sql = evidence.parameters.get("sample_sql")
    if isinstance(sample_sql, str):
        st.markdown("**检验样本 SQL**")
        st.code(sample_sql, language="sql")
    if evidence.comparison_window:
        st.markdown("**比较窗口**")
        st.json(evidence.comparison_window, expanded=False)
    if evidence.filters_applied:
        st.markdown("**过滤口径**")
        st.json(evidence.filters_applied, expanded=False)
    if evidence.summary_metrics:
        st.markdown("**证据摘要**")
        st.json(evidence.summary_metrics, expanded=False)
    if evidence.preview_rows:
        st.dataframe(evidence.preview_rows, hide_index=True, width="stretch")


def _timeline(trace: ReplayTrace, *, verified: bool) -> None:
    rows = [
        {
            "工具步": step.step_id, "动作": TOOL_LABELS.get(step.tool_name, step.tool_name),
            "结果": (
                "已阻断" if step.tool_name == "dq_gate" and trace.status == "halted_dq_issue"
                else "已取得证据" if step.execution_status == "success" else "错误"
            ),
            "重试": "是" if step.is_retry else "—", "证据": step.evidence_id,
        }
        for step in trace.tool_calls
    ]
    rows.append({
        "工具步": None, "动作": "报告核验", "结果": "通过" if verified else "未通过", "重试": "—", "证据": "—",
    })
    st.markdown("**执行轨迹**")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"SQL 重试 {trace.sql_retry_count} · 格式重试 {trace.format_retry_count}")


def _show_replay(replay: Replay, *, archived: bool = False) -> None:
    report, trace = replay.report, replay.trace
    verified = report.validation_passed and (
        validate_archived_report(report) if archived else validate_diagnosis_report(report)[0]
    )
    status, color = STATUSES[report.status]
    if trace.execution_engine == "offline":
        source_label = "当前由离线确定性引擎响应"
    elif trace.llm_call_count:
        source_label = f"{trace.model} · 模型运行记录"
    else:
        source_label = "零模型调用的本地记录"
    entry = "自动告警" if trace.trigger_source == "auto_monitor" else "人工诊断"
    st.caption(f"{trace.target_date} · {METRICS[trace.metric_name]} · {entry} · {source_label}")
    validation_badge = ":green-badge[证据校验通过]" if verified else ":red-badge[证据校验未通过]"
    fallback = ":orange-badge[触发本地成文回退]" if trace.fallback_used else ":gray-badge[成文未回退]"
    st.markdown(f":{color}-badge[{status}] {validation_badge} {fallback}")

    tokens, latency, cost = st.columns(3)
    tokens.metric("Token / 模型调用", f"{trace.total_tokens:,} / {trace.llm_call_count}" if trace.total_tokens is not None else "—")
    latency.metric("运行耗时", f"{trace.elapsed_seconds:.2f} 秒")
    cost.metric("估算成本", _usd(trace), help="按 GPT-6 Luna 标准未缓存价格估算。")

    if verified and trace.detector_status == "normal":
        st.info("监控核验：按既定阈值，目标日无明显异常。")
    if not verified:
        st.warning("该记录的证据校验未通过。")
    elif report.status == "halted_dq_issue":
        st.warning("数据质检阻断了诊断。")
        for issue in report.dq_summary.get("failed_checks", []):
            if isinstance(issue, dict) and isinstance(issue.get("message"), str):
                st.text(issue["message"])
    else:
        st.markdown("#### 诊断结论")
        st.text(report.executive_summary.splitlines()[0])
        if "\n" in report.executive_summary or report.unverified_hypotheses:
            with st.expander("完整结论与后续核查"):
                st.text(report.executive_summary)
                for item in report.unverified_hypotheses:
                    st.text(item)
    sources = {item.evidence_id: item for item in report.evidence_list
               if verified and item.execution_status == "success"}
    if verified and report.status == "completed":
        baseline = sources.get(report.monitoring_baseline_evidence_id or "")
        if baseline is not None:
            metric = baseline.summary_metrics
            current, historical = st.columns(2)
            unit = baseline.unit
            current_value, comparison = metric.get("current_value"), metric.get("monitoring_baseline")
            if trace.metric_name == "cvr" and type(current_value) in (int, float) and type(comparison) in (int, float):
                current_label, comparison_label = f"{current_value:.2%}", f"{comparison:.2%}"
            else:
                current_label, comparison_label = _number(current_value, unit), _number(comparison, unit)
            change = metric.get("delta_pct")
            current.metric("目标日指标", current_label, f"{change:+.2%}" if type(change) in (int, float) else None)
            historical.metric("监控基线 · 同星期历史中位数", comparison_label)
        _attribution(report, sources)
    with st.expander("展开已验证 SQL 与执行轨迹"):
        _evidence_drawer(sources, key=replay.directory.name)
        _timeline(trace, verified=verified)


_HEADER = """
<style>
[data-testid="stMainBlockContainer"] {padding: 2.6rem clamp(1rem, 2.8vw, 3rem) 3rem;}
[data-testid="stMetricValue"] {font-size: clamp(1.05rem, 2.3vw, 1.7rem);}
.dp-header {
  display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  padding: 21px 25px; border-radius: 12px;
  background: #142c38; color: #edf5f7; border-left: 5px solid #38a99e;
}
.dp-header h1 {color: #edf5f7; margin: 0; padding: 0; font-size: clamp(1.55rem, 3vw, 2.2rem);}
.dp-header span {color: #b5d9d8; font-size: .91rem;}
[data-testid="stText"] {white-space: pre-wrap; overflow-wrap: anywhere;}
</style>
<header class="dp-header"><h1>DataPilot 指标诊断</h1><span>受控合成电商数据</span></header>
"""


_EXAMPLES = (
    ("转化率下降", "10月28号转化率怎么跌了"),
    ("广告投产比", "11月16号广告投产比怎么变低了"),
    ("重复订单质检", "11月23日 GMV 数据有重复订单吗"),
    ("正常日成交额", "看看 2026-10-15 的 GMV"),
)
_ROUTE_NAMES = {"scope_gate": "范围门控", "rules": "规则识别", "llm": "语义补全"}


@dataclass(frozen=True)
class QuestionOutcome:
    """Keep one visitor's last submitted scope and its output."""

    route: NLRouteResult | None
    directory: Path | None
    api_requests: int


def _run_question(question: str) -> QuestionOutcome:
    submission = begin_run()
    route = submission.route(question)
    directory = None
    if route.intent == "diagnose" and route.metric is not None and route.date is not None:
        directory = submission.diagnose(route.metric, date.fromisoformat(route.date), question=question, mode=route.mode)
    return QuestionOutcome(route, directory, submission.api_requests)


def _show_outcome(outcome: QuestionOutcome) -> None:
    route = outcome.route
    if route is not None:
        method = _ROUTE_NAMES[route.router_source]
        if route.intent != "diagnose":
            st.info(route.message)
            st.caption(f"{method} · 模型请求 {outcome.api_requests} 次")
            return
        assert route.metric is not None
        st.caption(f"{route.date} · {METRICS[route.metric]} · {method} · 模型请求 {outcome.api_requests} 次")
    if outcome.directory is not None:
        replay = load_replay(outcome.directory)
        if replay is not None:
            _show_replay(replay)
        else:
            st.warning("本次诊断记录暂时无法加载。")


def _select_example(question: str) -> None:
    st.session_state["natural-question"] = question
    st.session_state["pending-demo-example"] = question


def _question_panel() -> None:
    try:
        scope = demo_data().scope
    except (OSError, RuntimeError, ValueError, duckdb.Error):
        st.warning("诊断数据暂时无法准备。")
        return
    st.caption(f"成交额、转化率、客单价和付费 ROAS · {scope.minimum} 至 {scope.maximum}")
    with st.form("natural-request"):
        question = st.text_input(
            "你想诊断什么？", placeholder=_EXAMPLES[0][1],
            max_chars=MAX_QUESTION_LENGTH, key="natural-question",
        )
        submitted = st.form_submit_button("开始诊断", type="primary")
    for column, (label, example) in zip(st.columns(len(_EXAMPLES)), _EXAMPLES, strict=True):
        column.button(label, on_click=_select_example, args=(example,), width="stretch")

    pending = st.session_state.pop("pending-demo-example", None)
    if pending is not None or submitted:
        st.session_state.pop("demo-question-result", None)
        try:
            with st.spinner("正在核对指标、日期和数据质量"):
                st.session_state["demo-question-result"] = _run_question(pending if pending is not None else question)
        except (OSError, RuntimeError, ValueError, duckdb.Error):
            st.error("本次诊断暂时无法完成。请稍后重试。")

    with st.expander("按日期与指标直查（高级）"):
        with st.form("advanced-request"):
            scope_columns = st.columns(2)
            metric = scope_columns[0].selectbox("指标", list(METRICS), format_func=METRICS.__getitem__)
            day = scope_columns[1].date_input(
                "日期", max(scope.minimum, min(scope.maximum, SCENARIO_DATES["S1"])),
                min_value=scope.minimum, max_value=scope.maximum,
            )
            trigger = st.radio("触发方式", ("人工诊断", "自动告警"), horizontal=True)
            advanced = st.form_submit_button("按所选范围诊断")
        if advanced:
            st.session_state.pop("demo-question-result", None)
            try:
                with st.spinner("正在执行诊断"):
                    submission = begin_run()
                    mode = "auto_monitor" if trigger == "自动告警" else "manual_query"
                    output = submission.diagnose(metric, day, mode=mode)
                    st.session_state["demo-question-result"] = QuestionOutcome(None, output, submission.api_requests)
            except NoMonitorEvent as error:
                st.info(str(error))
            except (OSError, RuntimeError, ValueError, duckdb.Error):
                st.error("本次诊断暂时无法完成。请稍后重试。")

    if outcome := st.session_state.get("demo-question-result"):
        _show_outcome(outcome)


def _playback_panel(reports_root: Path) -> None:
    case = st.selectbox(
        "场景", list(SCENARIOS), format_func=lambda key: f"{key} · {SCENARIOS[key].label}", key="replay-case",
    )
    samples = find_replays(reports_root, SCENARIOS[case])
    if samples:
        _show_replay(samples[0], archived=True)
    else:
        st.warning("这个场景的回放记录暂不可用。")


def main(*, reports_root: Path = REPORTS_ROOT, eval_reports: Path = EVAL_REPORTS) -> None:
    """Serve question diagnosis, bundled playback and the published eval overview."""
    st.set_page_config(page_title="DataPilot 指标诊断", layout="wide", initial_sidebar_state="collapsed")
    st.html(_HEADER)
    prompt_tab, replay_tab, evaluation_tab = st.tabs(("提问诊断", "S1–S7 离线回放", "Phase 3 留出评测总览"))
    with prompt_tab:
        _question_panel()
    with replay_tab:
        _playback_panel(reports_root)
    with evaluation_tab:
        _evaluation_panel(eval_reports)


if __name__ == "__main__":
    main()
