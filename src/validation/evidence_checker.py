"""Check report claims against structured tool results and their provenance."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from math import fsum, isclose, isfinite
from typing import Any

from pydantic import ValidationError

from src.contracts.schemas import DiagnosisReport, EvidenceRecord, ToolEvidence
from src.monitoring.anomaly_detector import LOOKBACK_WEEKS, MIN_CLEAN_HISTORY
from src.monitoring.dq_checks import _load_metric_registry
from src.tools.attribution import (
    ALPHA, CLOSURE_TOLERANCE, OrderSample, paid_roas_query, summarize_paid_roas, traffic_shift_targets,
    welch_from_samples,
)
from src.tools.sql_executor import _bounded_select

_CAUSAL_CLAIM = re.compile(
    r"证明[^。！？]*导致|证实[^。！？]*导致|确定(?:了|的)?(?:唯一)?根因|已经证实的根因|"
    r"(?:直接|必然|一定)导致|唯一的?根因|"
    r"proven causal root cause|definitive root cause|sole root cause|"
    r"(?:definitively|conclusively) caused|proved? [^.]*caused|\bwas (?:directly )?caused by\b",
    re.IGNORECASE,
)
_QUANTITY = re.compile(r"\d|百分之|[零一二三四五六七八九十百千万两]+(?:元|条|倍|成)")
_ABSOLUTE_TRAFFIC_SIGNIFICANCE = re.compile(
    r"流量显著(?:下降|上升|减少|增长)|(?:traffic|session volume) significantly "
    r"(?:declined|decreased|increased|fell)",
    re.IGNORECASE,
)


def ad_spend_sql(baseline_days: int) -> str:
    """Build the bound daily spend query used as the report's spend source."""
    placeholders = ", ".join("?" for _ in range(baseline_days + 1))
    return (
        "SELECT date AS spend_date, SUM(ad_spend) AS ad_spend FROM fact_ad_spend "
        f"WHERE channel_id = ? AND date IN ({placeholders}) GROUP BY date ORDER BY date"
    )


def summarize_ad_spend(evidence: ToolEvidence) -> dict[str, float]:
    """Summarize complete aligned spend rows. Missing dates leave spend unavailable."""
    target = evidence.comparison_window.get("target_date")
    history = evidence.comparison_window.get("baseline_dates")
    if not isinstance(target, str) or not isinstance(history, list) or not history:
        return {}
    if not all(isinstance(day, str) for day in history):
        return {}
    try:
        daily = {row["spend_date"]: Decimal(str(row["ad_spend"])) for row in evidence.preview_rows}
    except (InvalidOperation, KeyError, TypeError):
        return {}
    if len(daily) != len(evidence.preview_rows) or set(daily) != {target, *history}:
        return {}
    if not all(value.is_finite() and value >= 0 for value in daily.values()):
        return {}
    baseline = sum(daily[day] for day in history) / len(history)
    return {
        "current_ad_spend": float(daily[target]),
        "baseline_ad_spend": float(baseline),
        "ad_spend_delta": float(daily[target] - baseline),
    }


def traffic_shift_sql(baseline_days: int) -> str:
    """Query both observed channel targets in one bounded read."""
    dates = ", ".join("?" for _ in range(baseline_days + 1))
    return f"""
        WITH traffic AS (
            SELECT date, channel_id, SUM(sessions) AS sessions FROM fact_traffic
            WHERE channel_id IN (?, ?) AND date IN ({dates}) GROUP BY date, channel_id
        ), spend AS (
            SELECT a.date, a.channel_id, SUM(a.ad_spend) AS ad_spend FROM fact_ad_spend AS a
            JOIN traffic USING (date, channel_id) GROUP BY a.date, a.channel_id
        )
        SELECT traffic.date AS activity_date, channel_id, sessions, ad_spend
        FROM traffic LEFT JOIN spend USING (date, channel_id) ORDER BY channel_id, activity_date
    """.strip()


def summarize_traffic_shift(evidence: ToolEvidence) -> list[EvidenceRecord]:
    channels = evidence.parameters.get("channel_ids")
    target = evidence.comparison_window.get("target_date")
    history = evidence.comparison_window.get("baseline_dates")
    if not isinstance(channels, list) or len(channels) != 2 or not isinstance(history, list) or not history:
        return []
    if not all(isinstance(key, str) for key in [*channels, target, *history]) or channels[0] == channels[1]:
        return []
    dates = {target, *history}
    summaries: list[EvidenceRecord] = []
    for channel in channels:
        rows = [row for row in evidence.preview_rows if row.get("channel_id") == channel]
        by_day = {row.get("activity_date"): row for row in rows if isinstance(row.get("activity_date"), str)}
        if len(rows) != len(dates) or by_day.keys() != dates:
            return []
        sessions = {day: row.get("sessions") for day, row in by_day.items()}
        if not all(type(value) is int and value >= 0 for value in sessions.values()):
            return []
        try:
            spend = {
                day: Decimal(str(row["ad_spend"])) if row.get("ad_spend") is not None else None
                for day, row in by_day.items()
            }
        except (InvalidOperation, ValueError):
            return []
        if any(value is not None and (not value.is_finite() or value < 0) for value in spend.values()):
            return []
        baseline_sessions = sum(sessions[day] for day in history) / len(history)
        summaries.append({
            "channel_id": channel, "current_sessions": sessions[target], "baseline_sessions": baseline_sessions,
            "traffic_delta": sessions[target] - baseline_sessions,
            "current_ad_spend": float(spend[target]) if spend[target] is not None else None,
            "baseline_ad_spend": (
                float(sum(spend[day] for day in history) / len(history))
                if all(spend[day] is not None for day in history) else None
            ),
        })
    return summaries if len(evidence.preview_rows) == 2 * len(dates) else []


def _render_paid_roas(evidence: ToolEvidence) -> list[str]:
    summary = evidence.summary_metrics
    if any(type(summary.get(key)) not in (float, int) for key in (
        "baseline_roas", "current_roas", "paid_gmv_effect", "ad_spend_effect",
    )) or not evidence.preview_rows:
        return []
    ref = evidence.evidence_id
    driver = evidence.preview_rows[0]
    lines = [
        f"付费广告回报由历史基线 {summary['baseline_roas']:.2f} 倍变为 {summary['current_roas']:.2f} 倍。"
        f"付费成交额贡献 {summary['paid_gmv_effect']:+.3f}，广告花费贡献 {summary['ad_spend_effect']:+.3f} [{ref}]。"
    ]
    if summary.get("dominant_factor") == "ad_spend" and type(driver.get("ad_spend_delta")) in (float, int):
        lines.append(f"花费变化的主要渠道为 {summary.get('driver_channel')}，变动 {driver['ad_spend_delta']:+,.2f} 元 [{ref}]。")
        if all(type(driver.get(key)) in (float, int) for key in ("baseline_cpc", "current_cpc", "baseline_clicks", "current_clicks")):
            lines.append(
                f"该渠道每次点击成本由 {driver['baseline_cpc']:.2f} 元变为 {driver['current_cpc']:.2f} 元，"
                f"点击量由历史日均 {driver['baseline_clicks']:,.1f} 变为 {driver['current_clicks']:,.0f} [{ref}]。"
            )
    return lines


def render_findings(report: DiagnosisReport) -> str:
    """Generate quantitative prose from the report's documented evidence fields."""
    evidence_by_id = {item.evidence_id: item for item in report.evidence_list}
    findings = []
    if report.status == "halted_dq_issue":
        source = evidence_by_id.get(str(report.dq_summary.get("evidence_id")))
        tables = report.dq_summary.get("table_checks")
        if source is not None and isinstance(tables, dict):
            for table, profile in tables.items():
                if not isinstance(profile, dict) or profile.get("passed") is not False:
                    continue
                actual = source.summary_metrics.get(f"{table}.actual_rows")
                expected = source.summary_metrics.get(f"{table}.expected_min_rows")
                if type(actual) is int and type(expected) is int:
                    status = profile.get("refresh_status", "unknown")
                    findings.append(
                        f"{table} 刷新状态为 {status}，实到 {actual:,} 条，"
                        f"质检门槛 {expected:,} 条 [{source.evidence_id}]。"
                    )
        return "\n".join(findings)
    if report.status != "completed":
        return ""

    if report.monitoring_baseline is not None:
        source = evidence_by_id.get(str(report.monitoring_baseline_evidence_id))
        if source is not None:
            findings.append(
                f"监控基线（同星期中位数）为 {report.monitoring_baseline:,.2f} {source.unit} "
                f"[{source.evidence_id}]。"
            )
    decomposition = report.metric_decomposition
    if decomposition is not None:
        offset = sum(max(0, value) for value in (
            decomposition.traffic_effect, decomposition.cvr_effect, decomposition.aov_effect,
        ))
        findings.append(
            f"成交额由历史日均 {decomposition.baseline_gmv:,.2f} 元变为 "
            f"{decomposition.current_gmv:,.2f} 元，净变化 {decomposition.total_delta:+,.2f} 元。"
            f"流量贡献 {decomposition.traffic_effect:+,.2f} 元，转化率贡献 "
            f"{decomposition.cvr_effect:+,.2f} 元，客单价贡献 "
            f"{decomposition.aov_effect:+,.2f} 元 [{decomposition.evidence_id}]。"
        )
        if decomposition.total_delta < 0 and offset > 0:
            findings.append(f"正向因素合计抵消 {offset:,.2f} 元 [{decomposition.evidence_id}]。")
    if report.top_contributors:
        leader = report.top_contributors[0]
        source = evidence_by_id.get(leader.evidence_id)
        if source is not None:
            share = f"，占净变化 {leader.contribution_pct:+.2%}" if leader.contribution_pct is not None else ""
            findings.append(
                f"贡献最高的细分项 {leader.segment} 变动 {leader.contribution_value:+,.2f} "
                f"{source.unit}{share} [{source.evidence_id}]。"
            )
            net = source.summary_metrics.get("total_delta")
            if type(net) in (int, float) and net < 0 and leader.contribution_value < net:
                findings.append(
                    f"同一维度的其他细分项合计抵消 {net - leader.contribution_value:,.2f} "
                    f"{source.unit} [{source.evidence_id}]。"
                )
    for contributor in report.top_contributors:
        source = evidence_by_id.get(contributor.evidence_id)
        if source is None or contributor.p_value is None:
            continue
        test_target = source.summary_metrics.get("significance_target")
        if test_target not in ("traffic_share", "cvr", "segment_aov"):
            continue
        row = next((row for row in source.preview_rows if row.get("segment") == contributor.segment), {})
        alpha = source.summary_metrics.get("adjusted_alpha")
        alpha_note = f"，校正阈值 {alpha:g}" if type(alpha) in (int, float) else ""
        term, unit = {"traffic_share": ("访问占比", "次访问"), "cvr": ("转化率", "次访问"), "segment_aov": ("客单价", "笔订单")}[test_target]
        findings.append(
            f"{contributor.segment} 的{term}检验（{test_target}，{contributor.test_method}）"
            f"原始 p = {contributor.p_value:.3g}，目标日样本 {row.get('current_sample_n')} {unit}，"
            f"历史合并样本 {row.get('baseline_sample_n')} {unit}{alpha_note} [{source.evidence_id}]。"
            "历史日合并后，日间波动可能影响这一检验的 p 值。"
        )
        if test_target in ("cvr", "segment_aov"):
            rate_key = "segment_cvr" if test_target == "cvr" else "order_mean"
            before, now = row.get(f"baseline_{rate_key}"), row.get(f"current_{rate_key}")
            if type(before) in (int, float) and type(now) in (int, float):
                old = f"{before:.2%}" if test_target == "cvr" else f"{before:,.2f} 元"
                new = f"{now:.2%}" if test_target == "cvr" else f"{now:,.2f} 元"
                findings.append(f"{contributor.segment} 的分组{term}由 {old} 变为 {new} [{source.evidence_id}]。")
        break
    for item in report.evidence_list:
        if item.execution_status != "success":
            continue
        if item.tool_name == "paid_roas_decomposition":
            findings.extend(_render_paid_roas(item))
        if item.parameters.get("purpose") == "traffic_shift":
            for channel in summarize_traffic_shift(item):
                spend_text = ""
                if channel["baseline_ad_spend"] is not None and channel["current_ad_spend"] is not None:
                    spend_text = f"，广告花费由 {channel['baseline_ad_spend']:,.2f} 元变为 {channel['current_ad_spend']:,.2f} 元"
                findings.append(
                    f"{channel['channel_id']} 的访问量相对历史日均变化 {channel['traffic_delta']:+,.1f} 次"
                    f"{spend_text} [{item.evidence_id}]。"
                )
        if item.parameters.get("purpose") != "ad_spend":
            continue
        if spend := summarize_ad_spend(item):
            findings.append(
                f"{item.parameters.get('channel_id')} 的广告花费由历史日均 "
                f"{spend['baseline_ad_spend']:,.2f} 元变为 {spend['current_ad_spend']:,.2f} 元，"
                f"净变化 {spend['ad_spend_delta']:+,.2f} 元 [{item.evidence_id}]。"
            )
    return "\n".join(findings)


def _same_value(value: object, expected: object) -> bool:
    if type(value) in (int, float):
        return type(expected) in (int, float) and value == expected
    return type(value) is type(expected) and value == expected


def _same_weekday_window(window: EvidenceRecord, target: object) -> bool:
    history = window.get("baseline_dates")
    if not isinstance(target, str) or not isinstance(history, list):
        return False
    if window.get("target_date") != target or not MIN_CLEAN_HISTORY <= len(history) <= LOOKBACK_WEEKS:
        return False
    if not all(isinstance(day, str) for day in history) or len(set(history)) != len(history):
        return False
    try:
        offsets = [(date.fromisoformat(target) - date.fromisoformat(day)).days for day in history]
    except ValueError:
        return False
    return all(7 <= offset <= 7 * LOOKBACK_WEEKS and offset % 7 == 0 for offset in offsets)


def _check_dq(report: DiagnosisReport, source: ToolEvidence | None, errors: list[str]) -> None:
    status = report.dq_summary.get("dq_passed")
    should_pass = report.status != "halted_dq_issue"
    if status is not should_pass:
        errors.append("Report status disagrees with the DQ decision.")
    if source is None or source.tool_name != "dq_gate" or source.unit != "rows":
        errors.append("The DQ summary needs successful DQ gate evidence in rows.")
        return
    if source.preview_rows != [report.dq_summary]:
        errors.append("The DQ summary does not match the gate output.")
    target, cutoff = report.dq_summary.get("target_date"), report.dq_summary.get("as_of")
    if source.comparison_window != {"target_date": target, "as_of": cutoff} or source.filters_applied != {"data_date": target}:
        errors.append("The DQ evidence date or cutoff differs from the report.")
    if source.summary_metrics.get("dq_passed") != int(should_pass):
        errors.append("The DQ evidence decision differs from the report status.")
    checks = report.dq_summary.get("table_checks")
    if not isinstance(checks, dict):
        return
    for table, profile in checks.items():
        if not isinstance(profile, dict):
            continue
        for key in ("actual_rows", "logged_rows", "expected_min_rows", "duplicate_rows"):
            if key in profile and not _same_value(profile[key], source.summary_metrics.get(f"{table}.{key}")):
                errors.append(f"DQ count {table}.{key} does not match its evidence.")


def _check_decomposition(report: DiagnosisReport, source: ToolEvidence, errors: list[str]) -> None:
    result = report.metric_decomposition
    if result is None:
        return
    if source.tool_name != "gmv_shapley" or source.unit != "CNY":
        errors.append("GMV decomposition requires Shapley evidence in CNY.")
    for name, number in result.model_dump(exclude={"evidence_id"}).items():
        if not _same_value(number, source.summary_metrics.get(name)):
            errors.append(f"Decomposition {name} does not match {source.evidence_id}.")
    try:
        total = fsum((result.traffic_effect, result.cvr_effect, result.aov_effect))
    except OverflowError:
        total = float("inf")
    if (
        abs(total - result.total_delta) >= CLOSURE_TOLERANCE
        or abs(result.current_gmv - result.baseline_gmv - result.total_delta) >= CLOSURE_TOLERANCE
    ):
        errors.append("Shapley effects do not close to the observed GMV change.")
    if report.attribution_baseline is not None and (
        report.attribution_baseline != result.baseline_gmv
        or report.attribution_baseline_evidence_id != result.evidence_id
    ):
        errors.append("The attribution baseline does not match the decomposition baseline.")


def _check_welch(source: ToolEvidence, errors: list[str]) -> None:
    window = source.comparison_window
    dates = window.get("baseline_dates")
    if (
        source.parameters.get("metric") != "aov" or source.parameters.get("significance_target") != "segment_aov"
        or source.parameters.get("variance_ddof") != 1 or not isinstance(dates, list)
        or not isinstance(source.parameters.get("sample_sql"), str)
        or source.parameters.get("sample_bindings") != [window.get("target_date"), *dates, window.get("target_date")]
    ):
        errors.append(f"Welch sample provenance is invalid in {source.evidence_id}.")
        return

    def sample(row: EvidenceRecord, period: str) -> OrderSample:
        n = row.get(f"{period}_sample_n")
        centre = row.get(f"{period}_order_mean")
        variance = row.get(f"{period}_order_variance")
        if type(n) is not int or n < 0:
            raise ValueError("Invalid order count.")
        for value, required in ((centre, n > 0), (variance, n > 1)):
            if required and (type(value) not in (int, float) or not isfinite(value) or value < 0):
                raise ValueError("Invalid order sample statistics.")
            if not required and value is not None:
                raise ValueError("Invalid statistics for an empty or singleton sample.")
        return OrderSample(n, centre, variance)

    for row in source.preview_rows:
        try:
            result = welch_from_samples(sample(row, "current"), sample(row, "baseline"))
        except ValueError:
            errors.append(f"Welch sample statistics are invalid for {row.get('segment')}.")
            continue
        alpha = source.summary_metrics.get("adjusted_alpha")
        if (
            row.get("test_method") != result.test_method or not _same_value(row.get("p_value"), result.p_value)
            or type(alpha) not in (float, int) or not 0 < alpha <= ALPHA
            or row.get("is_significant") is not (result.p_value is not None and result.p_value < alpha)
        ):
            errors.append(f"Welch p-value or significance does not reproduce for {row.get('segment')}.")


def _check_scan(
    scan: ToolEvidence, sources: dict[str, ToolEvidence], report: DiagnosisReport, registry: dict[str, Any], errors: list[str],
) -> None:
    ids = scan.parameters.get("ranking_ids")
    metric = scan.parameters.get("metric")
    definition = registry["metrics"].get(metric) if isinstance(metric, str) else None
    focus = scan.summary_metrics.get("focus_evidence_id")
    if definition is None or not isinstance(ids, list) or not all(isinstance(key, str) and key in sources for key in ids):
        errors.append("The dimension scan requires successful metric-specific rankings.")
        return
    ranks = [sources[key] for key in ids]
    dimensions = [source.parameters.get("dimension") for source in ranks]
    if dimensions != definition["dimensions"] or any(
        source.tool_name != "dimension_contribution" or source.parameters.get("metric") != metric
        or source.comparison_window != scan.comparison_window or source.filters_applied != scan.filters_applied
        for source in ranks
    ):
        errors.append("Dimension scan rankings have inconsistent scope or observation dates.")
        return
    chosen = sources.get(focus) if isinstance(focus, str) else None
    if (
        chosen is None or focus not in ids or any(item.evidence_id != focus for item in report.top_contributors)
        or scan.summary_metrics.get("focus_dimension") != chosen.parameters.get("dimension")
    ):
        errors.append("The report must use the selected dimension ranking.")
    counts = [source.summary_metrics.get("local_test_count") for source in ranks]
    if any(type(count) is not int or count < 0 for count in counts):
        errors.append("The dimension scan has invalid planned test counts.")
        return
    family = sum(counts)
    alpha = ALPHA / family if family else None
    if scan.summary_metrics.get("planned_test_count") != family or scan.summary_metrics.get("adjusted_alpha") != alpha:
        errors.append("The dimension scan must use one multiple-testing family.")
    for source in ranks:
        test_target = source.parameters.get("significance_target")
        expected_local = source.summary_metrics.get("segment_count") if test_target else 0
        if (
            source.summary_metrics.get("planned_test_count") != family or source.summary_metrics.get("adjusted_alpha") != alpha
            or source.summary_metrics.get("local_test_count") != expected_local
        ):
            errors.append(f"{source.evidence_id} disagrees with the scan's multiple-testing family.")
        for row in source.preview_rows:
            p = row.get("p_value")
            tested = type(p) in (float, int) and alpha is not None and 0 <= p < alpha
            if row.get("is_significant") is not tested:
                errors.append(f"Significance disagrees with the scan threshold in {source.evidence_id}.")
    channel = next((rank for rank in ranks if rank.parameters["dimension"] == "channel_id"), None)
    targets = traffic_shift_targets(channel) if channel is not None else []
    if scan.parameters.get("traffic_targets") != targets:
        errors.append("The traffic drill-down targets must follow the corrected channel signals.")
    if targets and not any(
        item.parameters.get("purpose") == "traffic_shift" and item.parameters.get("ranking_id") == channel.evidence_id
        for item in sources.values()
    ):
        errors.append("Both traffic shifts require executed drill-down evidence.")


def _check_traffic_shift(source: ToolEvidence, sources: dict[str, ToolEvidence], errors: list[str]) -> None:
    key = source.parameters.get("ranking_id")
    ranking = sources.get(key) if isinstance(key, str) else None
    targets = traffic_shift_targets(ranking) if ranking is not None else []
    window = source.comparison_window
    history = window.get("baseline_dates")
    if (
        source.tool_name != "safe_sql" or source.unit != "sessions, CNY"
        or ranking is None or window != ranking.comparison_window or not isinstance(history, list)
        or not targets or source.parameters.get("channel_ids") != targets
    ):
        errors.append("The traffic drill-down requires the two observed channel targets.")
        return
    dates = [window.get("target_date"), *history]
    sql, _ = _bounded_select(traffic_shift_sql(len(history)))
    if (
        source.sql_query != sql or source.parameters.get("bindings") != [*targets, *dates]
        or source.filters_applied != {"channel_ids": targets, "date": dates}
    ):
        errors.append("The traffic drill-down SQL or bindings do not match their evidence scope.")
    summary = summarize_traffic_shift(source)
    lookup = {row.get("segment"): row for row in ranking.preview_rows if isinstance(row.get("segment"), str)}
    if not summary or any(
        not _same_value(row["traffic_delta"], lookup[row["channel_id"]].get("traffic_delta")) for row in summary
    ):
        errors.append("Traffic drill-down sessions do not reconcile to the ranked observations.")


def _check_paid_roas(source: ToolEvidence, scan: ToolEvidence | None, registry: dict[str, Any], errors: list[str]) -> None:
    window = source.comparison_window
    history = window.get("baseline_dates")
    filters = {name: registry["filters"][name] for name in registry["aggregates"]["paid_valid_gmv"]["filters"]}
    if (
        scan is None or scan.parameters.get("metric") != "paid_roas" or scan.comparison_window != window
        or source.unit != registry["metrics"]["paid_roas"]["unit"] or source.filters_applied != filters
        or source.parameters.get("metric") != "paid_roas" or not isinstance(history, list)
        or source.sql_query != paid_roas_query(registry, len(history) + 1)
        or source.parameters.get("bindings") != [window.get("target_date"), *history, window.get("target_date")]
    ):
        errors.append("Paid ROAS decomposition has invalid aligned evidence.")
        return
    try:
        summary, channels = summarize_paid_roas(source.preview_rows)
    except (ValueError, OverflowError):
        errors.append("Paid ROAS findings require defined, closing channel effects.")
        return
    if summary != source.summary_metrics or channels != source.preview_rows:
        errors.append("Paid ROAS effects or channel rankings do not match the aligned inputs.")


def validate_diagnosis_report(report: DiagnosisReport) -> tuple[bool, list[str]]:
    """Return whether the report is complete, traceable and consistent with its evidence."""
    try:
        report = DiagnosisReport.model_validate(report.model_dump(warnings=False))
    except ValidationError as error:
        return False, [issue["msg"] for issue in error.errors(include_url=False)]

    errors: list[str] = []
    sources = {item.evidence_id: item for item in report.evidence_list if item.execution_status == "success"}
    target = report.dq_summary.get("target_date")
    cutoff = report.dq_summary.get("as_of")
    _check_dq(report, sources.get(str(report.dq_summary.get("evidence_id"))), errors)
    if report.status == "halted_dq_issue":
        if report.metric_decomposition is not None or report.top_contributors:
            errors.append("A DQ-halted report cannot carry attribution.")
        if any(item.tool_name != "dq_gate" or item.sql_query for item in report.evidence_list):
            errors.append("A DQ-halted report cannot contain attribution or diagnostic SQL evidence.")
    if report.status in ("failed_max_retries", "insufficient_evidence") and report.confidence_level != "low":
        errors.append("An unsuccessful diagnosis requires low confidence.")

    registry = _load_metric_registry() if report.status == "completed" else {}
    shapley_source = sources.get(report.metric_decomposition.evidence_id) if report.metric_decomposition else None
    if shapley_source is not None:
        _check_decomposition(report, shapley_source, errors)
        if shapley_source.filters_applied != {"valid_order": registry["filters"]["valid_order"]}:
            errors.append("Shapley evidence must use the registry's valid-order filter.")
        if not _same_weekday_window(shapley_source.comparison_window, target) or shapley_source.comparison_window.get("as_of") != cutoff:
            errors.append("Shapley evidence has an invalid comparison window.")

    for field, reference, tool, summary_key in (
        ("monitoring_baseline", report.monitoring_baseline_evidence_id, "monitoring_baseline", "monitoring_baseline"),
        ("attribution_baseline", report.attribution_baseline_evidence_id, "gmv_shapley", "baseline_gmv"),
    ):
        if reference is None:
            continue
        source = sources[reference]
        if source.tool_name != tool or not _same_value(getattr(report, field), source.summary_metrics.get(summary_key)):
            errors.append(f"{field} does not match its evidence.")
        if field == "monitoring_baseline" and report.status == "completed":
            metric = source.parameters.get("metric")
            definition = registry["metrics"].get(metric) if isinstance(metric, str) else None
            if definition is None or source.unit != definition["unit"] or not source.sql_query:
                errors.append("The monitoring baseline must use the configured metric and units.")
        if not _same_weekday_window(source.comparison_window, target) or source.comparison_window.get("as_of") != cutoff:
            errors.append(f"{field} has an invalid comparison window.")
        if shapley_source is not None and source.comparison_window != shapley_source.comparison_window:
            errors.append(f"{field} uses a different set of historical observations from the GMV decomposition.")

    windows: dict[str, EvidenceRecord] = {}
    last_rank_by_evidence: dict[str, int] = {}
    for contributor in report.top_contributors:
        source = sources[contributor.evidence_id]
        metric = source.parameters.get("metric")
        definition = registry["metrics"].get(metric) if isinstance(metric, str) else None
        if source.tool_name != "dimension_contribution" or definition is None:
            errors.append(f"{contributor.segment} needs metric-specific dimension evidence.")
            continue
        unit = "pct_points" if metric == "cvr" else definition["unit"]
        filters = {
            name: registry["filters"][name]
            for aggregate in definition["inputs"]
            for name in registry["aggregates"][aggregate].get("filters", ())
        }
        if source.unit != unit or source.filters_applied != filters or source.parameters.get("dimension") != contributor.dimension:
            errors.append(f"{contributor.segment} has inconsistent dimensions, filters or units.")
        if not _same_weekday_window(source.comparison_window, target) or source.comparison_window.get("as_of") != cutoff:
            errors.append(f"{contributor.segment} has an invalid comparison window.")
        if shapley_source is not None and metric == "gmv" and source.comparison_window != shapley_source.comparison_window:
            errors.append(f"{contributor.segment} uses a different comparison window from GMV Shapley.")
        matching = [
            (position, row) for position, row in enumerate(source.preview_rows)
            if row.get("dimension") == contributor.dimension and row.get("segment") == contributor.segment
        ]
        if len(matching) != 1:
            errors.append(f"Contributor {contributor.segment} does not match {source.evidence_id}.")
        else:
            position, row = matching[0]
            if any(key not in row or not _same_value(value, row[key]) for key, value in contributor.model_dump().items()):
                errors.append(f"Contributor {contributor.segment} does not match {source.evidence_id}.")
            if position != last_rank_by_evidence.get(source.evidence_id, -1) + 1:
                errors.append(f"Contributor {contributor.segment} is out of the evidenced rank order.")
            last_rank_by_evidence[source.evidence_id] = position
        net = source.summary_metrics.get("total_delta")
        if type(net) in (int, float) and net != 0:
            share = contributor.contribution_pct
            if share is None or not isclose(share, contributor.contribution_value / net, abs_tol=1e-12):
                errors.append(f"Contributor {contributor.segment} has an inconsistent signed share.")
        elif contributor.contribution_pct is not None:
            errors.append(f"Contributor {contributor.segment} has a share without a nonzero denominator.")
        if contributor.p_value is not None:
            significance_target = source.summary_metrics.get("significance_target")
            if source.parameters.get("significance_target") != significance_target or significance_target not in ("traffic_share", "cvr", "segment_aov"):
                errors.append(f"Contributor {contributor.segment} has an unspecified significance target.")
        if contributor.dimension == "channel_id":
            windows[contributor.segment] = source.comparison_window

    if report.status == "completed":
        scan = next((item for item in reversed(list(sources.values())) if item.tool_name == "dimension_scan"), None)
        if scan is not None:
            _check_scan(scan, sources, report, registry, errors)
        for source in sources.values():
            if source.tool_name == "dimension_contribution" and source.parameters.get("metric") == "aov":
                _check_welch(source, errors)
            if source.parameters.get("purpose") == "traffic_shift":
                _check_traffic_shift(source, sources, errors)
            if source.tool_name == "paid_roas_decomposition":
                _check_paid_roas(source, scan, registry, errors)

    for source in sources.values():
        if source.parameters.get("purpose") != "ad_spend":
            continue
        window = source.comparison_window
        if (
            source.tool_name != "safe_sql" or source.unit != "CNY"
            or not _same_weekday_window(window, target) or window.get("as_of") != cutoff
        ):
            errors.append("Ad spend requires SQL evidence in CNY from eligible historical dates.")
            continue
        channel = source.parameters.get("channel_id")
        history = window["baseline_dates"]
        expected_sql, _ = _bounded_select(ad_spend_sql(len(history)))
        leader = next((item for item in report.top_contributors if item.dimension == "channel_id"), None)
        if (
            source.sql_query != expected_sql
            or source.parameters.get("bindings") != [channel, target, *history]
            or source.filters_applied != {"channel_id": channel, "date": [target, *history]}
            or not isinstance(channel, str) or not channel
            or (leader is not None and channel != leader.segment)
            or (isinstance(channel, str) and channel in windows and window != windows[channel])
        ):
            errors.append("Ad-spend SQL or bindings do not match the reported comparison.")
        derived = summarize_ad_spend(source)
        for key in ("current_ad_spend", "baseline_ad_spend", "ad_spend_delta"):
            value = derived.get(key)
            if (key in source.summary_metrics or value is not None) and (
                value is None or not isfinite(value) or not _same_value(value, source.summary_metrics.get(key))
            ):
                errors.append(f"Ad-spend {key} does not match its executed daily values.")

    text = "\n".join([report.executive_summary, *report.unverified_hypotheses])
    if report.status == "completed" and _CAUSAL_CLAIM.search(text):
        errors.append("The report contains a definitive causal claim.")
    verified = render_findings(report)
    summary = report.executive_summary
    if verified and summary.endswith(verified):
        summary = summary[:-len(verified)]
    if _QUANTITY.search("\n".join([summary, *report.unverified_hypotheses])):
        errors.append("Quantitative prose must come from verified evidence.")
    share_reported = any(
        item.p_value is not None
        and sources[item.evidence_id].summary_metrics.get("significance_target") == "traffic_share"
        for item in report.top_contributors
    )
    if share_reported and ("traffic_share" not in report.executive_summary or _ABSOLUTE_TRAFFIC_SIGNIFICANCE.search(text)):
        errors.append("Traffic-share significance must be identified as traffic_share.")
    return not errors, errors
