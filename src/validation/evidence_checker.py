"""Check report claims against structured tool results and their provenance."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from math import fsum, isclose, isfinite

from pydantic import ValidationError

from src.contracts.schemas import DiagnosisReport, EvidenceRecord, ToolEvidence
from src.monitoring.anomaly_detector import LOOKBACK_WEEKS, MIN_CLEAN_HISTORY
from src.monitoring.dq_checks import _load_metric_registry
from src.tools.attribution import CLOSURE_TOLERANCE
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
        if source.summary_metrics.get("significance_target") != "traffic_share":
            continue
        row = next((row for row in source.preview_rows if row.get("segment") == contributor.segment), {})
        alpha = source.summary_metrics.get("adjusted_alpha")
        alpha_note = f"，校正阈值 {alpha:g}" if type(alpha) in (int, float) else ""
        findings.append(
            f"{contributor.segment} 的访问占比检验（traffic_share，{contributor.test_method}）"
            f"原始 p = {contributor.p_value:.3g}，目标日样本 {row.get('current_sample_n')} 次访问，"
            f"历史合并样本 {row.get('baseline_sample_n')} 次访问{alpha_note} [{source.evidence_id}]。"
            "历史日合并后，日间波动可能影响这一检验的 p 值。"
        )
        break
    for item in report.evidence_list:
        if item.execution_status != "success" or item.parameters.get("purpose") != "ad_spend":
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
            if source.parameters.get("significance_target") != significance_target or significance_target not in ("traffic_share", "cvr"):
                errors.append(f"Contributor {contributor.segment} has an unspecified significance target.")
        if contributor.dimension == "channel_id":
            windows[contributor.segment] = source.comparison_window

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
