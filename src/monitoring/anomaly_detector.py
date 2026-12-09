"""Evaluate the canonical business metrics against clean, same-weekday history."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import isfinite
from statistics import median
from typing import Any, Literal

import duckdb

from src.contracts.schemas import (
    AnomalyEvent,
    DetectorStatus,
    DiagnosisRequest,
    MetricName,
    RELATIVE_CHANGE_THRESHOLD,
)

from .dq_checks import (
    DQResult,
    DatabaseSource,
    _calendar_date,
    _load_metric_registry,
    _local_cutoff,
    _read_connection,
    is_date_dq_clean,
    run_dq_gate,
)

LOOKBACK_WEEKS = 6
MIN_CLEAN_HISTORY = 4
ROBUST_Z_THRESHOLD = 3.0
MAD_SCALE = 0.6745
MonitoringStatus = DetectorStatus | Literal["halted_dq_issue", "metric_unavailable"]


@dataclass(frozen=True)
class DetectionResult:
    """An observable monitor outcome, with an event when a rule triggers."""

    metric_name: MetricName
    target_date: str
    detector_status: MonitoringStatus
    dq_summary: DQResult
    reason_summary: str
    current_value: float | None = None
    monitoring_baseline: float | None = None
    mad: float | None = None
    delta_pct: float | None = None
    robust_z_score: float | None = None
    history_dates: tuple[str, ...] = ()
    excluded_history_dates: tuple[str, ...] = ()
    anomaly_event: AnomalyEvent | None = None

    def to_diagnosis_request(self) -> DiagnosisRequest | None:
        """Convert an emitted event to the existing auto-monitor contract."""
        event = self.anomaly_event
        if event is None:
            return None
        return DiagnosisRequest(
            request_id=f"monitor-{event.event_id}",
            trigger_source="auto_monitor",
            metric_name=event.metric_name,
            target_date=event.target_date,
            anomaly_event=event,
        )


def _aggregate_sql(
    registry: dict[str, Any], name: str, dimensions: tuple[str, ...] = ()
) -> str:
    aggregate = registry["aggregates"][name]
    alias = aggregate["alias"]
    expression = aggregate["expression_sql"]
    # DQ has already checked the daily partition. An empty eligible order set has zero GMV.
    if name == "valid_gmv":
        expression = f"COALESCE({expression}, 0)"
    columns = [f"{alias}.{dimension}" for dimension in dimensions]
    selection = ", ".join([*columns, f"{expression} AS {name}"])
    joins = " ".join(aggregate.get("joins", ()))
    predicates = [f"{alias}.{aggregate['date_column']} = ?"]
    predicates.extend(registry["filters"][key] for key in aggregate.get("filters", ()))
    grouping = f" GROUP BY {', '.join(columns)}" if columns else ""
    return (
        f"SELECT {selection} FROM {aggregate['source']} AS {alias} {joins}"
        f" WHERE {' AND '.join(predicates)}{grouping}"
    )


def _metric_sql(registry: dict[str, Any], name: MetricName) -> tuple[str, int]:
    definition = registry["metrics"][name]
    formula = definition["formula_sql"]
    if name == "paid_roas":
        keys = tuple(definition["dimensions"])
        join_columns = ", ".join(keys)
        revenue = _aggregate_sql(registry, "paid_valid_gmv", keys)
        spend = _aggregate_sql(registry, "ad_spend", keys)
        return f"""
            WITH revenue AS ({revenue}), spend AS ({spend}), daily AS (
                SELECT COALESCE(SUM(revenue.paid_valid_gmv), 0) AS paid_valid_gmv,
                       SUM(spend.ad_spend) AS ad_spend,
                       COUNT(*) FILTER (WHERE spend.channel_id IS NULL) AS missing_spend
                FROM spend FULL JOIN revenue USING ({join_columns})
            )
            SELECT CASE WHEN missing_spend > 0 THEN NULL ELSE {formula} END FROM daily
        """, 2

    sources = [
        f"({_aggregate_sql(registry, item)}) AS {item}_daily" for item in definition["inputs"]
    ]
    return f"SELECT {formula} FROM {' CROSS JOIN '.join(sources)}", len(sources)


def _daily_value(
    db: duckdb.DuckDBPyConnection, query: str, parameter_count: int, day: date
) -> float | None:
    (value,) = db.execute(query, [day] * parameter_count).fetchone()
    if value is None or not isfinite(value):
        return None
    return float(value)


def _classify(
    value: float, baseline: float, mad: float
) -> tuple[DetectorStatus, float | None, float | None, bool, str]:
    difference = value - baseline
    change = difference / abs(baseline) if baseline else None
    large_change = change is not None and abs(change) >= RELATIVE_CHANGE_THRESHOLD
    if mad == 0:
        if difference == 0:
            return "normal", change, 0.0, False, "Current value equals the zero-MAD baseline."
        if change is None:
            return "mad_zero_fallback", None, None, False, "Relative rule unavailable at zero baseline."
        return "mad_zero_fallback", change, None, large_change, "Zero MAD. Applied the relative threshold."

    score = MAD_SCALE * difference / mad
    if change is None:
        return "normal", None, score, False, "Relative rule unavailable at zero baseline."
    if large_change and abs(score) >= ROBUST_Z_THRESHOLD:
        return "alert", change, score, True, "Both the robust score and relative change crossed the threshold."
    return "normal", change, score, False, "At least one alert statistic was below its threshold."


def detect_anomaly(
    db_path_or_conn: DatabaseSource,
    metric_name: MetricName,
    target_date: date | str,
    *,
    as_of: datetime | None = None,
) -> DetectionResult:
    """Check quality, then score a metric using up to six eligible prior weekdays."""
    day = _calendar_date(target_date)
    cutoff = _local_cutoff(day, as_of)
    registry = _load_metric_registry()
    if metric_name not in registry["metrics"]:
        raise ValueError(f"Unknown metric: {metric_name}")

    with _read_connection(db_path_or_conn) as db:
        dq = run_dq_gate(db, day, as_of=cutoff)
        if not dq["dq_passed"]:
            return DetectionResult(
                metric_name, day.isoformat(), "halted_dq_issue", dq, dq["reason_summary"]
            )

        query, parameters = _metric_sql(registry, metric_name)
        current = _daily_value(db, query, parameters, day)
        if current is None:
            return DetectionResult(
                metric_name, day.isoformat(), "metric_unavailable", dq,
                "The metric has no defined value for the target date.",
            )

        history: dict[str, float] = {}
        excluded: list[str] = []
        for weeks in range(1, LOOKBACK_WEEKS + 1):
            earlier = day - timedelta(weeks=weeks)
            earlier_date = earlier.isoformat()
            if not is_date_dq_clean(db, earlier_date, as_of=cutoff):
                excluded.append(earlier_date)
                continue
            observed = _daily_value(db, query, parameters, earlier)
            if observed is None:
                excluded.append(earlier_date)
            else:
                history[earlier_date] = observed

    if len(history) < MIN_CLEAN_HISTORY:
        return DetectionResult(
            metric_name, day.isoformat(), "insufficient_history", dq,
            f"Only {len(history)} eligible history dates are available.",
            current_value=current, history_dates=tuple(history), excluded_history_dates=tuple(excluded),
        )

    baseline = median(history.values())
    mad = median(abs(observed - baseline) for observed in history.values())
    status, delta_pct, score, actionable, reason = _classify(current, baseline, mad)
    event = None
    if actionable:
        event = AnomalyEvent(
            event_id=f"{metric_name}-{day.isoformat()}",
            metric_name=metric_name,
            target_date=day.isoformat(),
            current_value=current,
            monitoring_baseline=baseline,
            delta_pct=delta_pct,
            robust_z_score=score,
            detector_status=status,
            severity="medium",
        )
    return DetectionResult(
        metric_name,
        day.isoformat(),
        status,
        dq,
        reason,
        current_value=current,
        monitoring_baseline=baseline,
        mad=mad,
        delta_pct=delta_pct,
        robust_z_score=score,
        history_dates=tuple(history),
        excluded_history_dates=tuple(excluded),
        anomaly_event=event,
    )
