"""Reproduce the development monitoring baseline with the existing detector."""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path
from typing import get_args

import duckdb

from data.generate_data import (
    BASELINE_DB,
    DAY_COUNT,
    DEFAULT_OUTPUT,
    GROUND_TRUTH_PATH,
    REPLAY_DB,
    START_DATE,
    TRAFFIC_DROP_DATE,
)
from src.contracts.schemas import MetricName
from src.monitoring.anomaly_detector import DetectionResult, detect_anomaly

FIRST_EVALUATION_DAY = 43
SUNDAY_CONTROL = START_DATE + timedelta(days=DAY_COUNT - 1)
ELIGIBLE_STATUSES = frozenset(("normal", "alert", "mad_zero_fallback"))
READ_ONLY_CONFIG = {"threads": "2", "enable_external_access": "false"}


def _eligible(result: DetectionResult) -> bool:
    return result.detector_status in ELIGIBLE_STATUSES


def _alerted(result: DetectionResult) -> bool:
    event = result.anomaly_event
    return event is not None and event.is_actionable


def _control_outcome(database: str, result: DetectionResult) -> dict[str, object]:
    return {
        "database": database,
        "date": result.target_date,
        "metric": result.metric_name,
        "expected": "no_alert",
        "observed": result.detector_status,
        "passed": _eligible(result) and not _alerted(result),
        "z": result.robust_z_score,
        "change": result.delta_pct,
    }


def evaluate_monitoring_baseline(fixture_dir: Path) -> dict[str, object]:
    """Measure false alerts on the development fixtures without changing them."""
    metadata = json.loads((fixture_dir / GROUND_TRUTH_PATH).read_text(encoding="utf-8"))
    if metadata["data_split"] != "development":
        raise ValueError("The monitoring baseline requires development fixtures.")

    days = [
        START_DATE + timedelta(days=offset)
        for offset in range(FIRST_EVALUATION_DAY - 1, DAY_COUNT)
    ]
    metrics: tuple[MetricName, ...] = get_args(MetricName)
    summaries: dict[str, object] = {}
    control_outcomes: list[dict[str, object]] = []
    alert_dates: set[str] = set()
    all_metrics_eligible = {day.isoformat() for day in days}
    with duckdb.connect(
        str(fixture_dir / BASELINE_DB), read_only=True, config=READ_ONLY_CONFIG
    ) as baseline:
        for metric in metrics:
            eligible_dates: set[str] = set()
            false_alerts: list[str] = []
            for day in days:
                result = detect_anomaly(baseline, metric, day)
                if _eligible(result):
                    eligible_dates.add(result.target_date)
                    if _alerted(result):
                        false_alerts.append(result.target_date)
                if day in (TRAFFIC_DROP_DATE, SUNDAY_CONTROL):
                    control_outcomes.append(_control_outcome(BASELINE_DB, result))
            summaries[metric] = {
                "eligible_days": len(eligible_dates),
                "false_alert_count": len(false_alerts),
                "false_alert_rate": (
                    len(false_alerts) / len(eligible_dates) if eligible_dates else None
                ),
                "false_alert_dates": false_alerts,
            }
            all_metrics_eligible.intersection_update(eligible_dates)
            alert_dates.update(false_alerts)

    with duckdb.connect(
        str(fixture_dir / REPLAY_DB), read_only=True, config=READ_ONLY_CONFIG
    ) as replay:
        for metric in metrics:
            result = detect_anomaly(replay, metric, SUNDAY_CONTROL)
            control_outcomes.append(_control_outcome(REPLAY_DB, result))

    counted_alert_dates = alert_dates & all_metrics_eligible
    return {
        "seed": metadata["seed"],
        "data_split": metadata["data_split"],
        "first_date": days[0].isoformat(),
        "last_date": days[-1].isoformat(),
        "days_in_window": len(days),
        "metrics": summaries,
        "any_metric": {
            "eligible_days": len(all_metrics_eligible),
            "false_alert_count": len(counted_alert_dates),
            "false_alert_rate": (
                len(counted_alert_dates) / len(all_metrics_eligible) if all_metrics_eligible else None
            ),
            "false_alert_dates": sorted(counted_alert_dates),
        },
        "control_checks": control_outcomes,
        "monitoring_acceptance": {
            "status": "not_passed",
            "failed_control_checks": sum(not outcome["passed"] for outcome in control_outcomes),
            "independent_evaluation": "pending_full_eight_scenario_benchmark",
        },
    }


def main() -> None:
    """Print the assessment independently of the code test suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(evaluate_monitoring_baseline(args.fixture_dir), indent=2))


if __name__ == "__main__":
    main()
