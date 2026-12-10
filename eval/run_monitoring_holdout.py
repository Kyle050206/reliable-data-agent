"""Score the frozen Baseline v1 monitor on a preregistered synthetic holdout."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, get_args

from data.generate_data import BASELINE_DB, DAY_COUNT, SCENARIO_DATES, DataSplit, generate_fixtures
from eval.replay_support import (
    BASELINE_REVISION, BASELINE_TAG, PUBLIC_REPORTS, protocol_revision, verify_baseline, write_json_atomic, write_text_atomic,
)
from eval.run_monitoring_baseline import FIRST_EVALUATION_DAY, _alerted, _eligible
from eval.run_monitoring_multiseed import DAYS, DEV_SEEDS, EXPECTED_DROPS, METRICS, REPLAY_MODES, _table
from src.contracts.schemas import MetricName
from src.monitoring.anomaly_detector import DetectionResult, detect_anomaly
from src.monitoring.dq_checks import BUSINESS_TIME_ZONE, DatabaseSource, _read_connection

Report = dict[str, Any]
Day = dict[MetricName, DetectionResult]


@dataclass(frozen=True)
class SeedResult:
    """Keep clean controls and scenario replays paired on the same synthetic seed."""

    seed: int
    clean: list[Day]
    replay: dict[str, dict[str, Day]]


def _read_day(conn: DatabaseSource, day: date) -> Day:
    return {metric: detect_anomaly(conn, metric, day) for metric in METRICS}


def _observe_seed(root: Path, seed: int, split: DataSplit) -> SeedResult:
    """Call the frozen production monitor on physical clean and replay fixtures."""
    paired = generate_fixtures(root / "paired", seed=seed, scenario_set="full8", data_split=split)
    with _read_connection(paired / BASELINE_DB) as connection:
        clean = [_read_day(connection, day) for day in DAYS[FIRST_EVALUATION_DAY - 1:]]
    with _read_connection(paired / "full8.duckdb") as connection:
        continuous = {case: _read_day(connection, day) for case, day in SCENARIO_DATES.items()}

    # The S8 plan leaves its entire fixture clean, so the last clean day also
    # supplies the isolated Sunday control.
    isolated = {"S8": clean[-1]}
    for case, day in SCENARIO_DATES.items():
        if case == "S8":
            continue
        with TemporaryDirectory(prefix=f"{case}-", dir=root) as scratch:
            replay = generate_fixtures(
                Path(scratch) / "fixture", seed=seed, scenarios=[case], scenario_set="single", data_split=split,
            )
            with _read_connection(replay / f"single-{case}.duckdb") as connection:
                isolated[case] = _read_day(connection, day)
    return SeedResult(seed, clean, {"isolated": isolated, "continuous": continuous})


def _ratio(hits: int, total: int) -> Report:
    return {"count": hits, "denominator": total, "rate": hits / total if total else None}


def _false_positives(days: Sequence[Day]) -> Report:
    metrics = {}
    for metric in METRICS:
        eligible = [day[metric] for day in days if _eligible(day[metric])]
        metrics[metric] = _ratio(sum(_alerted(result) for result in eligible), len(eligible))
    complete = [day for day in days if all(_eligible(result) for result in day.values())]
    return {
        "candidate_days": len(days), "metrics": metrics,
        "any_metric": _ratio(sum(any(_alerted(result) for result in day.values()) for day in complete), len(complete)),
    }


def _scenario_alerts(case: str, days: Sequence[Day]) -> Report:
    metrics = {}
    for metric in METRICS:
        detected = [day[metric] for day in days if _alerted(day[metric])]
        metrics[metric] = {
            "any_direction": _ratio(len(detected), len(days)),
            "downward": _ratio(sum(result.delta_pct is not None and result.delta_pct < 0 for result in detected), len(days)),
            "unavailable": sum(not _eligible(day[metric]) for day in days),
        }

    targets = EXPECTED_DROPS.get(case, ())
    return {
        "metrics": metrics,
        "expected_downward_metrics": list(targets),
        "detected_by_any_expected_metric": None if not targets else _ratio(
            sum(
                any(_alerted(day[metric]) and day[metric].delta_pct is not None and day[metric].delta_pct < 0 for metric in targets)
                for day in days
            ),
            len(days),
        ),
    }


def summarize(results: Sequence[SeedResult]) -> Report:
    """Report denominators explicitly and keep the two replay modes independent."""
    modes = {}
    for mode in REPLAY_MODES:
        diagnostics = {case: [row.replay[mode][case] for row in results] for case in SCENARIO_DATES}
        halts = {
            case: _ratio(
                sum(all(metric.detector_status == "halted_dq_issue" for metric in day.values()) for day in diagnostics[case]),
                len(results),
            )
            for case in ("S6", "S7")
        }
        sunday = _false_positives(diagnostics["S8"])
        control = sunday["any_metric"]
        modes[mode] = {
            "scenario_detection": {case: _scenario_alerts(case, diagnostics[case]) for case in tuple(SCENARIO_DATES)[:5]},
            "dq_halts": halts,
            "sunday_control": sunday,
            "checks": {
                "all_dq_events_halted": all(halt["count"] == len(results) for halt in halts.values()),
                "sunday_fully_scored_without_alert": control["denominator"] == len(results) and control["count"] == 0,
            },
        }
    return {
        "clean_false_positives": _false_positives([day for row in results for day in row.clean]),
        "clean_by_seed": [{"seed": row.seed, **_false_positives(row.clean)} for row in results],
        "replays": modes,
    }


def _fraction(stats: Report) -> str:
    return f"{stats['count']}/{stats['denominator']}"


def _percent(stats: Report) -> str:
    rate = stats["rate"]
    return f"{_fraction(stats)}（{rate:.2%}）" if rate is not None else "0/0（无可判定样本）"


def render_markdown(report: Report) -> str:
    """Render frozen monitoring measurements and the two control checks."""
    result = report["summary"]
    clean = result["clean_false_positives"]
    protocol = report["protocol"]
    title = "留出盲测" if report["data_split"] == "held_out" else "开发验证"
    lines = [
        f"# Baseline v1 监控{title} / Monitoring Baseline v1", "",
        f"- 冻结代码 {BASELINE_TAG} · {BASELINE_REVISION[:7]}",
        f"- 评测版本 {protocol['commit'] or '开发工作区'} · {protocol['committed_at'] or '尚未预注册'}",
        f"- 种子 {report['seeds']} · 模型调用 0 次",
        "", "## 正常日误报 / Clean False Positives", "",
        f"Day {FIRST_EVALUATION_DAY}–{DAY_COUNT} 共 {clean['candidate_days']} 个种子日期。"
        "每项误报率以该指标可判定日为分母，任一指标以五项均可判定的日为分母。",
        "",
        *_table(
            ("范围", *METRICS, "任一指标"), [
                [label, *(_percent(row["metrics"][metric]) for metric in METRICS), _percent(row["any_metric"])]
                for label, row in [("合计", clean), *((str(row["seed"]), row) for row in result["clean_by_seed"])]
            ],
        ),
        "", "## 业务场景检出 / Scenario Detection", "",
        "标星指标按预期的下降方向计检出，其他指标展示任意方向告警。"
        "S4 是结构偏移观察项，大盘 GMV 的方向随样本变动。JSON 同时给出两种方向统计和不可判定计数。",
    ]
    for mode, label in REPLAY_MODES.items():
        view = result["replays"][mode]
        rows = []
        for case, measurement in view["scenario_detection"].items():
            targets = measurement["expected_downward_metrics"]
            cells = []
            for metric in METRICS:
                counts = measurement["metrics"][metric]
                measure = counts["downward"] if metric in targets else counts["any_direction"]
                unavailable = f"（不可判定 {counts['unavailable']}）" if counts["unavailable"] else ""
                cells.append(f"{_fraction(measure)}{'*' if metric in targets else ''}{unavailable}")
            expected = measurement["detected_by_any_expected_metric"]
            rows.append([case, *cells, _fraction(expected) if expected else "观察项"])
        checks = view["checks"]
        sunday = view["sunday_control"]
        lines.extend([
            "", f"### {label}", "",
            *_table(("场景", *METRICS, "至少一项预期指标检出"), rows),
            "",
            f"- S6 延迟阻断 {_percent(view['dq_halts']['S6'])}，"
            f"S7 重复阻断 {_percent(view['dq_halts']['S7'])}。"
            f"质检要求{'达标' if checks['all_dq_events_halted'] else '未达标'}。",
            f"- S8 周日任一指标误报 {_percent(sunday['any_metric'])}。"
            f"周日对照要求{'达标' if checks['sunday_fully_scored_without_alert'] else '未达标'}。",
            "",
            *_table(
                ("S8 指标", *METRICS, "任一指标"),
                [["误报", *(_percent(sunday["metrics"][metric]) for metric in METRICS), _percent(sunday["any_metric"])]],
            ),
        ])
    lines.extend([
        "", "## 路线 A 的检出边界 / Aggregate Sensitivity", "",
        "Baseline v1 在全站粒度比较同星期历史。局部变化汇总到全站后可能低于告警阈值。"
        "这里如实报告 S2 地区 CVR 与 S5 渠道 ROAS 场景的大盘检出率。"
        "质检和周日对照单独判定，报告保留其它场景漏报和正常日误报。",
    ])
    return "\n".join(lines) + "\n"


def run_monitoring(output: Path, *, seeds: Sequence[int], split: DataSplit) -> Report:
    """Evaluate a named split and write report files with no model API calls."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct seeds.")
    if split == "development" and set(seeds) - set(DEV_SEEDS):
        raise ValueError(f"Use development seeds from {DEV_SEEDS}.")
    if split == "held_out" and set(seeds).intersection(DEV_SEEDS):
        raise ValueError("A held-out run requires seeds outside the development set.")
    markdown = output / "monitoring_holdout_report.md"
    structured = output / "monitoring_holdout_report.json"
    if markdown.exists() or structured.exists():
        raise FileExistsError(f"Choose a new output directory for the monitoring report: {output}")

    verify_baseline()
    protocol = protocol_revision(held_out=split == "held_out")
    started = datetime.now(BUSINESS_TIME_ZONE).isoformat()
    with TemporaryDirectory(prefix="datapilot-monitor-eval-") as temporary:
        results = [_observe_seed(Path(temporary) / str(seed), seed, split) for seed in seeds]

    report = {
        "baseline": {"tag": BASELINE_TAG, "revision": BASELINE_REVISION},
        "protocol": protocol, "started_at": started, "seeds": list(seeds), "data_split": split, "api_requests": 0,
        "summary": summarize(results),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_text_atomic(markdown, render_markdown(report))
    write_json_atomic(structured, report)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Run the frozen monitor for the explicitly selected data split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append", required=True, help="Repeat for additional seeds.")
    parser.add_argument("--data-split", choices=get_args(DataSplit), default="held_out")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    output = args.output_dir or (
        PUBLIC_REPORTS if args.data_split == "held_out" else Path(".cache/datapilot/eval/monitoring-development")
    )
    try:
        run_monitoring(output, seeds=args.seed, split=args.data_split)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(f"报告 {(output / 'monitoring_holdout_report.md').resolve()}")


if __name__ == "__main__":
    main()
