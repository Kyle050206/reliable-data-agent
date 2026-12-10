"""Compare monitor rules on paired development replays without changing the runtime."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import get_args

from data.generate_data import BASELINE_DB, DAY_COUNT, SCENARIO_DATES, START_DATE, generate_fixtures
from eval.run_monitoring_baseline import FIRST_EVALUATION_DAY
from src.contracts.schemas import MetricName, RELATIVE_CHANGE_THRESHOLD
from src.monitoring.anomaly_detector import (
    LOOKBACK_WEEKS,
    MIN_CLEAN_HISTORY,
    ROBUST_Z_THRESHOLD,
    _classify,
    _daily_value,
    _metric_sql,
)
from src.monitoring.dq_checks import _load_metric_registry, _read_connection, run_dq_gate

DEV_SEEDS = (42, 43, 44, 45, 46)
DAYS = tuple(START_DATE + timedelta(days=offset) for offset in range(DAY_COUNT))
METRICS: tuple[MetricName, ...] = get_args(MetricName)
EXPECTED_DROPS: dict[str, tuple[MetricName, ...]] = {
    "S1": ("gmv", "traffic"),
    "S2": ("gmv", "cvr"),
    "S3": ("gmv", "aov"),
    "S5": ("paid_roas",),
}
REPLAY_MODES = {"isolated": "单场景隔离", "continuous": "全场景连续"}
DailyMetrics = dict[MetricName, float | None]
Timeline = dict[date, DailyMetrics | None]


@dataclass(frozen=True)
class Rule:
    label: str
    floor_days: int = 0
    z_threshold: float = ROBUST_Z_THRESHOLD


RULES = (
    Rule("Baseline v1"),
    Rule("28 天尺度下界", floor_days=28),
    Rule("42 天尺度下界", floor_days=42),
    Rule("Z 阈值 3.5", z_threshold=3.5),
)


@dataclass(frozen=True)
class Score:
    actionable: bool
    delta_pct: float | None
    z_score: float | None


@dataclass(frozen=True)
class DayResult:
    dq_halted: bool
    scores: dict[tuple[Rule, MetricName], Score]


@dataclass(frozen=True)
class SeedResult:
    seed: int
    clean: dict[date, DayResult]
    replay: dict[str, dict[str, DayResult]]
    s4_gmv_change: float | None


def _daily_observations(database: Path) -> Timeline:
    registry = _load_metric_registry()
    queries = {metric: _metric_sql(registry, metric) for metric in METRICS}
    observations: Timeline = {}
    with _read_connection(database) as conn:
        for day in DAYS:
            # In these fixtures each partition has a single, same-day refresh record.
            # Its quality at day end also applies when it is read as history.
            observations[day] = (
                {metric: _daily_value(conn, sql, count, day) for metric, (sql, count) in queries.items()}
                if run_dq_gate(conn, day)["dq_passed"] else None
            )
    return observations


def _history_value(history: Timeline, day: date, metric: MetricName) -> float | None:
    observations = history.get(day)
    return observations.get(metric) if observations is not None else None


def _relative_scale(history: Timeline, day: date, metric: MetricName, window: int) -> float:
    weekdays: dict[int, list[float]] = defaultdict(list)
    for offset in range(1, window + 1):
        earlier = day - timedelta(days=offset)
        value = _history_value(history, earlier, metric)
        if value is not None:
            weekdays[earlier.weekday()].append(value)

    residuals = []
    for values in weekdays.values():
        if len(values) < 2:
            continue
        centre = median(values)
        if centre != 0:
            residuals.extend((value - centre) / abs(centre) for value in values)
    if not residuals:
        return 0.0
    centre = median(residuals)
    return median(abs(residual - centre) for residual in residuals)


def _score_day(day: date, current: DailyMetrics | None, history: Timeline) -> DayResult:
    """Score a day's observable partitions against the supplied past timeline."""
    scores: dict[tuple[Rule, MetricName], Score] = {}
    if current is None:
        return DayResult(dq_halted=True, scores=scores)

    for metric, value in current.items():
        past = [
            prior_value for weeks in range(1, LOOKBACK_WEEKS + 1)
            if (prior_value := _history_value(history, day - timedelta(weeks=weeks), metric)) is not None
        ]
        if value is None or len(past) < MIN_CLEAN_HISTORY:
            continue
        baseline = median(past)
        local_mad = median(abs(previous - baseline) for previous in past)
        for rule in RULES:
            mad = local_mad
            if rule.floor_days:
                floor = abs(baseline) * _relative_scale(history, day, metric, rule.floor_days)
                mad = max(local_mad, floor)
            _, change, z_score, actionable, _ = _classify(value, baseline, mad)
            if z_score is not None and abs(z_score) < rule.z_threshold:
                actionable = False
            scores[rule, metric] = Score(actionable, change, z_score)
    return DayResult(dq_halted=False, scores=scores)


def evaluate() -> list[SeedResult]:
    """Generate and score the fixed development seeds with temporary databases."""
    results = []
    with TemporaryDirectory(prefix="datapilot-monitoring-dev-") as temporary:
        for seed in DEV_SEEDS:
            fixtures = generate_fixtures(Path(temporary) / str(seed), seed=seed, scenario_set="full8")
            clean = _daily_observations(fixtures / BASELINE_DB)
            full8 = _daily_observations(fixtures / "full8.duckdb")
            control = {day: _score_day(day, clean[day], clean) for day in DAYS[FIRST_EVALUATION_DAY - 1:]}
            # The generator injects only the target day's partition in single mode.
            # Pairing that partition from full8 with clean history is equivalent for scoring.
            replay = {
                mode: {case: _score_day(day, full8[day], history) for case, day in SCENARIO_DATES.items()}
                for mode, history in (("isolated", clean), ("continuous", full8))
            }
            mix_day = SCENARIO_DATES["S4"]
            baseline_gmv = _history_value(clean, mix_day, "gmv")
            replay_gmv = _history_value(full8, mix_day, "gmv")
            mix_change = None
            if baseline_gmv and replay_gmv is not None:
                mix_change = (replay_gmv - baseline_gmv) / abs(baseline_gmv)
            results.append(SeedResult(seed, control, replay, mix_change))
    return results


def _alerted(score: Score | None, *, downward: bool = False) -> bool:
    return score is not None and score.actionable and (
        not downward or (score.delta_pct is not None and score.delta_pct < 0)
    )


def _rate(hits: int, total: int) -> str:
    return f"{hits}/{total}（{hits / total:.2%}）" if total else "0/0（不可判定）"


def _false_positives(days: list[DayResult], rule: Rule) -> list[str]:
    by_day = [[day.scores.get((rule, metric)) for metric in METRICS] for day in days]
    cells = [
        _rate(sum(_alerted(score) for score in column), sum(score is not None for score in column))
        for column in zip(*by_day, strict=True)
    ]
    complete_days = [row for row in by_day if all(score is not None for score in row)]
    return [*cells, _rate(sum(any(_alerted(score) for score in row) for row in complete_days), len(complete_days))]


def _table(headers: tuple[str, ...], rows: list[list[str]]) -> list[str]:
    return [f"| {' | '.join(row)} |" for row in (headers, ("---",) * len(headers), *rows)]


def _detection_cell(days: list[DayResult], rule: Rule, metric: MetricName, *, downward: bool) -> str:
    scores = [day.scores.get((rule, metric)) for day in days]
    hits = sum(_alerted(score, downward=downward) for score in scores)
    unavailable = sum(score is None for score in scores)
    return f"{hits}/{len(scores)}" + (f"（{unavailable} 次不可判定）" if unavailable else "")


def render_report(results: list[SeedResult]) -> str:
    """Render counts with their observed denominators and both replay histories."""
    clean_days = [day for result in results for day in result.clean.values()]
    seeds = "、".join(str(result.seed) for result in results)
    lines = [
        "# 开发种子监控评测 / Monitoring Multiseed Development Benchmark", "",
        "监控整体验收状态为未通过。本报告用于开发比较，现行规则保持 Baseline v1。", "",
        "## 评测口径 / Method", "",
        f"- 开发种子为 {seeds}。正常版 Day {FIRST_EVALUATION_DAY}–{DAY_COUNT} "
        f"合计 {len(clean_days)} 个种子日期。误报率按可判定样本计算，任一指标误报每天只计一次，"
        "分母为五项指标均可判定的日期。",
        "- 同星期基线取前六周质检合格且指标有值的日期中位数，至少需要四个有效值。"
        f"所有规则沿用 {RELATIVE_CHANGE_THRESHOLD:.0%} 相对变化阈值与零基线处理。"
        f"Baseline v1 和尺度下界规则的稳健 Z 阈值为 {ROBUST_Z_THRESHOLD:.1f}。"
        "较高 Z 阈值只调整有 Z 分数的判定，零 MAD 时仍保留原有的相对变化回退。",
        "- 尺度下界使用目标日前 28 或 42 个日历日。对质检合格的指标值按星期分组，"
        "各组至少有两项观测且中位数非零时，计算 `(值 − 同星期组中位数) / abs(同星期组中位数)`。"
        "汇总残差的 MAD 乘目标日历史基线绝对值得到下界，再与局部 MAD 取较大值。"
        "没有可用残差时沿用局部 MAD。",
        "- 隔离回放取同种子注入后的目标日分区和正常版历史，等价于生成器 `single` 模式下该日的可见数据。"
        "连续回放取 `full8` 目标日与历史。质检失败日从历史中排除，历史业务异常按当时的可见值保留。",
        "- S1、S2、S3、S5 的**加粗单元格**统计目标指标向下告警的次数。"
        "其余单元格记录任意方向的告警次数。S4 的加粗 GMV 列也统计任意方向，作为整体变化的可见性，"
        "该场景的真值是两渠道结构偏移，净 GMV 方向由实现值决定。"
        "每个单元格分母是五次开发种子机会，未能判定的机会记为未检出并注记。",
        "- 质检由生产门控执行。评测只使用开发数据，无模型请求。"
        "同一数据集的回看窗口会重叠，两种回放也共享目标日。候选比较只作开发参考。", "",
        "## 正常版误报率 / Clean FPR", "",
        *_table(("规则", *METRICS, "任一指标"), [[rule.label, *_false_positives(clean_days, rule)] for rule in RULES]),
        "", "## 业务异常检出 / Business Recall", "",
        "汇总以场景事件为单位。S1、S2、S3 和 S5 中任一目标指标发生向下告警即算该事件命中。"
        "漏报名单按场景/种子展示。", "",
    ]
    aggregate = []
    for rule in RULES:
        cells = [rule.label]
        for mode in REPLAY_MODES:
            missed = [
                f"{case}/{result.seed}" for case, metrics in EXPECTED_DROPS.items() for result in results
                if not any(
                    _alerted(result.replay[mode][case].scores.get((rule, metric)), downward=True) for metric in metrics
                )
            ]
            total = len(results) * len(EXPECTED_DROPS)
            cells.extend((_rate(total - len(missed), total), "、".join(missed) or "无"))
        aggregate.append(cells)
    lines.extend(_table(("规则", "隔离检出率", "隔离漏报", "连续检出率", "连续漏报"), aggregate))

    for mode, label in REPLAY_MODES.items():
        rows = []
        for scenario in ("S1", "S2", "S3", "S4", "S5"):
            downward = EXPECTED_DROPS.get(scenario, ())
            expected = downward or ("gmv",)
            days = [result.replay[mode][scenario] for result in results]
            for rule in RULES:
                cells = [scenario, rule.label]
                for metric in METRICS:
                    count = _detection_cell(days, rule, metric, downward=metric in downward)
                    cells.append(f"**{count}**" if metric in expected else count)
                rows.append(cells)
        lines.extend(["", f"### {label}", "", *_table(("场景", "规则", *METRICS), rows)])

    mix = []
    for result in results:
        change = f"{result.s4_gmv_change:+.2%}" if result.s4_gmv_change is not None else "不可判定"
        days = [result.clean[SCENARIO_DATES["S4"]], *(result.replay[mode]["S4"] for mode in REPLAY_MODES)]
        outcomes = [day.scores.get((RULES[0], "gmv")) for day in days]
        mix.append([str(result.seed), change, *(
            "不可判定" if score is None else "告警" if score.actionable else "无告警" for score in outcomes
        )])
    lines.extend([
        "", "### S4 大盘成交额 / Mixed Channel Shifts", "",
        "GMV 变动对比同种子同日的正常版与注入版。告警按 Baseline v1 与各自的同星期历史对比。", "",
        *_table(("种子", "配对 GMV 变动", "正常版", *REPLAY_MODES.values()), mix),
    ])

    halts = [
        [scenario, *(_rate(sum(result.replay[mode][scenario].dq_halted for result in results), len(results))
                     for mode in REPLAY_MODES)]
        for scenario in ("S6", "S7")
    ]
    controls = []
    for mode, label in REPLAY_MODES.items():
        days = [result.replay[mode]["S8"] for result in results]
        for rule in RULES:
            false_seeds = [
                str(result.seed) for result, day in zip(results, days, strict=True)
                if any(_alerted(day.scores.get((rule, metric))) for metric in METRICS)
            ]
            controls.append([label, rule.label, *_false_positives(days, rule), "、".join(false_seeds) or "无"])
    lines.extend([
        "", "## 数据质量阻断 / DQ Halts", "",
        "S6 为订单延迟，S7 为订单主键重复。四种检测规则共用同一质检结果。", "",
        *_table(("场景", *REPLAY_MODES.values()), halts),
        "", "## S8 正常周日误报 / Sunday Control", "",
        *_table(("模式", "规则", *METRICS, "任一指标", "误报种子"), controls),
        "", "## 复现 / Reproduction", "", "从仓库根目录运行。", "", "```bash",
        "PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m eval.run_monitoring_multiseed \\",
        "  --output docs/dev-log/2026-12-10-monitoring-multiseed-dev.md",
        "```", "",
    ])
    return "\n".join(lines)


def main() -> None:
    """Run the offline development benchmark and emit a Markdown report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write Markdown to this path instead of stdout.")
    args = parser.parse_args()
    report = render_report(evaluate())
    if args.output is None:
        print(report, end="")
    else:
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
