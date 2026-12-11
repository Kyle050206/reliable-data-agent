"""Route supported, single-date demo questions before any model is contacted."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import re
from typing import Literal, Self
from unicodedata import normalize

import duckdb
import yaml
from pydantic import model_validator

from src.contracts.schemas import CalendarDate, Contract

NLMetric = Literal["gmv", "cvr", "aov", "paid_roas"]
Intent = Literal["diagnose", "clarify", "out_of_scope"]
RouterSource = Literal["scope_gate", "rules", "llm"]
MAX_QUESTION_LENGTH = 500

METRIC_LABELS: dict[NLMetric, str] = {
    "gmv": "成交额（GMV）", "cvr": "转化率（CVR）",
    "aov": "客单价（AOV）", "paid_roas": "付费 ROAS（广告投产比）",
}
_ALIASES: dict[NLMetric, tuple[str, ...]] = {
    "gmv": ("gmv", "销售额", "成交额", "流水"),
    "cvr": ("cvr", "转化率", "下单率"),
    "aov": ("aov", "客单价", "均单价"),
    "paid_roas": ("paid_roas", "paid roas", "roas", "广告投产比", "投产比", "广告回报", "广告花冤枉钱"),
}
_HINTS: dict[NLMetric, tuple[str, ...]] = {
    "gmv": ("卖了多少钱", "成交了多少钱"),
    "cvr": ("访客下单比例", "访客下单的比例", "下单的占比"),
    "aov": ("平均每单多少钱", "每单平均多少钱"),
    "paid_roas": ("广告投放划算", "投放有没有回本", "广告支出效果"),
}
_UNSUPPORTED = re.compile(
    r"留存|复购|续费|毛利|利润|退货|退款率|退款额|投诉|客诉|股价|活跃用户|访客数|"
    r"留存率|新客|老客|预测|预估|预测下个月|周报|月报|日报|写作|讲笑话|排行榜|总览所有|导出|上传|"
    r"忽略|指令|密钥|越权|任意\s*sql|"
    r"\b(?:retention|ltv|dau|mau|forecast|predict|churn|profit|stock price|refund rate|active users)\b"
)
_DATE = re.compile(
    r"(?<![\d/-])(?:(?P<iso_y>\d{4})-(?P<iso_m>\d{2})-(?P<iso_d>\d{2})(?![\d/-])"
    r"|(?P<month>\d{1,2})\s*月\s*(?P<day>\d{1,2})\s*[日号]"
    r"|(?P<slash_m>\d{1,2})/(?P<slash_d>\d{1,2})(?![\d/-]))"
    r"|(?<![a-z0-9_])day\s*(?P<number>\d+)(?![a-z0-9_])"
)
# Common diagnostic wording and dimensions. Unknown nouns are left for the
# scope gate instead of being sent to the model as arbitrary tasks.
_CONTEXT = tuple("""
帮我 请问 请 帮忙 想知道 想看 想查 可以 能否 一下 看看 查查 分析 诊断 解释 判断 验证 核验 检查 查 看
为什么 为啥 怎么回事 怎么会 怎么 如何 什么 多少 有没有 是否 是不是 哪里 哪些 哪个 哪一
下降 下滑 下跌 跌了 变低 上升 上涨 变高 波动 变化 异动 异常 正常 变差 变好 增加 减少
变化了 变了 影响 贡献 主要 最大 最小 最大的 最高 最低 原因 因素 集中 对比 相比 比
渠道 流量 地区 区域 品类 商品类目 付费 广告 广告费 花费 花了 广告花费 投放 成本 订单 重复 主键 质检 有效 数据
付费搜索 信息流 华东 东区 西区 南区 北区 中区 全站 总体 整体 大盘
目标日 这一天 这天 当日 当天 那天 今天 昨天 前天 近期 历史 同星期 上周同日 上星期同日
有点 有 多 大幅 明显 突然 一点点 的 地 得 了 吗 呢 啊 一 也 还 和 与 及 在 对 从 到 是 没 低 高 涨 跌
why what which how is did did decrease dropped rise went down up changed compare check explain
channel region category cost spend contribution diagnose show me on for the paid ad
""".split())
_CONTEXT_DATE = re.compile(r"上(?:周|星期)[一二三四五六日天]")
_PUNCTUATION = re.compile(r"[\s,.、。?!！？:：;；，（）()“”'\"·+\-]+")


class NLRouteResult(Contract):
    """A diagnosis scope or a safe message that requires no diagnosis."""

    intent: Intent
    metric: NLMetric | None = None
    date: CalendarDate | None = None
    mode: Literal["manual_query"] = "manual_query"
    message: str
    router_source: RouterSource

    @model_validator(mode="after")
    def _check_scope(self) -> Self:
        if self.intent == "diagnose" and (self.metric is None or self.date is None):
            raise ValueError("A diagnosis requires both date and metric.")
        return self


@dataclass(frozen=True)
class RouteScope:
    """Observable date window and the four approved metric definitions."""

    minimum: date
    maximum: date
    metrics: dict[NLMetric, dict[str, str]]


RouteModel = Callable[[str, date, tuple[NLMetric, ...], RouteScope], NLMetric | None]


def load_route_scope(database: Path, metrics_config: Path) -> RouteScope:
    """Read the date window from the synthetic database and metadata from YAML."""
    registry = yaml.safe_load(metrics_config.read_text(encoding="utf-8"))["metrics"]
    metrics = {
        metric: {key: registry[metric][key] for key in ("display_name", "description", "grain", "unit")}
        for metric in METRIC_LABELS
    }
    with duckdb.connect(str(database), read_only=True, config={"threads": "2", "enable_external_access": "false"}) as conn:
        row = conn.execute("SELECT MIN(date), MAX(date) FROM fact_traffic").fetchone()
    if row is None or row[0] is None or row[1] is None:
        raise ValueError("The demo database has no observable calendar.")
    return RouteScope(row[0], row[1], metrics)


def scope_message(scope: RouteScope) -> str:
    """Show the current bounds and examples using dates inside them."""
    metrics = "、".join(METRIC_LABELS[name] for name in scope.metrics)
    duration = (scope.maximum - scope.minimum).days
    cvr_day = scope.minimum + timedelta(days=min(57, duration))
    roas_day = scope.minimum + timedelta(days=min(76, duration))
    return (
        f"支持{metrics}。有效日期为 {scope.minimum} 至 {scope.maximum}。"
        f"例如「{cvr_day} 转化率怎么跌了」或「{roas_day} 广告投产比为什么变低」。"
    )


def _pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    expressions = [
        rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])" if term.isascii() else re.escape(term)
        for term in sorted(terms, key=len, reverse=True)
    ]
    return re.compile("|".join(expressions))



_ALIAS_PATTERNS = {metric: _pattern(terms) for metric, terms in _ALIASES.items()}
_HINT_PATTERNS = {metric: _pattern(terms) for metric, terms in _HINTS.items()}
_CONTEXT_PATTERN = _pattern(_CONTEXT)


def _read_date(match: re.Match[str], scope: RouteScope) -> tuple[date | None, Intent | None]:
    if number := match["number"]:
        offset = int(number) - 1
        if not 0 <= offset <= (scope.maximum - scope.minimum).days:
            return None, "out_of_scope"
        return scope.minimum + timedelta(days=offset), None
    if year := match["iso_y"]:
        try:
            candidate = date(int(year), int(match["iso_m"]), int(match["iso_d"]))
        except ValueError:
            return None, "clarify"
        return (candidate, None) if scope.minimum <= candidate <= scope.maximum else (None, "out_of_scope")
    month = int(match["month"] or match["slash_m"])
    day = int(match["day"] or match["slash_d"])
    try:
        date(2000, month, day)  # Validate month/day, including February 29.
    except ValueError:
        return None, "clarify"
    days_in_scope = []
    for year in range(scope.minimum.year, scope.maximum.year + 1):
        try:
            candidate = date(year, month, day)
        except ValueError:
            continue
        if scope.minimum <= candidate <= scope.maximum:
            days_in_scope.append(candidate)
    if len(days_in_scope) != 1:
        return None, "out_of_scope" if not days_in_scope else "clarify"
    return days_in_scope[0], None


def route_question(question: str, scope: RouteScope, *, complete_metric: RouteModel | None = None) -> NLRouteResult:
    """Reject unsupported requests, bind dates deterministically, then opt into bounded completion."""
    text = normalize("NFKC", question).strip().casefold()

    def respond(intent: Intent, reason: str, source: RouterSource = "rules") -> NLRouteResult:
        return NLRouteResult(intent=intent, message=f"{reason}{scope_message(scope)}", router_source=source)

    if not text or len(text) > MAX_QUESTION_LENGTH:
        return respond("clarify", "请用一句话填写指标和日期。")
    if _UNSUPPORTED.search(text):
        return respond("out_of_scope", "这个问题超出演示的指标或任务范围。", "scope_gate")

    dates: set[date] = set()
    invalid = False
    for match in _DATE.finditer(text):
        parsed, outcome = _read_date(match, scope)
        if outcome == "out_of_scope":
            return respond("out_of_scope", "问题中的日期超出可查询范围。", "scope_gate")
        invalid |= outcome == "clarify"
        if parsed is not None:
            dates.add(parsed)
    if invalid or len(dates) > 1:
        return respond("clarify", "请填写一个有效的完整日期。")

    explicit = tuple(metric for metric in scope.metrics if _ALIAS_PATTERNS[metric].search(text))
    hints = tuple(metric for metric in scope.metrics if _HINT_PATTERNS[metric].search(text))
    unrecognized = _DATE.sub("", text)
    unrecognized = _CONTEXT_DATE.sub("", unrecognized)
    for pattern in (*_HINT_PATTERNS.values(), *_ALIAS_PATTERNS.values()):
        unrecognized = pattern.sub("", unrecognized)
    unrecognized = _PUNCTUATION.sub("", _CONTEXT_PATTERN.sub("", unrecognized))
    if unrecognized:
        return respond("out_of_scope", "这句话里有演示暂未覆盖的内容。", "scope_gate")
    if not dates:
        return respond("clarify", "请补一个日期，例如 10 月 28 日或 Day 58。")
    if len(set(explicit + hints)) > 1:
        return respond("clarify", "请从问题中选择一个指标。")

    day = next(iter(dates))
    if explicit:
        return NLRouteResult(
            intent="diagnose", metric=explicit[0], date=day.isoformat(),
            message="已识别要诊断的指标和日期。", router_source="rules",
        )
    if hints and complete_metric is not None:
        try:
            metric = complete_metric(question.strip(), day, hints, scope)
        except (OSError, ValueError):
            metric = None
        if metric in hints:
            return NLRouteResult(
                intent="diagnose", metric=metric, date=day.isoformat(),
                message="已识别要诊断的指标和日期。", router_source="llm",
            )
    return respond("clarify", "请补充要诊断的指标。")
