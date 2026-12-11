"""Verify deterministic scope checks and the shared live request allowance."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request

import pytest

pytest.importorskip("streamlit")

from app import load_replay
from demo import cloud_runtime as runtime
from demo.nl_router import METRIC_LABELS, route_question
from src.agent import prompts


@pytest.fixture(scope="module")
def data() -> runtime.DemoData:
    return runtime.demo_data()


def _deny_api(*args: object, **kwargs: object) -> None:
    pytest.fail("This question should return before any model request.")


@pytest.mark.parametrize("question", [
    "帮我查下 2026-10-28 的 7 日留存率",
    "预测下个月 GMV",
    "2025-01-01 的 GMV 怎么变了",
    "Day 91 的客单价是多少",
    "10月28号销售额与用户裂变率怎么样",
    "2026-10-28 广告投放划算吗？顺便写一篇总结",
])
def test_out_of_scope_is_zero_call_even_with_a_key(
    data: runtime.DemoData, question: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime, "urlopen", _deny_api)
    monkeypatch.setattr(prompts, "urlopen", _deny_api)
    run = runtime.DemoRun(data, runtime.DailyBudget(50), runtime.SessionBudget(), api_key="test-key")
    route = run.route(question)
    assert (route.intent, route.router_source) == ("out_of_scope", "scope_gate")
    assert run.api_requests == 0
    assert all(label in route.message for label in METRIC_LABELS.values())
    assert f"{data.scope.minimum} 至 {data.scope.maximum}" in route.message


@pytest.mark.parametrize(("question", "metric", "day"), [
    ("10月28号转化率怎么跌了", "cvr", "2026-10-28"),
    ("10 月 28 日的下单率", "cvr", "2026-10-28"),
    ("Day 58 的 CVR", "cvr", "2026-10-28"),
    ("10/15 的流水", "gmv", "2026-10-15"),
    ("2026-11-07 的均单价", "aov", "2026-11-07"),
    ("11月16号广告花冤枉钱了吗？", "paid_roas", "2026-11-16"),
])
def test_alias_and_date_command_routes_without_model(data: runtime.DemoData, question: str, metric: str, day: str) -> None:
    route = route_question(question, data.scope, complete_metric=_deny_api)
    assert (route.intent, route.metric, route.date, route.router_source) == ("diagnose", metric, day, "rules")


@pytest.mark.parametrize("question", [
    "转化率为什么跌了", "昨天的转化率为什么跌了", "10月32号的 GMV",
    "10月28号到10月29号的成交额", "10月28日 GMV 和客单价",
])
def test_missing_or_ambiguous_scope_requires_clarification(data: runtime.DemoData, question: str) -> None:
    route = route_question(question, data.scope, complete_metric=_deny_api)
    assert route.intent == "clarify" and route.date is None


def _reply(answer: dict[str, object]) -> BytesIO:
    return BytesIO(json.dumps({
        "choices": [{"message": {"content": json.dumps(answer)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
    }).encode())


def test_bounded_semantic_completion_shares_quota_with_diagnosis(
    data: runtime.DemoData, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    def complete(request: Request, *, timeout: float) -> BytesIO:
        body = json.loads(request.data)
        seen.append(body)
        format_ = body["response_format"]["json_schema"]
        assert format_["strict"] is True
        assert format_["schema"]["properties"]["metric"]["enum"] == ["paid_roas", None]
        return _reply({"metric": "paid_roas"})

    monkeypatch.setattr(runtime, "urlopen", complete)
    monkeypatch.setattr(prompts, "urlopen", _deny_api)
    run = runtime.DemoRun(data, runtime.DailyBudget(1), runtime.SessionBudget(), api_key="test-key")
    route = run.route("2026-11-16 广告投放划算吗")
    assert (route.intent, route.router_source) == ("diagnose", "llm")
    assert (route.metric, route.date) == ("paid_roas", "2026-11-16")
    replay = load_replay(run.diagnose(route.metric, date.fromisoformat(route.date)))
    assert replay is not None and replay.report.validation_passed
    assert replay.trace.execution_engine == "offline" and replay.trace.llm_call_count == 1
    assert replay.trace.total_tokens == 18 and len(seen) == 1


def _diagnose_cvr(run: runtime.DemoRun):
    path = run.diagnose("cvr", date(2026, 10, 28))
    replay = load_replay(path)
    assert replay is not None and replay.report.validation_passed and replay.report.status == "completed"
    return replay


@pytest.fixture
def model_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls = []

    def model(request: Request, *, timeout: float) -> BytesIO:
        body = json.loads(request.data)
        calls.append(body)
        if body["response_format"]["type"] == "json_schema":
            payload = json.loads(body["messages"][-1]["content"])
            tool = "finish" if payload["steps_already_taken"] else "rank_dimension"
            return _reply({"tool": tool, "dimension": None, "sql": None})
        return _reply({
            "executive_summary": "已取得相应数据证据。",
            "unverified_hypotheses": ["可进一步核查对应业务的原始记录。"],
        })

    monkeypatch.setattr(prompts, "urlopen", model)
    return calls


def test_daily_limit_counts_actual_attempts_across_sessions(
    data: runtime.DemoData, model_calls: list[dict[str, object]],
) -> None:
    budget = runtime.DailyBudget(4)
    first = _diagnose_cvr(runtime.DemoRun(data, budget, runtime.SessionBudget(), api_key="test-key"))
    second = _diagnose_cvr(runtime.DemoRun(data, budget, runtime.SessionBudget(), api_key="test-key"))
    third = _diagnose_cvr(runtime.DemoRun(data, budget, runtime.SessionBudget(), api_key="test-key"))
    assert len(model_calls) == 4
    assert (first.trace.execution_engine, first.trace.llm_call_count, first.trace.total_tokens) == ("live", 3, 54)
    assert (second.trace.execution_engine, second.trace.llm_call_count, second.trace.total_tokens) == ("offline", 1, 18)
    assert (third.trace.execution_engine, third.trace.llm_call_count, third.trace.total_tokens) == ("offline", 0, 0)


def test_session_cooldown_and_cap_degrade_to_offline(
    data: runtime.DemoData, model_calls: list[dict[str, object]],
) -> None:
    clock = [0.0]
    daily = runtime.DailyBudget(50)
    session = runtime.SessionBudget(limit=2, clock=lambda: clock[0])
    for instant, expected in ((0.0, "live"), (2.9, "offline"), (3.0, "live"), (6.0, "offline")):
        clock[0] = instant
        replay = _diagnose_cvr(runtime.DemoRun(data, daily, session, api_key="test-key"))
        assert replay.trace.execution_engine == expected
    assert len(model_calls) == 6


def test_daily_limit_is_atomic_and_resets_on_date_change() -> None:
    day = [date(2026, 12, 10)]
    budget = runtime.DailyBudget(5, today=lambda: day[0])
    with ThreadPoolExecutor(max_workers=12) as pool:
        accepted = sum(pool.map(lambda _: budget.take(), range(24)))
    assert accepted == 5 and not budget.take()
    day[0] = date(2026, 12, 11)
    assert budget.take()


def test_dq_halt_never_spends_a_request(data: runtime.DemoData, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prompts, "urlopen", _deny_api)
    budget = runtime.DailyBudget(1)
    run = runtime.DemoRun(data, budget, runtime.SessionBudget(), api_key="test-key")
    replay = load_replay(run.diagnose("gmv", date(2026, 11, 23)))
    assert replay is not None and replay.report.status == "halted_dq_issue"
    assert replay.trace.llm_call_count == 0 and budget.take()


def test_transport_failure_degrades_without_writing_key(
    data: runtime.DemoData, monkeypatch: pytest.MonkeyPatch,
) -> None:
    credential = "test-credential-which-must-stay-private"

    def unavailable(*args: object, **kwargs: object) -> None:
        raise TimeoutError(f"Authorization: Bearer {credential}")

    monkeypatch.setattr(prompts, "urlopen", unavailable)
    run = runtime.DemoRun(data, runtime.DailyBudget(5), runtime.SessionBudget(), api_key=credential)
    replay = _diagnose_cvr(run)
    assert replay.trace.execution_engine == "offline"
    assert replay.trace.llm_call_count == 1 and replay.trace.total_tokens is None
    assert replay.directory.parent == Path(data.scratch.name)
    for path in replay.directory.iterdir():
        content = path.read_text(encoding="utf-8")
        assert credential not in content and "Authorization" not in content and "OPENAI_API_KEY" not in content
