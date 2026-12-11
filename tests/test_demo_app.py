"""Exercise the single-question page and the bundled playback without a model key."""

from dataclasses import replace
from math import inf, nextafter
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

import app
from demo import cloud_runtime, replay_validation
from src.agent import prompts
from src.tools.attribution import OrderSample
from src.validation import evidence_checker


def _no_http(*args: object, **kwargs: object) -> None:
    pytest.fail("An offline, rejected or replayed request must not contact a model.")


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setattr(cloud_runtime, "_setting", lambda name: None)
    monkeypatch.setattr(cloud_runtime, "urlopen", _no_http)
    monkeypatch.setattr(prompts, "urlopen", _no_http)
    return AppTest.from_file(str(app.ROOT / "app.py")).run(timeout=25)


def _button(page: AppTest, label: str):
    return next(item for item in page.button if item.label == label)


def _ask(page: AppTest, question: str) -> app.QuestionOutcome:
    page.text_input(key="natural-question").set_value(question)
    _button(page, "开始诊断").click().run(timeout=25)
    assert not page.exception and not page.error
    return page.session_state["demo-question-result"]


def test_only_matching_report_and_trace_are_loaded(tmp_path: Path) -> None:
    good = app.load_replay(app.REPORTS_ROOT / "S1")
    assert good is not None and good.trace.status == "completed"
    (tmp_path / "report.json").write_text(good.report.model_dump_json(), encoding="utf-8")
    assert app.load_replay(tmp_path) is None
    trace = good.trace.model_copy(update={"request_id": "mismatched"}).model_dump_json()
    (tmp_path / "trace.json").write_text(trace, encoding="utf-8")
    assert app.load_replay(tmp_path) is None


def test_all_seven_bundled_replays_load_without_local_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name, scenario in app.SCENARIOS.items():
        (record,) = app.find_replays(app.REPORTS_ROOT, scenario)
        assert record.directory.name == name
        assert record.trace.status == scenario.expected_status
        assert replay_validation.validate_archived_report(record.report)
        if scenario.expected_status == "halted_dq_issue":
            assert record.trace.llm_call_count == 0
        for artifact in ("report.json", "report.md", "trace.json"):
            contents = (record.directory / artifact).read_text(encoding="utf-8")
            assert "/Users/" not in contents and "Authorization: Bearer" not in contents
    assert not (tmp_path / ".cache").exists()


@pytest.mark.parametrize("roundoff_only", [True, False], ids=["adjacent-float", "material-difference"])
def test_archived_welch_allows_only_roundoff(monkeypatch: pytest.MonkeyPatch, roundoff_only: bool) -> None:
    record = app.load_replay(app.REPORTS_ROOT / "S3")
    assert record is not None
    original_report = record.report.model_dump_json()
    original_welch = evidence_checker.welch_from_samples

    def changed_result(current: OrderSample, baseline: OrderSample):
        result = original_welch(current, baseline)
        if result.p_value is None:
            return result
        updated = nextafter(result.p_value, inf) if roundoff_only else result.p_value * 1.01
        return replace(result, p_value=min(1.0, updated))

    monkeypatch.setattr(evidence_checker, "welch_from_samples", changed_result)
    monkeypatch.setattr(replay_validation, "welch_from_samples", changed_result)
    assert not evidence_checker.validate_diagnosis_report(record.report)[0]
    assert replay_validation.validate_archived_report(record.report) is roundoff_only
    assert record.report.model_dump_json() == original_report


def test_archived_welch_keeps_the_original_significance_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    record = app.load_replay(app.REPORTS_ROOT / "S3")
    assert record is not None
    report = record.report.model_copy(deep=True)
    channel_rank = next(item for item in report.evidence_list if item.evidence_id.startswith("rank-aov-channel_id"))
    row = next(item for item in channel_rank.preview_rows if item["p_value"] is not None and not item["is_significant"])
    threshold = channel_rank.summary_metrics["adjusted_alpha"]
    row["p_value"] = threshold
    sample = OrderSample(row["current_sample_n"], row["current_order_mean"], row["current_order_variance"])
    original_welch = evidence_checker.welch_from_samples

    def crossed_boundary(current: OrderSample, baseline: OrderSample):
        result = original_welch(current, baseline)
        return replace(result, p_value=nextafter(threshold, 0.0)) if current == sample else result

    monkeypatch.setattr(evidence_checker, "welch_from_samples", crossed_boundary)
    monkeypatch.setattr(replay_validation, "welch_from_samples", crossed_boundary)
    _, errors = evidence_checker.validate_diagnosis_report(report)
    assert errors and all(error.startswith("Welch p-value or significance does not reproduce") for error in errors)
    assert not replay_validation.validate_archived_report(report)


def test_headless_renders_playback_evidence_halt_and_evaluation(page: AppTest) -> None:
    assert not page.exception
    assert [tab.label for tab in page.tabs] == ["提问诊断", "S1–S7 离线回放", "Phase 3 留出评测总览"]
    assert any("Shapley" in item.value for item in page.markdown)
    assert any(item.label == "展开已验证 SQL 与执行轨迹" for item in page.expander)
    assert [item.key for item in page.text_input] == ["natural-question"]
    assert page.text_input(key="natural-question").type == "text_input"

    page.selectbox(key="replay-case").set_value("S7").run()
    assert not page.exception
    assert any("数据质检阻断" in item.value for item in page.warning)
    assert not any("Shapley" in item.value for item in page.markdown)
    assert page.metric[0].value == "0 / 0"


def test_outside_question_is_rejected_in_the_ui(page: AppTest) -> None:
    outcome = _ask(page, "帮我查下 2026-10-28 的 7 日留存率")
    assert outcome.route.intent == "out_of_scope"
    assert outcome.directory is None and outcome.api_requests == 0
    assert any("2026-09-01 至 2026-11-29" in item.value for item in page.info)
    assert any("范围门控 · 模型请求 0 次" == item.value for item in page.caption)


@pytest.mark.parametrize(("question", "metric", "day", "segment"), [
    ("10月28号转化率怎么跌了", "cvr", "2026-10-28", "east"),
    ("11月16号广告投产比怎么变低了", "paid_roas", "2026-11-16", "paid_search"),
    ("看看 2026-10-15 的 GMV", "gmv", "2026-10-15", None),
])
def test_no_key_visitor_gets_a_verifiable_answer(
    page: AppTest, question: str, metric: str, day: str, segment: str | None,
) -> None:
    outcome = _ask(page, question)
    assert (outcome.route.intent, outcome.route.metric, outcome.route.date) == ("diagnose", metric, day)
    assert outcome.api_requests == 0 and outcome.directory is not None
    replay = app.load_replay(outcome.directory)
    assert replay is not None and replay.report.validation_passed
    assert replay.trace.execution_engine == "offline" and replay.trace.llm_call_count == 0
    assert any("当前由离线确定性引擎响应" in item.value for item in page.caption)
    assert replay.report.status == "completed"
    if metric == "paid_roas":
        cost = next(item for item in replay.report.evidence_list if item.tool_name == "paid_roas_decomposition")
        assert cost.summary_metrics["driver_channel"] == segment
        assert cost.summary_metrics["dominant_factor"] == "ad_spend"
        assert any("付费 ROAS 描述性拆解" in item.value for item in page.markdown)
    elif segment:
        assert replay.report.top_contributors[0].segment == segment
    else:
        assert replay.trace.detector_status == "normal"
        assert any("目标日无明显异常" in item.value for item in page.info)


def test_example_updates_question_and_halts_dq_without_a_model(page: AppTest) -> None:
    _button(page, "重复订单质检").click().run(timeout=25)
    assert not page.exception
    assert "11月23日" in page.text_input(key="natural-question").value
    outcome = page.session_state["demo-question-result"]
    replay = app.load_replay(outcome.directory)
    assert replay is not None and replay.report.status == "halted_dq_issue"
    assert replay.report.validation_passed and replay.trace.llm_call_count == 0


def test_advanced_form_keeps_automatic_entry_alongside_same_day_playback(page: AppTest) -> None:
    page.radio[0].set_value("自动告警")
    _button(page, "按所选范围诊断").click().run(timeout=25)
    assert not page.exception and not page.error
    replay = app.load_replay(page.session_state["demo-question-result"].directory)
    assert replay is not None and replay.report.validation_passed
    assert replay.trace.trigger_source == "auto_monitor" and replay.trace.detector_status == "alert"


def test_page_error_does_not_echo_credentials(page: AppTest, monkeypatch: pytest.MonkeyPatch) -> None:
    credential = "demo-credential-which-must-stay-private"

    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError(f"OPENAI_API_KEY={credential}")

    monkeypatch.setattr(cloud_runtime.DemoRun, "diagnose", unavailable)
    page.text_input(key="natural-question").set_value("2026-10-28 转化率怎么跌了")
    _button(page, "开始诊断").click().run(timeout=25)
    assert not page.exception
    assert [error.value for error in page.error] == ["本次诊断暂时无法完成。请稍后重试。"]
    assert credential not in str(page) and "OPENAI_API_KEY" not in str(page)
