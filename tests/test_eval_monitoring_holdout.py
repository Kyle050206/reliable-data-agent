"""Test Baseline v1 evaluation on the development seed and preregistration checks."""

from __future__ import annotations

import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from eval import replay_support
from eval.run_monitoring_holdout import run_monitoring


@pytest.mark.parametrize("state", ("untracked", "modified", "unpushed", "pushed"))
def test_preregistration_requires_the_committed_protocol_on_origin_main(
    state: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = "2" * 40
    committed = "2026-12-10T12:00:00+08:00"

    def fake_git(*args: str) -> CompletedProcess[str]:
        command = args[0]
        failure = ((state == "untracked" and command == "ls-files")
                   or (state == "modified" and command == "diff")
                   or (state == "unpushed" and command == "merge-base"))
        if command == "merge-base":
            assert args[1:] == ("--is-ancestor", revision, "origin/main")
        return CompletedProcess(list(args), int(failure), f"{revision}\n{committed}\n" if command == "log" else "")

    monkeypatch.setattr(replay_support, "_git", fake_git)
    if state == "pushed":
        result = replay_support.protocol_revision(held_out=True)
        assert result["commit"] == revision and result["committed_at"] == committed
    else:
        with pytest.raises(ValueError, match="Commit and push"):
            replay_support.protocol_revision(held_out=True)


def test_development_monitor_reports_controls_and_both_replays(tmp_path: Path) -> None:
    output = tmp_path / "monitoring"
    report = run_monitoring(output, seeds=[42], split="development")
    assert report["data_split"] == "development" and report["api_requests"] == 0
    assert report == json.loads((output / "monitoring_holdout_report.json").read_text(encoding="utf-8"))
    clean = report["summary"]["clean_false_positives"]
    assert clean["candidate_days"] == clean["any_metric"]["denominator"] == 48
    assert {name: values["count"] for name, values in clean["metrics"].items()} == {
        "gmv": 7, "traffic": 0, "cvr": 8, "aov": 0, "paid_roas": 4,
    }
    assert clean["any_metric"]["count"] == 15

    for mode in ("continuous", "isolated"):
        view = report["summary"]["replays"][mode]
        assert set(view["scenario_detection"]) == {"S1", "S2", "S3", "S4", "S5"}
        assert view["scenario_detection"]["S4"]["detected_by_any_expected_metric"] is None
        assert view["scenario_detection"]["S2"]["metrics"]["cvr"]["downward"]["denominator"] == 1
        assert view["dq_halts"]["S6"]["count"] == view["dq_halts"]["S7"]["count"] == 1
        assert view["checks"]["all_dq_events_halted"]
        assert view["sunday_control"]["any_metric"]["denominator"] == 1

    markdown = (output / "monitoring_holdout_report.md").read_text(encoding="utf-8")
    assert "开发验证" in markdown and "全场景连续" in markdown and "单场景隔离" in markdown
    assert "检出边界" in markdown and "模型调用 0 次" in markdown
