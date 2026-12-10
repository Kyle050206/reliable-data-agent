"""Exercise paired ablation scoring without a model key or network."""

from contextlib import closing
from datetime import date
from io import BytesIO
import json
from pathlib import Path
from urllib.request import OpenerDirector, Request

import duckdb
import pytest
from pydantic import ValidationError

from eval import run_ablations as ablations
from eval.run_ablations import (
    Case, QueryProposal, RunProgress, _correct_query, _retry_summary, _semantic_challenges, repeated_queries, run_ablations,
)
from src.contracts.schemas import ToolEvidence
from src.tools.sql_executor import SafeSQLExecutor


def test_duplicate_query_keys_include_ordered_bindings_and_executed_sql(tmp_path: Path) -> None:
    database = tmp_path / "duplicates.duckdb"
    with closing(duckdb.connect(str(database))) as conn:
        conn.execute("CREATE TABLE fact_traffic(sessions INTEGER)")
        conn.execute("INSERT INTO fact_traffic VALUES (3), (5)")
    executor = SafeSQLExecutor(database)
    first = "SELECT sessions FROM fact_traffic WHERE sessions > ? AND sessions < ?"
    distinct = "SELECT sessions + 1 FROM fact_traffic WHERE sessions > ? AND sessions < ?"
    evidence = [
        executor.execute(first, bindings=[1, 8], evidence_id="first"),
        executor.execute(first, bindings=[8, 1], evidence_id="reversed"),
        executor.execute(distinct, bindings=[1, 8], evidence_id="different-query"),
        executor.execute(first, bindings=[1, 8], evidence_id="repeat"),
    ]
    invalid = evidence[0].model_dump()
    invalid.update(evidence_id="rejected", execution_status="error", error_message="Rejected.", summary_metrics={
        "error_code": "sql_rejected",
    })
    groups = repeated_queries([*evidence, ToolEvidence.model_validate(invalid)])
    assert len(groups) == 1
    assert (groups[0]["evidence_ids"], groups[0]["bindings"], groups[0]["duplicates"]) == (["first", "repeat"], [1, 8], 1)


@pytest.mark.parametrize("error_code", ("sql_rejected", "sql_timeout", "proposal_error", "api_transport_error", None))
def test_correction_excludes_non_duckdb_errors_and_reports_missing_opportunity(error_code: str | None) -> None:
    first = {"error_code": error_code, "executed": error_code is None, "correct": error_code is None}

    def unexpected_request(_: dict) -> dict:
        pytest.fail("The correction arm tried to repair an ineligible first result.")

    chain = _correct_query(first, unexpected_request, max_retries=2)
    assert chain == [first]
    summary = _retry_summary([chain])
    assert summary["first_duckdb_errors"] == summary["extra"]["requests"] == 0
    assert summary["recovery_rate"] is None


def test_correction_uses_shared_first_attempt_and_never_exceeds_two_retries() -> None:
    first = {"error_code": "sql_execution_error", "sql": "initial"}
    previous_queries: list[str] = []

    def fail_again(previous: dict) -> dict:
        previous_queries.append(previous["sql"])
        return {"error_code": "sql_execution_error", "sql": f"retry-{len(previous_queries)}"}

    no_repair = _correct_query(first, fail_again, max_retries=0)
    repair = _correct_query(first, fail_again, max_retries=2)
    assert no_repair[0] is repair[0] is first
    assert previous_queries == ["initial", "retry-1"]
    assert len(repair) == 3


def test_business_probes_distinguish_refund_and_test_filters(tmp_path: Path) -> None:
    database = tmp_path / "filters.duckdb"
    with closing(duckdb.connect(str(database))) as conn:
        conn.execute("CREATE TABLE dim_channel(channel_id VARCHAR, channel_type VARCHAR)")
        conn.execute("INSERT INTO dim_channel VALUES ('search', 'paid')")
        conn.execute("""
            CREATE TABLE fact_orders(
                order_id VARCHAR, channel_id VARCHAR, order_date DATE, paid_date DATE,
                order_status VARCHAR, is_test_account BOOLEAN, order_amount INTEGER
            )
        """)
        conn.execute("""
            INSERT INTO fact_orders VALUES
            ('a', 'search', '2026-10-20', '2026-10-20', 'paid', false, 100),
            ('b', 'search', '2026-10-20', NULL, 'cancelled', false, 60),
            ('c', 'search', '2026-10-20', NULL, 'refunded', false, 20)
        """)
    case = Case("fixture", "gmv", date(2026, 10, 20), database, {})
    assert _semantic_challenges([case]) == {"fixture": 100.0}

    executor = SafeSQLExecutor(database)
    for predicate, expected in (("is_test_account = false", 160), ("order_status = 'paid'", 120)):
        evidence = executor.execute(
            f"SELECT SUM(order_amount) AS metric_value FROM fact_orders WHERE paid_date IS NOT NULL AND {predicate}"
        )
        assert evidence.execution_status == "success"
        assert int(evidence.preview_rows[0]["metric_value"]) == expected


def test_development_dry_run_records_all_groups_and_no_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_network(*_: object, **__: object) -> None:
        pytest.fail("The dry run attempted a real model HTTP request.")

    monkeypatch.setattr(OpenerDirector, "open", unexpected_network)
    output = tmp_path / "run"
    results = run_ablations(output, seeds=(42,), dry_run=True)
    assert results == json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert "离线模拟，API 支出为零" in (output / "report.md").read_text(encoding="utf-8")
    assert results["seeds"] == [42] and results["api_requests"] == results["api_usd_estimate"] == 0
    schedule = results["summary"]["exp1_scheduling"]
    assert schedule["fixed"]["completed"] == schedule["dynamic"]["completed"] == 7
    assert schedule["fixed"]["mechanism_hits"] == schedule["dynamic"]["mechanism_hits"] == 7
    assert schedule["fixed"]["duplicate_queries"] == 0 and schedule["dynamic"]["duplicate_queries"] == 1

    seed_run, = results["runs"]
    s5 = seed_run["scheduling"]["dynamic"][4]
    assert s5["case"] == "S5" and s5["duplicate_query_groups"][0]["bindings"][0] == "paid_feed"
    assert all(row["step_count"] <= 6 for rows in seed_run["scheduling"].values() for row in rows)
    ddl_only = seed_run["semantics"]["ddl_only"]
    assert all(ddl_only[index]["executed"] and not ddl_only[index]["correct"] for index in (0, 3, 4))
    assert results["summary"]["exp2_semantics"]["production_reference"]["metric_accurate"] == 5

    first_semantic = seed_run["semantics"]["semantic_context"][0]
    first, corrected = seed_run["sql_repair"][0]["attempts"]
    assert first["sql"] == first_semantic["sql"] and first["error_code"] == "sql_execution_error"
    assert corrected["executed"] and corrected["correct"]
    repair = results["summary"]["exp3_sql_repair"]
    assert repair["no_repair"]["first_duckdb_errors"] == repair["up_to_two_repairs"]["first_duckdb_errors"] == 1
    assert repair["no_repair"]["recovered"] == 0 and repair["up_to_two_repairs"]["recovered"] == 1
    extra = repair["up_to_two_repairs"]["extra"]
    assert extra["requests"] == 1 and extra["tokens"]["total_tokens"] == 120
    assert results["usage"]["requests"] == schedule["fixed"]["requests"] + schedule["dynamic"]["requests"] + 11
    assert results["held_out_budget"]["request_ceiling"]["requests"] == 180



@pytest.mark.parametrize("wrapper", ("field_fence", "json_fence", "sql_fence", "plain"))
def test_sql_proposal_normalizes_wrappers_and_a_terminal_semicolon(wrapper: str) -> None:
    query = "SELECT SUM(sessions) AS metric_value FROM fact_traffic"
    data = {
        "field_fence": json.dumps({"sql": f"  ```sql\n{query};\n``` \n"}),
        "json_fence": f" ```json\n{json.dumps({'sql': query + ';'})}\n```  ",
        "sql_fence": f"  ```SQL\r\n{query};\r\n```  ",
        "plain": f"\n {query}; \t",
    }[wrapper]
    assert QueryProposal.model_validate_json(data).sql == query


def test_sql_proposal_does_not_extract_a_statement_from_ambiguous_text(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        QueryProposal.model_validate_json("Explanation:\n```sql\nSELECT 1\n```")
    with pytest.raises(ValidationError):
        QueryProposal.model_validate_json(json.dumps({"sql": "SELECT 1", "commentary": "extra"}))
    proposal = QueryProposal.model_validate_json("```sql\nSELECT 1; SELECT 2;\n```")
    guard = SafeSQLExecutor(tmp_path / "unused.duckdb").execute(proposal.sql)
    assert guard.summary_metrics["error_code"] == "sql_rejected" and not (tmp_path / "unused.duckdb").exists()


def test_parallel_process_cannot_take_the_same_batch_lock(tmp_path: Path) -> None:
    output = tmp_path / "run"
    with ablations._exclusive_run(output):
        with pytest.raises(ValueError, match="Could not lock"):
            with ablations._exclusive_run(output):
                pytest.fail("Two runners held the same batch lock.")


def test_progress_resumes_finished_failures_and_validates_configuration(tmp_path: Path) -> None:
    output = tmp_path / "resume"
    config = {"replay": "continuous", "seeds": [42]}
    progress = RunProgress(output, config, resume=False)
    outcome = {"error_code": "api_transport_error"}
    progress.record(42, "S1", "ddl-only", lambda: outcome)

    def interrupted() -> dict:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        progress.record(42, "S1", "with-semantics", interrupted)

    resumed = RunProgress(output, config, resume=True)
    assert resumed.manifest["run_id"] == progress.manifest["run_id"]
    assert resumed.record(42, "S1", "ddl-only", interrupted) == outcome
    assert resumed.record(42, "S1", "with-semantics", lambda: {"correct": True}) == {"correct": True}
    with pytest.raises(ValueError, match="same evaluation code"):
        RunProgress(output, {**config, "replay": "isolated"}, resume=True)


def test_sql_smoke_continues_after_network_failures_and_archives_only_safe_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, bool]] = []

    def flaky_endpoint(request: Request, **_: object) -> BytesIO:
        payload = json.loads(json.loads(request.data)["messages"][-1]["content"])
        seen.append((payload["metric"], "semantic_context" in payload))
        if len(seen) == 1:
            raise TimeoutError("private endpoint context")
        if len(seen) == 2:
            raise ConnectionResetError("private endpoint context")
        query = (
            "```sql\nSELECT SUM(ad_spend) AS metric_value FROM fact_ad_spend "
            "WHERE date = DATE '2026-11-16';\n```"
        )
        return BytesIO(json.dumps({
            "choices": [{"message": {"content": query}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }).encode())

    monkeypatch.setattr(ablations, "_fake_openai", flaky_endpoint)
    reports = tmp_path / "eval" / "reports"
    monkeypatch.setattr(ablations, "PUBLIC_REPORTS", reports)
    output = tmp_path / "private"
    archive = reports / "smoke"
    result = run_ablations(output, seeds=(42,), dry_run=True, sql_smoke=True, publish_dir=archive)
    assert seen == [("gmv", False), ("gmv", True), ("paid_roas", False), ("paid_roas", True)]
    assert result["usage"]["transport_failures"] == 2
    assert not result["summary"]["exp1_scheduling"]
    sql = result["summary"]["exp3_sql_repair"]["up_to_two_repairs"]
    assert sql["first_transport_errors"] == sql["sql_succeeded"] == 1
    assert sql["first_duckdb_errors"] == sql["extra"]["requests"] == 0 and sql["recovery_rate"] is None
    assert (output / "checkpoints" / "42-S1-ddl-only.json").is_file()
    public = (archive / "results.json").read_text(encoding="utf-8")
    assert '"sql":' not in public and '"error":' not in public and "private endpoint context" not in public
    assert "api_transport_error" in public and (archive / "report.md").is_file()
    assert run_ablations(output, seeds=(42,), dry_run=True, sql_smoke=True, resume=True, publish_dir=archive) == result
    assert len(seen) == 4
