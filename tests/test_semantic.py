"""Check registry-backed semantic context and its documented table boundary."""

import duckdb
import pytest
import yaml

from data.generate_data import METRIC_REGISTRY, SCHEMA_SQL
from src.semantic.retriever import DIAGNOSTIC_TABLES, SemanticRetriever


def test_paid_roas_links_the_registry_and_preaggregated_join() -> None:
    registry = yaml.safe_load(METRIC_REGISTRY.read_text(encoding="utf-8"))
    retrieved = SemanticRetriever().retrieve(metric_name="Paid ROAS")

    assert retrieved["metrics"] == {"paid_roas": registry["metrics"]["paid_roas"]}
    assert retrieved["filters"] == registry["filters"]
    assert set(retrieved["aggregates"]) == {"paid_valid_gmv", "ad_spend"}
    join = next(rule for rule in retrieved["joins"] if rule["name"] == "paid_roas_preaggregate")
    assert join["keys"] == ["date", "channel_id", "region_id"]
    assert set(join["tables"]) == {"fact_orders", "fact_ad_spend", "dim_channel"}
    assert "retain spend with zero valid revenue" in join["strategy"]


def test_retrieves_multiple_metrics_from_a_bilingual_question() -> None:
    retriever = SemanticRetriever()
    question = "看 Day 50 的转化率、客单价和 session volume"
    first = retriever.retrieve(question)
    assert set(first["metrics"]) == {"traffic", "cvr", "aov"}
    assert "fact_orders" in first["tables"]
    assert "fact_ad_spend" not in first["tables"]
    assert any(rule["name"] == "traffic_and_valid_orders" for rule in first["joins"])

    first["tables"]["fact_orders"]["fields"].clear()
    assert "order_id" in retriever.retrieve(question)["tables"]["fact_orders"]["fields"]


def test_schema_covers_the_real_whitelisted_columns() -> None:
    expected = {
        "fact_orders", "fact_traffic", "fact_ad_spend", "dim_channel", "dim_region",
        "dim_product", "metric_definitions",
    }
    context = SemanticRetriever().retrieve(" ".join(sorted(expected | {"data_refresh_log"})))
    assert set(context["tables"]) == DIAGNOSTIC_TABLES == expected

    with duckdb.connect() as conn:
        conn.execute(SCHEMA_SQL)
        columns = conn.execute(
            "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'main'"
        ).fetchall()
    for table, info in context["tables"].items():
        assert set(info["fields"]) == {column for name, column in columns if name == table}


def test_unmatched_queries_and_invalid_metric_names_are_distinct() -> None:
    retriever = SemanticRetriever()
    assert retriever.retrieve("travel advisor")["metrics"] == {}
    assert retriever.retrieve("data_refresh_log")["tables"] == {}
    with pytest.raises(ValueError, match="Unknown metric"):
        retriever.retrieve(metric_name="profit")
    with pytest.raises(ValueError, match="nonempty"):
        retriever.retrieve(" ")
