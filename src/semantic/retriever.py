"""Deterministic metric, schema and join lookup for diagnosis prompts."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
from typing import Any

import yaml

from src.monitoring.dq_checks import METRICS_PATH

SCHEMA_DOCS_PATH = METRICS_PATH.with_name("schema_docs.yaml")
DIAGNOSTIC_TABLES = frozenset((
    "fact_orders",
    "fact_traffic",
    "fact_ad_spend",
    "dim_channel",
    "dim_region",
    "dim_product",
    "metric_definitions",
))


def _normalize(text: str) -> str:
    return re.sub(r"[\s_-]+", " ", text.casefold()).strip()


def _matches(text: str, term: str) -> bool:
    term = _normalize(term)
    if not term.isascii():
        return term in text
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


class SemanticRetriever:
    """Resolve explicit names or lexical matches against the project registry."""

    def __init__(
        self, *, metrics_path: Path = METRICS_PATH, schema_path: Path = SCHEMA_DOCS_PATH
    ) -> None:
        self._registry = yaml.safe_load(metrics_path.read_text(encoding="utf-8"))
        self._schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
        if set(self._schema["tables"]) != DIAGNOSTIC_TABLES:
            raise ValueError("Schema documentation must describe exactly the diagnostic allowlist.")
        if set(self._registry["metrics"]) != set(self._schema["metrics"]):
            raise ValueError("Semantic metric entries must match the metric registry.")

    def retrieve(
        self, query: str | None = None, *, metric_name: str | None = None
    ) -> dict[str, Any]:
        """Return matched metrics, executable inputs, schemas and applicable joins."""
        definitions = self._registry["metrics"]
        known_tables = self._schema["tables"]
        text = _normalize(query or "")
        if metric_name is not None:
            name = _normalize(metric_name).replace(" ", "_")
            if name not in definitions:
                raise ValueError(f"Unknown metric {metric_name}")
            names = [name]
        else:
            if not text:
                raise ValueError("Provide a metric name or a nonempty query.")
            names = [
                name
                for name, definition in definitions.items()
                if any(
                    _matches(text, term)
                    for term in (
                        name,
                        definition["display_name"],
                        *self._schema["metrics"][name]["terms"],
                    )
                )
            ]

        selected = {name: definitions[name] for name in names}
        table_names = {name for name in known_tables if text and _matches(text, name)}
        for name in names:
            table_names.update(self._schema["metrics"][name]["tables"])

        aggregates = self._registry["aggregates"]
        inputs = {item for metric in selected.values() for item in metric["inputs"]}
        input_definitions = {name: definition for name, definition in aggregates.items() if name in inputs}
        filter_names = {
            name for definition in input_definitions.values() for name in definition.get("filters", ())
        }
        return deepcopy({
            "metrics": selected,
            "aggregates": input_definitions,
            "filters": {
                name: predicate
                for name, predicate in self._registry["filters"].items()
                if name in filter_names
            },
            "tables": {
                name: table for name, table in known_tables.items() if name in table_names
            },
            "joins": [
                rule for rule in self._schema["joins"] if set(rule["tables"]) <= table_names
            ],
        })
