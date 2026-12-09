"""Deterministic GMV attribution, dimension rankings and statistical comparisons."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from itertools import permutations
from math import fsum, isfinite, prod, sqrt
from statistics import mean, variance
from typing import Any, Literal, Sequence

import duckdb
from scipy.stats import fisher_exact, norm, t

from src.contracts.schemas import (
    Contributor,
    EvidenceRecord,
    MetricDecomposition,
    MetricName,
    TestMethod,
    ToolEvidence,
)
from src.monitoring.anomaly_detector import LOOKBACK_WEEKS, MIN_CLEAN_HISTORY
from src.monitoring.dq_checks import (
    DatabaseSource,
    _calendar_date,
    _load_metric_registry,
    _local_cutoff,
    _read_connection,
    is_date_dq_clean,
    run_dq_gate,
)

Dimension = Literal["channel_id", "region_id", "category"]
MetricTotal = int | Decimal
CLOSURE_TOLERANCE = 1e-6
ALPHA = 0.05
MIN_EXACT_OR_WELCH_SAMPLE = 20


class AttributionUnavailable(ValueError):
    """The observed evidence is insufficient for this calculation."""


@dataclass(frozen=True)
class AttributionBaseline:
    target_date: date
    history_dates: tuple[date, ...]
    traffic: float
    valid_orders: float
    gmv: float

    @property
    def cvr(self) -> float:
        return self.valid_orders / self.traffic

    @property
    def aov(self) -> float:
        return self.gmv / self.valid_orders


@dataclass(frozen=True)
class SignificanceResult:
    test_method: TestMethod
    p_value: float | None
    current_n: int
    baseline_n: int
    expected_counts: tuple[float, ...] = ()

    @property
    def is_significant(self) -> bool:
        return self.p_value is not None and self.p_value < ALPHA


@dataclass(frozen=True)
class _Comparison:
    target: date
    history: tuple[date, ...]
    as_of: datetime

    @property
    def dates(self) -> tuple[date, ...]:
        return (self.target, *self.history)

    def evidence_window(self) -> EvidenceRecord:
        return {
            "target_date": self.target.isoformat(),
            "baseline_dates": [day.isoformat() for day in self.history],
            "as_of": self.as_of.isoformat(),
        }


def _counts(sample: Sequence[float]) -> tuple[int, int]:
    if len(sample) != 2 or any(not isfinite(value) or int(value) != value for value in sample):
        raise ValueError("A proportion sample requires integer successes and trials.")
    successes, trials = (int(value) for value in sample)
    if not 0 <= successes <= trials:
        raise ValueError("Successes must be between zero and the number of trials.")
    return successes, trials


def run_significance_test(
    kind: Literal["proportion", "welch"],
    current: Sequence[float],
    baseline: Sequence[float],
) -> SignificanceResult:
    """Compare (successes, trials) or two independent samples of order amounts."""
    if kind == "proportion":
        x1, n1 = _counts(current)
        x0, n0 = _counts(baseline)
        if n1 == 0 or n0 == 0:
            return SignificanceResult("insufficient_sample", None, n1, n0)
        pooled = (x1 + x0) / (n1 + n0)
        expected = (n1 * pooled, n1 * (1 - pooled), n0 * pooled, n0 * (1 - pooled))
        if min(expected) >= 5:
            standard_error = sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
            score = (x1 / n1 - x0 / n0) / standard_error
            return SignificanceResult("two_proportion_z", float(2 * norm.sf(abs(score))), n1, n0, expected)
        if min(n1, n0) >= MIN_EXACT_OR_WELCH_SAMPLE:
            test = fisher_exact([[x1, n1 - x1], [x0, n0 - x0]], alternative="two-sided")
            return SignificanceResult("fisher_exact", float(test.pvalue), n1, n0, expected)
        return SignificanceResult("insufficient_sample", None, n1, n0, expected)

    if kind != "welch":
        raise ValueError("The test kind must be proportion or welch.")
    n1, n0 = len(current), len(baseline)
    if min(n1, n0) < MIN_EXACT_OR_WELCH_SAMPLE:
        return SignificanceResult("insufficient_sample", None, n1, n0)
    if any(not isfinite(value) for sample in (current, baseline) for value in sample):
        raise ValueError("Welch samples must contain finite order amounts.")
    variance1, variance0 = variance(current) / n1, variance(baseline) / n0
    variance_sum = variance1 + variance0
    if variance_sum == 0:
        return SignificanceResult("insufficient_sample", None, n1, n0)
    degrees = variance_sum**2 / (variance1**2 / (n1 - 1) + variance0**2 / (n0 - 1))
    score = (mean(current) - mean(baseline)) / sqrt(variance_sum)
    return SignificanceResult("welch_t", float(2 * t.sf(abs(score), degrees)), n1, n0)


def _comparison(
    db: duckdb.DuckDBPyConnection, target: date, as_of: datetime | None
) -> _Comparison:
    cutoff = _local_cutoff(target, as_of)
    gate = run_dq_gate(db, target, as_of=cutoff)
    if not gate["dq_passed"]:
        raise AttributionUnavailable(gate["reason_summary"])
    candidates = (target - timedelta(weeks=weeks) for weeks in range(1, LOOKBACK_WEEKS + 1))
    history = tuple(day for day in candidates if is_date_dq_clean(db, day.isoformat(), as_of=cutoff))
    if len(history) < MIN_CLEAN_HISTORY:
        raise AttributionUnavailable(f"Only {len(history)} eligible same-weekday dates are available.")
    return _Comparison(target, history, cutoff)


def _dates_cte(window: _Comparison) -> str:
    dates = ", ".join("(CAST(? AS DATE))" for _ in window.dates)
    return f"observation_dates(metric_date) AS (VALUES {dates})"


def _grouped_input(
    registry: dict[str, Any], name: str, dimensions: tuple[str, ...] = ()
) -> str:
    spec = registry["aggregates"][name]
    alias = spec["alias"]
    day = f"{alias}.{spec['date_column']}"
    columns = [f"{alias}.{dimension}" for dimension in dimensions]
    joins = list(spec.get("joins", ()))
    if "category" in dimensions and spec["source"] == "fact_orders":
        columns[dimensions.index("category")] = "product.category"
        joins.append(f"JOIN dim_product AS product ON {alias}.sku_id = product.sku_id")
    selection = ", ".join([f"{day} AS metric_date", *columns, f"{spec['expression_sql']} AS {name}"])
    predicates = [f"{day} IN (SELECT metric_date FROM observation_dates)"]
    predicates.extend(registry["filters"][key] for key in spec.get("filters", ()))
    return (
        f"SELECT {selection} FROM {spec['source']} AS {alias} {' '.join(joins)}"
        f" WHERE {' AND '.join(predicates)} GROUP BY {', '.join([day, *columns])}"
    )


def _totals_query(registry: dict[str, Any], window: _Comparison) -> str:
    traffic = _grouped_input(registry, "sessions")
    orders = _grouped_input(registry, "valid_orders")
    gmv = _grouped_input(registry, "valid_gmv")
    return f"""
        WITH {_dates_cte(window)}, traffic AS ({traffic}), orders AS ({orders}), revenue AS ({gmv})
        SELECT metric_date, COALESCE(traffic.sessions, 0), COALESCE(orders.valid_orders, 0),
               COALESCE(revenue.valid_gmv, 0)
        FROM observation_dates
        LEFT JOIN traffic USING (metric_date)
        LEFT JOIN orders USING (metric_date)
        LEFT JOIN revenue USING (metric_date)
        ORDER BY metric_date
    """.strip()


def _factors(traffic: float, orders: float, gmv: float) -> tuple[float, float, float]:
    if traffic <= 0 or orders <= 0:
        raise AttributionUnavailable("GMV decomposition requires positive sessions and valid orders.")
    return traffic, orders / traffic, gmv / orders


def _closed_baseline(
    window: _Comparison, observations: dict[date, tuple[float, float, float]]
) -> AttributionBaseline:
    traffic, orders, gmv = (
        mean(values) for values in zip(*(observations[day] for day in window.history))
    )
    _factors(traffic, orders, gmv)
    return AttributionBaseline(window.target, window.history, traffic, orders, gmv)


def _read_totals(
    db: duckdb.DuckDBPyConnection, query: str, window: _Comparison
) -> dict[date, tuple[float, float, float]]:
    return {
        day: (float(sessions), float(orders), float(gmv))
        for day, sessions, orders, gmv in db.execute(query, list(window.dates)).fetchall()
    }


def compute_closed_attribution_baseline(
    db_path_or_conn: DatabaseSource, target_date: date | str, *, as_of: datetime | None = None
) -> AttributionBaseline:
    """Pool the prior eligible weekdays before deriving conversion and order value."""
    day = _calendar_date(target_date)
    registry = _load_metric_registry()
    with _read_connection(db_path_or_conn) as db:
        window = _comparison(db, day, as_of)
        observations = _read_totals(db, _totals_query(registry, window), window)
    return _closed_baseline(window, observations)


def _shapley(
    baseline: tuple[float, float, float], current: tuple[float, float, float]
) -> tuple[float, ...]:
    effects: list[list[float]] = [[], [], []]
    for ordering in permutations(range(3)):
        factors = list(baseline)
        for index in ordering:
            previous = prod(factors)
            factors[index] = current[index]
            effects[index].append(prod(factors) - previous)
    return tuple(fsum(marginals) / 6 for marginals in effects)


def _insufficient(
    tool: str, evidence_id: str, step_id: int, day: date, unit: str, error: AttributionUnavailable
) -> ToolEvidence:
    return ToolEvidence(
        tool_name=tool,
        evidence_id=evidence_id,
        step_id=step_id,
        parameters={},
        filters_applied={},
        comparison_window={"target_date": day.isoformat()},
        unit=unit,
        summary_metrics={"error_code": "insufficient_evidence"},
        execution_status="error",
        error_message=str(error),
    )


def decompose_gmv_shapley(
    db_path_or_conn: DatabaseSource, target_date: date | str, *,
    as_of: datetime | None = None, step_id: int = 0,
) -> tuple[MetricDecomposition | None, ToolEvidence]:
    """Attribute the GMV change in CNY across traffic, conversion and order value."""
    day = _calendar_date(target_date)
    registry = _load_metric_registry()
    reference = f"shapley-{step_id}-{day.isoformat()}"
    unit = registry["metrics"]["gmv"]["unit"]
    try:
        with _read_connection(db_path_or_conn) as db:
            window = _comparison(db, day, as_of)
            query = _totals_query(registry, window)
            observations = _read_totals(db, query, window)
        baseline = _closed_baseline(window, observations)
        traffic, orders, gmv = observations[day]
        current = _factors(traffic, orders, gmv)
        effects = _shapley((baseline.traffic, baseline.cvr, baseline.aov), current)
        delta = gmv - baseline.gmv
        closure = abs(fsum(effects) - delta)
        if closure >= CLOSURE_TOLERANCE:
            raise AttributionUnavailable(f"Shapley effects do not close to the GMV change ({closure:g} residual).")
    except AttributionUnavailable as error:
        return None, _insufficient("gmv_shapley", reference, step_id, day, unit, error)

    result = MetricDecomposition(
        traffic_effect=effects[0],
        cvr_effect=effects[1],
        aov_effect=effects[2],
        current_gmv=gmv,
        baseline_gmv=baseline.gmv,
        total_delta=delta,
        evidence_id=reference,
    )
    evidence = ToolEvidence(
        evidence_id=reference,
        step_id=step_id,
        tool_name="gmv_shapley",
        parameters={"bindings": [item.isoformat() for item in window.dates]},
        sql_query=query,
        filters_applied={"valid_order": registry["filters"]["valid_order"]},
        comparison_window=window.evidence_window(),
        unit=unit,
        summary_metrics={
            "baseline_traffic": baseline.traffic,
            "baseline_orders": baseline.valid_orders,
            "baseline_cvr": baseline.cvr,
            "baseline_aov": baseline.aov,
            "baseline_gmv": baseline.gmv,
            "current_traffic": traffic,
            "current_orders": orders,
            "current_cvr": current[1],
            "current_aov": current[2],
            "current_gmv": gmv,
            "traffic_effect": effects[0],
            "cvr_effect": effects[1],
            "aov_effect": effects[2],
            "total_delta": delta,
            "closure_error": closure,
        },
        execution_status="success",
    )
    return result, evidence


def _dimension_query(
    registry: dict[str, Any], metric: MetricName, dimension: Dimension,
    window: _Comparison, traffic_share: bool,
) -> str:
    inputs = registry["metrics"][metric]["inputs"]
    fields = (dimension,)
    if metric == "paid_roas":
        fields = ("channel_id", "region_id")
    numerator = _grouped_input(registry, inputs[0], fields)
    ctes = f"WITH {_dates_cte(window)}, numerator AS ({numerator})"
    if len(inputs) == 1 and not (metric == "gmv" and traffic_share):
        return f"""
            {ctes}
            SELECT metric_date, {dimension}, {inputs[0]}, 0, 0 FROM numerator
        """.strip()

    denominator_name = inputs[1] if len(inputs) == 2 else "sessions"
    denominator = _grouped_input(registry, denominator_name, fields)
    ctes += f", denominator AS ({denominator})"
    numerator_value = f"numerator.{inputs[0]}"
    denominator_value = f"denominator.{denominator_name}"
    if metric == "paid_roas":
        # The paid cells are aligned before either the requested dimension or period is rolled up.
        return f"""
            {ctes}
            SELECT metric_date, {dimension}, COALESCE(SUM({numerator_value}), 0),
                   COALESCE(SUM({denominator_value}), 0),
                   COUNT(*) FILTER (WHERE denominator.metric_date IS NULL)
            FROM denominator FULL JOIN numerator USING (metric_date, channel_id, region_id)
            GROUP BY metric_date, {dimension}
        """.strip()
    return f"""
        {ctes}
        SELECT metric_date, {dimension}, COALESCE({numerator_value}, 0),
               COALESCE({denominator_value}, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, {dimension})
    """.strip()


def _rank_segments(
    rows: Sequence[tuple[Any, ...]], window: _Comparison, dimension: Dimension,
    metric: MetricName, traffic_share: bool, reference: str,
) -> tuple[list[Contributor], list[EvidenceRecord], float, int]:
    baseline_totals: dict[str, tuple[MetricTotal, MetricTotal]] = defaultdict(lambda: (0, 0))
    current: dict[str, tuple[MetricTotal, MetricTotal]] = {}
    for day, segment, numerator, denominator, missing_spend in rows:
        if missing_spend:
            raise AttributionUnavailable("Paid ROAS has valid revenue cells without a spend observation.")
        if day == window.target:
            current[segment] = (numerator, denominator)
        else:
            prev_numerator, prev_denominator = baseline_totals[segment]
            baseline_totals[segment] = (prev_numerator + numerator, prev_denominator + denominator)

    segments = sorted(current.keys() | baseline_totals.keys())
    if not segments:
        raise AttributionUnavailable(f"No observed segments for {dimension}.")
    additive = metric in ("gmv", "traffic")
    base_scale = len(window.history) if additive else sum(row[1] for row in baseline_totals.values())
    current_scale = 1 if additive else sum(row[1] for row in current.values())
    if base_scale <= 0 or current_scale <= 0:
        raise AttributionUnavailable(f"{metric} has a zero period denominator.")

    unit_scale = 100 if metric == "cvr" else 1
    # Keep exact totals until division so equal rates or totals yield a zero net change.
    denominator_product = base_scale * current_scale
    net_numerator = (
        sum(row[0] for row in current.values()) * base_scale
        - sum(row[0] for row in baseline_totals.values()) * current_scale
    )
    net_delta = float(net_numerator / denominator_product) * unit_scale
    deltas = {}
    for segment in segments:
        observed_num = current.get(segment, (0, 0))[0]
        baseline_num = baseline_totals.get(segment, (0, 0))[0]
        difference = observed_num * base_scale - baseline_num * current_scale
        deltas[segment] = float(difference / denominator_product) * unit_scale
    direction = 1 if net_delta > 0 else -1
    ranked = sorted(segments, key=lambda segment: (
        -(direction * deltas[segment] if net_delta else abs(deltas[segment])), segment
    ))

    planned_tests = len(segments) if metric == "cvr" or traffic_share else 0
    if traffic_share:
        traffic_index = 1 if metric == "gmv" else 0
        observed_total = sum(int(row[traffic_index]) for row in current.values())
        reference_total = sum(int(row[traffic_index]) for row in baseline_totals.values())
    contributors: list[Contributor] = []
    previews: list[EvidenceRecord] = []
    for segment in ranked:
        observed = current.get(segment, (0, 0))
        reference_values = baseline_totals.get(segment, (0, 0))
        test = None
        if metric == "cvr":
            test = run_significance_test(
                "proportion", (int(observed[0]), int(observed[1])),
                (int(reference_values[0]), int(reference_values[1])),
            )
        elif traffic_share:
            test = run_significance_test(
                "proportion", (int(observed[traffic_index]), observed_total),
                (int(reference_values[traffic_index]), reference_total),
            )
        p_value = test.p_value if test is not None else None
        contribution = Contributor(
            dimension=dimension,
            segment=segment,
            current_val=float(observed[0] / current_scale) * unit_scale,
            baseline_val=float(reference_values[0] / base_scale) * unit_scale,
            contribution_value=deltas[segment],
            contribution_pct=deltas[segment] / net_delta if net_delta else None,
            p_value=p_value,
            test_method=test.test_method if test is not None else "not_applicable",
            is_significant=p_value is not None and p_value < ALPHA / planned_tests,
            evidence_id=reference,
        )
        contributors.append(contribution)
        if len(previews) < 20:
            preview = contribution.model_dump(mode="json")
            if test is not None:
                preview.update(current_sample_n=test.current_n, baseline_sample_n=test.baseline_n)
            previews.append(preview)
    return contributors, previews, net_delta, planned_tests


def rank_dimension_contribution(
    db_path_or_conn: DatabaseSource, target_date: date | str, dimension: Dimension, *,
    metric_name: MetricName = "gmv", test_traffic_share: bool = False,
    as_of: datetime | None = None, step_id: int = 0,
) -> tuple[list[Contributor], ToolEvidence]:
    """Rank segment effects in the direction of the total metric change.

    For ratios the values are each segment's contribution to the overall ratio.
    An optional traffic-share test compares segment shares, separate from its GMV effect.
    """
    day = _calendar_date(target_date)
    registry = _load_metric_registry()
    metric = registry["metrics"].get(metric_name)
    if metric is None or dimension not in metric["dimensions"]:
        raise ValueError(f"Unsupported dimension {dimension} for {metric_name}.")
    if test_traffic_share and metric_name not in ("gmv", "traffic"):
        raise ValueError("Traffic-share testing is available for GMV or traffic rankings.")

    unit = "pct_points" if metric_name == "cvr" else metric["unit"]
    reference = f"rank-{metric_name}-{dimension}-{step_id}-{day.isoformat()}"
    try:
        with _read_connection(db_path_or_conn) as db:
            window = _comparison(db, day, as_of)
            query = _dimension_query(registry, metric_name, dimension, window, test_traffic_share)
            rows = db.execute(query, list(window.dates)).fetchall()
        contributors, previews, net_delta, planned_tests = _rank_segments(
            rows, window, dimension, metric_name, test_traffic_share, reference
        )
    except AttributionUnavailable as error:
        return [], _insufficient("dimension_contribution", reference, step_id, day, unit, error)

    predicates = {
        name: registry["filters"][name]
        for item in metric["inputs"]
        for name in registry["aggregates"][item].get("filters", ())
    }
    test_target = "traffic_share" if test_traffic_share else "cvr" if metric_name == "cvr" else None
    evidence = ToolEvidence(
        evidence_id=reference,
        step_id=step_id,
        tool_name="dimension_contribution",
        parameters={
            "bindings": [item.isoformat() for item in window.dates],
            "dimension": dimension,
            "metric": metric_name,
            "significance_target": test_target,
        },
        sql_query=query,
        filters_applied=predicates,
        comparison_window=window.evidence_window(),
        unit=unit,
        summary_metrics={
            "total_delta": net_delta,
            "segment_count": len(contributors),
            "significance_target": test_target,
            "planned_test_count": planned_tests,
            "tested_family_size": sum(item.p_value is not None for item in contributors),
            "multiple_testing_policy": "bonferroni" if planned_tests else None,
            "adjusted_alpha": ALPHA / planned_tests if planned_tests else None,
        },
        preview_rows=previews,
        execution_status="success",
    )
    return contributors, evidence
