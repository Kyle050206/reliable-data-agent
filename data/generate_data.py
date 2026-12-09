"""Build paired DuckDB fixtures for DataPilot scenario replay."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Any, Iterable, Literal, NamedTuple, Sequence
from zoneinfo import ZoneInfo

import duckdb
import yaml

START_DATE = date(2026, 9, 1)
DAY_COUNT = 90
TRAFFIC_DROP_DATE = START_DATE + timedelta(days=49)
CONVERSION_DROP_DATE = START_DATE + timedelta(days=57)
STOCKOUT_DATE = START_DATE + timedelta(days=67)
TRAFFIC_MIX_DATE = START_DATE + timedelta(days=73)
CPC_SPIKE_DATE = START_DATE + timedelta(days=76)
ORDER_DELAY_DATE = START_DATE + timedelta(days=79)
DUPLICATE_ORDER_DATE = START_DATE + timedelta(days=83)
SUNDAY_CONTROL_DATE = START_DATE + timedelta(days=89)
DEVELOPMENT_SEED = 42
PAID_LANDING_RATE = 0.80
TRAFFIC_LEFT = 0.40
ORDERS_LOADED = 0.35
EAST_CHECKOUT_MULTIPLIER = 0.50
TRAFFIC_MIX_MULTIPLIERS = {"social_kol": 1.45, "paid_search": 0.75}
CPC_MULTIPLIER = Decimal("1.85")
DUPLICATE_GMV_FRACTION = Decimal("0.90")
TIME_ZONE = ZoneInfo("Asia/Kuala_Lumpur")
DEFAULT_OUTPUT = Path(".cache/datapilot/slice1")
SCENARIO_DATES = {
    "S1": TRAFFIC_DROP_DATE,
    "S2": CONVERSION_DROP_DATE,
    "S3": STOCKOUT_DATE,
    "S4": TRAFFIC_MIX_DATE,
    "S5": CPC_SPIKE_DATE,
    "S6": ORDER_DELAY_DATE,
    "S7": DUPLICATE_ORDER_DATE,
    "S8": SUNDAY_CONTROL_DATE,
}
SCENARIOS = tuple(SCENARIO_DATES)
SLICE1_SCENARIOS = ("S1", "S6")
SCENARIO_SETS = {"clean": (), "slice1": SLICE1_SCENARIOS, "full8": SCENARIOS}
DataSplit = Literal["development", "held_out"]
Dimension = Literal["channel_id", "region_id", "category"]
METRIC_REGISTRY = Path(__file__).resolve().parents[1] / "configs" / "metrics.yaml"
BASELINE_DB = "baseline.duckdb"
REPLAY_DB = "slice1.duckdb"
GROUND_TRUTH_PATH = Path("eval/ground_truth.json")


class Channel(NamedTuple):
    channel_id: str
    daily_volume: int
    conversion_rate: float
    cpc_cents: int = 0
    click_rate: float = 0.0


# For paid channels, daily_volume is clicks. For organic channels it is sessions.
CHANNELS = (
    Channel("paid_search", 2600, 0.040, 135, 0.055),
    Channel("paid_feed", 5900, 0.039, 92, 0.032),
    Channel("social_kol", 1900, 0.038, 113, 0.046),
    Channel("organic_search", 1450, 0.040),
    Channel("direct_repeat", 1000, 0.041),
)
REGIONS = (
    ("east", 1, 24),
    ("south", 1, 19),
    ("north", 1, 18),
    ("central", 2, 15),
    ("southwest", 2, 13),
    ("northwest", 3, 11),
)
# Category name, session weight, lowest unit price in CNY, increment per SKU.
CATEGORIES = (
    ("electronics", 22, 200, 20),
    ("apparel", 20, 55, 5),
    ("beauty", 18, 35, 4),
    ("home", 22, 70, 8),
    ("food", 18, 12, 2),
)
WEEKDAY_FACTORS = (1.02, 1.04, 1.00, 1.01, 1.07, 0.94, 0.91)


class Product(NamedTuple):
    sku_id: str
    category: str
    unit_price: Decimal
    margin_rate: Decimal


class AdSpend(NamedTuple):
    date: date
    channel_id: str
    region_id: str
    impressions: int
    clicks: int
    ad_spend: Decimal


class Traffic(NamedTuple):
    date: date
    channel_id: str
    region_id: str
    category: str
    sessions: int
    uv: int


class Order(NamedTuple):
    order_id: str
    order_date: date
    paid_date: date | None
    user_id: str
    is_new_user: bool
    channel_id: str
    region_id: str
    sku_id: str
    quantity: int
    order_amount: Decimal
    order_status: str
    is_test_account: bool


@dataclass(frozen=True)
class Day:
    date: date
    ad_spend: list[AdSpend]
    traffic: list[Traffic]
    orders: list[Order]
    expected_order_rows: int
    order_load_delayed: bool = False


SCHEMA_SQL = """
CREATE TABLE dim_channel (
    channel_id VARCHAR PRIMARY KEY, channel_name VARCHAR NOT NULL,
    channel_type VARCHAR NOT NULL
);
CREATE TABLE dim_region (
    region_id VARCHAR PRIMARY KEY, region_name VARCHAR NOT NULL, tier INTEGER NOT NULL
);
CREATE TABLE dim_product (
    sku_id VARCHAR PRIMARY KEY, category VARCHAR NOT NULL,
    unit_price DECIMAL(12, 2) NOT NULL, margin_rate DECIMAL(5, 2) NOT NULL
);
CREATE TABLE fact_ad_spend (
    date DATE, channel_id VARCHAR, region_id VARCHAR,
    impressions INTEGER NOT NULL, clicks INTEGER NOT NULL,
    ad_spend DECIMAL(14, 2) NOT NULL,
    PRIMARY KEY (date, channel_id, region_id)
);
CREATE TABLE fact_traffic (
    date DATE, channel_id VARCHAR, region_id VARCHAR, category VARCHAR,
    sessions INTEGER NOT NULL, uv INTEGER NOT NULL,
    PRIMARY KEY (date, channel_id, region_id, category)
);
CREATE TABLE fact_orders (
    order_id VARCHAR NOT NULL, order_date DATE NOT NULL, paid_date DATE,
    user_id VARCHAR NOT NULL, is_new_user BOOLEAN NOT NULL,
    channel_id VARCHAR NOT NULL, region_id VARCHAR NOT NULL, sku_id VARCHAR NOT NULL,
    quantity INTEGER NOT NULL, order_amount DECIMAL(14, 2) NOT NULL,
    order_status VARCHAR NOT NULL, is_test_account BOOLEAN NOT NULL
);
CREATE TABLE data_refresh_log (
    log_id INTEGER PRIMARY KEY, table_name VARCHAR NOT NULL, data_date DATE NOT NULL,
    refresh_timestamp TIMESTAMPTZ NOT NULL, row_count INTEGER NOT NULL,
    expected_min_rows INTEGER NOT NULL, status VARCHAR NOT NULL
);
CREATE TABLE metric_definitions (
    metric_name VARCHAR PRIMARY KEY, display_name VARCHAR NOT NULL,
    formula_sql VARCHAR NOT NULL, grain VARCHAR NOT NULL, description VARCHAR NOT NULL
);
"""


def _products() -> dict[str, list[Product]]:
    return {
        category: [
            Product(
                f"{category}-{index + 1:02d}",
                category,
                Decimal(initial_price + step * index),
                Decimal(25 + index % 5 * 5).scaleb(-2),
            )
            for index in range(12)
        ]
        for category, _, initial_price, step in CATEGORIES
    }


def _allocate_sessions(total: int) -> list[int]:
    weights = [weight for _, weight, _, _ in CATEGORIES]
    total_weight = sum(weights)
    shares = [divmod(total * weight, total_weight) for weight in weights]
    counts = [whole for whole, _ in shares]
    ranked = sorted(range(len(counts)), key=lambda index: shares[index][1], reverse=True)
    for index in ranked[: total - sum(counts)]:
        counts[index] += 1
    return counts


def _orders(
    seed: int,
    day: date,
    channel: Channel,
    region: str,
    category: str,
    sessions: int,
    products: list[Product],
) -> Iterable[Order]:
    # Replaying a shorter cell uses the same prefix of session outcomes.
    cell_key = f"{day.isoformat()}/{channel.channel_id}/{region}/{category}"
    rng = Random(f"{seed}/orders/{cell_key}")
    for session_number in range(1, sessions + 1):
        if rng.random() >= channel.conversion_rate:
            continue
        product = rng.choice(products)
        order_id = f"{cell_key}/{session_number}"
        is_new_user = rng.random() < (0.12 if channel.channel_id == "direct_repeat" else 0.67)
        user_id = (
            f"new/{order_id}" if is_new_user else f"returning/{region}/{rng.randrange(2500)}"
        )
        quantity = 2 if rng.random() < 0.14 else 1
        outcome = rng.random()
        if outcome < 0.035:
            status = "cancelled"
        elif outcome < 0.06:
            status = "refunded"
        else:
            status = "paid"
        yield Order(
            order_id,
            day,
            None if status == "cancelled" else day,
            user_id,
            is_new_user,
            channel.channel_id,
            region,
            product.sku_id,
            quantity,
            product.unit_price * quantity,
            status,
            rng.random() < 0.01,
        )


def _generate_day(
    seed: int, day: date, products: dict[str, list[Product]], *, reduce_paid_feed: bool = False,
    paid_click_multipliers: dict[str, float] | None = None,
) -> Day:
    growth = 1 + 0.0007 * (day - START_DATE).days
    weekday_factor = WEEKDAY_FACTORS[day.weekday()]
    ads: list[AdSpend] = []
    traffic: list[Traffic] = []
    orders: list[Order] = []
    for channel in CHANNELS:
        for region, _, region_share in REGIONS:
            rng = Random(f"{seed}/traffic/{day.isoformat()}/{channel.channel_id}/{region}")
            regional_volume = channel.daily_volume * region_share / 100
            volume = round(regional_volume * weekday_factor * growth * rng.uniform(0.97, 1.03))
            sessions = volume
            if channel.cpc_cents:
                cut = reduce_paid_feed and channel.channel_id == "paid_feed"
                multiplier = TRAFFIC_LEFT if cut else (paid_click_multipliers or {}).get(channel.channel_id, 1)
                clicks = round(volume * multiplier)
                cpc = channel.cpc_cents + rng.randint(-5, 5)
                spend = Decimal(clicks * cpc).scaleb(-2)
                impressions = round(clicks / channel.click_rate)
                ads.append(AdSpend(day, channel.channel_id, region, impressions, clicks, spend))
                sessions = round(clicks * PAID_LANDING_RATE)

            allocated = _allocate_sessions(sessions)
            if sum(allocated) != sessions:
                raise RuntimeError("Category sessions must sum to the channel-region total")
            for (category, _, _, _), cell_sessions in zip(CATEGORIES, allocated, strict=True):
                uv = round(cell_sessions * 0.90)
                traffic.append(Traffic(day, channel.channel_id, region, category, cell_sessions, uv))
                orders.extend(
                    _orders(seed, day, channel, region, category, cell_sessions, products[category])
                )
    return Day(day, ads, traffic, orders, expected_order_rows=len(orders))


def _orders_by_status(orders: Iterable[Order]) -> Iterable[list[Order]]:
    groups: dict[tuple[str, bool], list[Order]] = {}
    for item in orders:
        groups.setdefault((item.order_status, item.is_test_account), []).append(item)
    return groups.values()


def _halve_east_checkout(day: Day, seed: int) -> Day:
    rng = Random(f"{seed}/s2-conversion/{day.date.isoformat()}")
    retained = set()
    for group in _orders_by_status(item for item in day.orders if item.region_id == "east"):
        by_amount = sorted(group, key=lambda item: item.order_amount)
        # Matched amounts keep the order-value mix stable while each attempt has a half chance of retention.
        for left, right in zip(by_amount[::2], by_amount[1::2]):
            retained.add(rng.choice((left, right)).order_id)
        if len(by_amount) % 2 and rng.random() < EAST_CHECKOUT_MULTIPLIER:
            retained.add(by_amount[-1].order_id)
    orders = [item for item in day.orders if item.region_id != "east" or item.order_id in retained]
    return replace(day, orders=orders, expected_order_rows=len(orders))


def _electronics_stockout(day: Day, products: list[Product]) -> Day:
    available = min(products, key=lambda item: item.unit_price)
    unavailable = {item.sku_id for item in products if item.unit_price > available.unit_price}
    orders = [
        item._replace(sku_id=available.sku_id, order_amount=available.unit_price * item.quantity)
        if item.sku_id in unavailable else item
        for item in day.orders
    ]
    return replace(day, orders=orders)


def _raise_paid_search_cpc(day: Day) -> Day:
    ads = [
        row._replace(ad_spend=(row.ad_spend * CPC_MULTIPLIER).quantize(Decimal("0.01")))
        if row.channel_id == "paid_search" else row
        for row in day.ad_spend
    ]
    return replace(day, ad_spend=ads)


def _delay_orders(day: Day, seed: int) -> Day:
    rng = Random(f"{seed}/order-delay/{day.date.isoformat()}")
    retained = round(len(day.orders) * ORDERS_LOADED)
    positions = sorted(rng.sample(range(len(day.orders)), retained))
    return replace(day, orders=[day.orders[index] for index in positions], order_load_delayed=True)


def _duplicate_orders(day: Day, seed: int) -> Day:
    rng = Random(f"{seed}/s7-duplicates/{day.date.isoformat()}")
    duplicates = []
    for group in _orders_by_status(day.orders):
        rng.shuffle(group)
        target = sum(item.order_amount for item in group) * DUPLICATE_GMV_FRACTION
        copied_amount = Decimal(0)
        for item in group:
            if copied_amount + item.order_amount / 2 > target:
                break
            duplicates.append(item)
            copied_amount += item.order_amount
    return replace(day, orders=[*day.orders, *duplicates])


def _cutoff(day: date) -> datetime:
    return datetime.combine(day, time(23), TIME_ZONE)


def _refresh_rows(days: Sequence[Day]) -> Iterable[tuple[object, ...]]:
    for index, day in enumerate(days):
        order_status = "delayed" if day.order_load_delayed else "ready"
        observed = (
            ("fact_ad_spend", len(day.ad_spend), len(day.ad_spend), "ready"),
            ("fact_traffic", len(day.traffic), len(day.traffic), "ready"),
            ("fact_orders", len(day.orders), day.expected_order_rows, order_status),
        )
        for offset, (table, actual, expected, status) in enumerate(observed, start=1):
            log_id = index * len(observed) + offset
            yield log_id, table, day.date, _cutoff(day.date), actual, expected, status


def _write_database(
    path: Path,
    days: Sequence[Day],
    products: dict[str, list[Product]],
    registry: dict[str, Any],
    scratch: Path,
) -> None:
    sources: dict[str, Iterable[Sequence[object]]] = {
        "dim_channel": (
            (ch.channel_id, ch.channel_id, "paid" if ch.cpc_cents else "organic")
            for ch in CHANNELS
        ),
        "dim_region": ((region, region, tier) for region, tier, _ in REGIONS),
        "dim_product": (product for group in products.values() for product in group),
        "fact_ad_spend": (row for day in days for row in day.ad_spend),
        "fact_traffic": (row for day in days for row in day.traffic),
        "fact_orders": (row for day in days for row in day.orders),
        "data_refresh_log": _refresh_rows(days),
        "metric_definitions": (
            (
                name,
                definition["display_name"],
                definition["formula_sql"],
                definition["grain"],
                definition["description"],
            )
            for name, definition in registry["metrics"].items()
        ),
    }
    csv_path = scratch / "rows.csv"
    with duckdb.connect(str(path), config={"threads": "2"}) as db:
        db.execute(SCHEMA_SQL)
        for table, rows in sources.items():
            with csv_path.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows(rows)
            db.execute(f"COPY {table} FROM ? (FORMAT CSV, HEADER false)", [str(csv_path)])


def _traffic_measurements(
    db: duckdb.DuckDBPyConnection, registry: dict[str, Any]
) -> dict[str, int | float]:
    total_sessions, paid_feed_sessions = db.execute(
        """
        SELECT SUM(sessions), SUM(sessions) FILTER (WHERE channel_id = 'paid_feed')
        FROM fact_traffic WHERE date = ?
        """,
        [TRAFFIC_DROP_DATE],
    ).fetchone()
    clicks, spend = db.execute(
        """
        SELECT SUM(clicks), SUM(ad_spend) FROM fact_ad_spend
        WHERE date = ? AND channel_id = 'paid_feed'
        """,
        [TRAFFIC_DROP_DATE],
    ).fetchone()
    aggregates = registry["aggregates"]
    valid_orders, gmv = db.execute(
        f"""
        SELECT {aggregates['valid_orders']['expression_sql']}, {aggregates['valid_gmv']['expression_sql']}
        FROM fact_orders AS o
        WHERE o.paid_date = ? AND {registry['filters']['valid_order']}
        """,
        [TRAFFIC_DROP_DATE],
    ).fetchone()
    return {
        "total_sessions": total_sessions,
        "paid_feed_sessions": paid_feed_sessions,
        "paid_feed_clicks": clicks,
        "paid_feed_spend_cny": float(spend),
        "valid_orders": valid_orders,
        "gmv_cny": float(gmv or 0),
    }


def _day_metrics(
    db: duckdb.DuckDBPyConnection, registry: dict[str, Any], day: date,
    dimension: Dimension | None = None, segment: str | None = None,
) -> dict[str, float | int | None]:
    aggregates = registry["aggregates"]
    metrics = registry["metrics"]
    joins = "JOIN dim_product AS p USING (sku_id)" if dimension == "category" else ""
    order_group = "p.category" if dimension == "category" else f"o.{dimension}"
    order_filter = f"AND {order_group} = ?" if dimension else ""
    traffic_filter = f"AND t.{dimension} = ?" if dimension else ""
    bindings = [day, segment] if dimension else [day]
    sessions, orders, gmv, cvr, aov = db.execute(
        f"""
        WITH traffic AS (
            SELECT COALESCE({aggregates['sessions']['expression_sql']}, 0) AS sessions
            FROM fact_traffic AS t WHERE t.date = ? {traffic_filter}
        ), sales AS (
            SELECT {aggregates['valid_orders']['expression_sql']} AS valid_orders,
                   COALESCE({aggregates['valid_gmv']['expression_sql']}, 0) AS valid_gmv
            FROM fact_orders AS o {joins}
            WHERE o.paid_date = ? AND {registry['filters']['valid_order']} {order_filter}
        )
        SELECT sessions, valid_orders, valid_gmv, {metrics['cvr']['formula_sql']}, {metrics['aov']['formula_sql']}
        FROM traffic CROSS JOIN sales
        """,
        [*bindings, *bindings],
    ).fetchone()
    return {"sessions": sessions, "valid_orders": orders, "gmv_cny": float(gmv), "cvr": cvr, "aov_cny": aov}


def _paid_metrics(
    db: duckdb.DuckDBPyConnection, registry: dict[str, Any], day: date, channel: str | None = None,
) -> dict[str, float | int | None]:
    aggregates = registry["aggregates"]
    paid = aggregates["paid_valid_gmv"]
    restrictions = " AND ".join(registry["filters"][name] for name in paid["filters"])
    paid_joins = " ".join(paid["joins"])
    order_channel = "AND o.channel_id = ?" if channel else ""
    spend_channel = "AND a.channel_id = ?" if channel else ""
    bindings = [day, channel] if channel else [day]
    clicks, spend, gmv, cpc, roas = db.execute(
        f"""
        WITH revenue AS (
            SELECT o.paid_date AS date, o.channel_id, o.region_id,
                   {paid['expression_sql']} AS paid_valid_gmv
            FROM fact_orders AS o {paid_joins}
            WHERE o.paid_date = ? AND {restrictions} {order_channel}
            GROUP BY o.paid_date, o.channel_id, o.region_id
        ), spend AS (
            SELECT a.date, a.channel_id, a.region_id, SUM(a.clicks) AS clicks,
                   {aggregates['ad_spend']['expression_sql']} AS ad_spend
            FROM fact_ad_spend AS a WHERE a.date = ? {spend_channel}
            GROUP BY a.date, a.channel_id, a.region_id
        ), aligned AS (
            SELECT SUM(clicks) AS clicks, SUM(ad_spend) AS ad_spend,
                   COALESCE(SUM(paid_valid_gmv), 0) AS paid_valid_gmv
            FROM spend LEFT JOIN revenue USING (date, channel_id, region_id)
        )
        SELECT clicks, ad_spend, paid_valid_gmv, ad_spend / NULLIF(clicks, 0),
               {registry['metrics']['paid_roas']['formula_sql']}
        FROM aligned
        """,
        [*bindings, *bindings],
    ).fetchone()
    return {
        "clicks": clicks, "ad_spend_cny": float(spend) if spend is not None else None,
        "paid_gmv_cny": float(gmv), "cpc_cny": cpc, "paid_roas": roas,
    }


def _scenario_truth(
    scenario: str, healthy: duckdb.DuckDBPyConnection, replay: duckdb.DuckDBPyConnection,
    registry: dict[str, Any],
) -> dict[str, object]:
    day = SCENARIO_DATES[scenario]
    case: dict[str, object] = {
        "scenario_id": scenario,
        "target_date": day.isoformat(),
        "as_of": _cutoff(day).isoformat(),
    }
    if scenario == "S1":
        before = _traffic_measurements(healthy, registry)
        after = _traffic_measurements(replay, registry)
        case.update(
            expected_top_channel="paid_feed",
            expected_dominant_factor="traffic",
            configured_click_reduction=round(1 - TRAFFIC_LEFT, 2),
            baseline=before,
            observed=after,
            delta={key: round(after[key] - value, 2) for key, value in before.items()},
        )
    elif scenario == "S6":
        actual, expected, status = replay.execute(
            """
            SELECT row_count, expected_min_rows, status FROM data_refresh_log
            WHERE table_name = 'fact_orders' AND data_date = ?
            """,
            [day],
        ).fetchone()
        case.update(
            expected_diagnosis_status="halted_dq_issue",
            configured_load_fraction=ORDERS_LOADED,
            expected_order_rows=expected,
            loaded_order_rows=actual,
            missing_order_rows=expected - actual,
            refresh_status=status,
        )
    elif scenario == "S5":
        case.update(
            configured_cpc_multiplier=float(CPC_MULTIPLIER),
            expected_top_channel="paid_search",
            expected_affected_metric="paid_roas",
        )
        for key, db in (("baseline", healthy), ("observed", replay)):
            case[key] = {
                "overall": _paid_metrics(db, registry, day),
                "paid_search": _paid_metrics(db, registry, day, "paid_search"),
            }
    else:
        segments: list[tuple[Dimension, str]] = []
        if scenario == "S2":
            segments.append(("region_id", "east"))
            case.update(configured_checkout_multiplier=EAST_CHECKOUT_MULTIPLIER, expected_dominant_factor="cvr")
        elif scenario == "S3":
            segments.append(("category", "electronics"))
            case.update(design_category_aov_reduction=0.35, expected_dominant_factor="aov")
        elif scenario == "S4":
            segments.extend(("channel_id", channel) for channel in TRAFFIC_MIX_MULTIPLIERS)
            case["configured_click_multipliers"] = TRAFFIC_MIX_MULTIPLIERS
        elif scenario == "S7":
            duplicates, = replay.execute(
                "SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM fact_orders WHERE order_date = ?",
                [day],
            ).fetchone()
            case.update(
                configured_apparent_gmv_increase=float(DUPLICATE_GMV_FRACTION),
                expected_diagnosis_status="halted_dq_issue",
                duplicate_order_rows=duplicates,
            )
        elif scenario == "S8":
            case.update(injected=False, expected_alert=False)
        for key, db in (("baseline", healthy), ("observed", replay)):
            case[key] = {
                "overall": _day_metrics(db, registry, day),
                **{segment: _day_metrics(db, registry, day, dimension, segment) for dimension, segment in segments},
            }
    return case


def _ground_truth(
    output: Path, seed: int, scenarios: set[str], registry: dict[str, Any], replay_db: str,
    scenario_set: str | None, data_split: DataSplit,
) -> dict[str, object]:
    with (
        duckdb.connect(str(output / BASELINE_DB), read_only=True, config={"threads": "2"}) as healthy,
        duckdb.connect(str(output / replay_db), read_only=True, config={"threads": "2"}) as replay,
    ):
        cases = [
            _scenario_truth(scenario, healthy, replay, registry)
            for scenario in SCENARIOS if scenario in scenarios
        ]
    labels = {"data_split": data_split, "seed": seed, "scenarios": cases}
    if scenario_set not in (None, "slice1"):
        labels.update(scenario_set=scenario_set, replay_db=replay_db)
    return labels


def _select_replay(scenario_set: str | None, scenarios: Sequence[str] | None) -> tuple[set[str], str]:
    if scenario_set is None:
        selected = set(SLICE1_SCENARIOS if scenarios is None else scenarios)
        replay_db = REPLAY_DB
    elif scenario_set == "single":
        if scenarios is None or len(scenarios) != 1:
            raise ValueError("--scenario-set single requires exactly one --scenario")
        selected = set(scenarios)
        replay_db = f"single-{scenarios[0]}.duckdb"
    elif scenario_set in SCENARIO_SETS:
        if scenarios is not None:
            raise ValueError("--scenario can only be combined with --scenario-set single")
        selected = set(SCENARIO_SETS[scenario_set])
        replay_db = f"{scenario_set}.duckdb"
    else:
        raise ValueError(f"Unsupported scenario set: {scenario_set}")
    if unknown := selected.difference(SCENARIOS):
        raise ValueError(f"Unsupported scenarios: {', '.join(sorted(unknown))}")
    return selected, replay_db


def _inject_scenario(scenario: str, day: Day, seed: int, products: dict[str, list[Product]]) -> Day:
    match scenario:
        case "S1":
            return _generate_day(seed, day.date, products, reduce_paid_feed=True)
        case "S2":
            return _halve_east_checkout(day, seed)
        case "S3":
            return _electronics_stockout(day, products["electronics"])
        case "S4":
            return _generate_day(seed, day.date, products, paid_click_multipliers=TRAFFIC_MIX_MULTIPLIERS)
        case "S5":
            return _raise_paid_search_cpc(day)
        case "S6":
            return _delay_orders(day, seed)
        case "S7":
            return _duplicate_orders(day, seed)
        case "S8":
            return day
    raise ValueError(f"Unsupported scenario: {scenario}")


def generate_fixtures(
    output_dir: Path, *, seed: int = DEVELOPMENT_SEED, scenarios: Sequence[str] | None = None,
    scenario_set: str | None = None, data_split: DataSplit = "development",
) -> Path:
    """Publish a complete paired fixture set to a new directory."""
    selected, replay_db = _select_replay(scenario_set, scenarios)
    if data_split not in ("development", "held_out"):
        raise ValueError(f"Unsupported data split: {data_split}")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Fixture output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    registry = yaml.safe_load(METRIC_REGISTRY.read_text(encoding="utf-8"))
    products = _products()
    healthy = [
        _generate_day(seed, START_DATE + timedelta(days=offset), products)
        for offset in range(DAY_COUNT)
    ]
    replay = healthy.copy()
    for scenario, day in SCENARIO_DATES.items():
        if scenario in selected:
            offset = (day - START_DATE).days
            replay[offset] = _inject_scenario(scenario, healthy[offset], seed, products)

    with TemporaryDirectory(prefix=".datapilot-build-", dir=output_dir.parent) as temporary:
        scratch = Path(temporary)
        staging = scratch / "fixtures"
        staging.mkdir()
        _write_database(staging / BASELINE_DB, healthy, products, registry, scratch)
        _write_database(staging / replay_db, replay, products, registry, scratch)
        labels = staging / GROUND_TRUTH_PATH
        labels.parent.mkdir()
        labels.write_text(
            json.dumps(
                _ground_truth(staging, seed, selected, registry, replay_db, scenario_set, data_split), indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        staging.rename(output_dir)
    return output_dir


def main() -> None:
    """Generate clean and replay databases from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New fixture directory. Defaults to the replay name under .cache/datapilot")
    parser.add_argument("--seed", type=int, default=DEVELOPMENT_SEED, help="Reproducible scenario seed")
    parser.add_argument("--scenario-set", choices=(*SCENARIO_SETS, "single"), help="Use Slice 1 by default")
    parser.add_argument("--scenario", action="append", choices=SCENARIOS, help="Select the scenario for a single replay")
    parser.add_argument("--data-split", choices=("development", "held_out"), default="development")
    options = parser.parse_args()
    try:
        _, replay_db = _select_replay(options.scenario_set, options.scenario)
        output = generate_fixtures(
            options.output_dir or DEFAULT_OUTPUT.with_name(Path(replay_db).stem),
            seed=options.seed, scenarios=options.scenario, scenario_set=options.scenario_set, data_split=options.data_split,
        )
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))
    print(f"Generated {DAY_COUNT} days in {output}")
    print(f"Databases: {BASELINE_DB}, {replay_db}. Evaluation labels: {GROUND_TRUTH_PATH}.")


if __name__ == "__main__":
    main()
