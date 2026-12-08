# DataPilot data specification

## Simulation and reproducibility

Generate 90 consecutive local calendar days from 2026-09-01 (Day 1, Tuesday) through 2026-11-29 (Day 90, Sunday). Use `Asia/Kuala_Lumpur` for the synthetic calendar and refresh timestamps. Use seed 42 for development and Slice 1. The evaluator supplies distinct frozen seeds for held-out runs. Keep those seeds and labels outside the development configuration.

Generate a clean baseline with weekly seasonality, gradual trends and bounded stochastic variation. Derive healthy and injected runs from the same scenario seed and preserve unaffected groups when pairing observations. Record the realized difference from the paired clean run as well as the injected mechanism.

## Eight core tables

| Table and columns | Grain and constraints |
| --- | --- |
| `dim_channel(channel_id, channel_name, channel_type)` | One row per channel. Paid channels are `paid_search`, `paid_feed`, `social_kol`. Organic channels are `organic_search` and `direct_repeat`. |
| `dim_region(region_id, region_name, tier)` | One row per region. Use east, south, north, central, southwest and northwest. |
| `dim_product(sku_id, category, unit_price, margin_rate)` | One row per SKU. Use 60 SKUs across electronics, apparel, beauty, home and food. |
| `fact_ad_spend(date, channel_id, region_id, impressions, clicks, ad_spend)` | One row per day, paid channel and region. Counts and spend are nonnegative. Clicks cannot exceed impressions. |
| `fact_traffic(date, channel_id, region_id, category, sessions, uv)` | One row per day, channel, region and category. `sessions` is additive across these cells. `uv` is cell-level and is not a cross-cell distinct-user count. |
| `fact_orders(order_id, order_date, paid_date, user_id, is_new_user, channel_id, region_id, sku_id, quantity, order_amount, order_status, is_test_account)` | One row per order of one SKU. `order_id` is a logical unique key. P0 paid orders have `paid_date = order_date`. Attach category through the SKU dimension. |
| `data_refresh_log(log_id, table_name, data_date, refresh_timestamp, row_count, expected_min_rows, status)` | One row per refresh observation. Use the latest record available at the replay cutoff for each table and day, with `log_id` breaking ties. The deterministic DQ gate reads this table. |
| `metric_definitions(metric_name, display_name, formula_sql, grain, description)` | One row per metric, synchronized from [the registry](../configs/metrics.yaml). |

Join dimensions on their unique keys. Pre-aggregate facts before joining them. Use the same date and dimension population for all factors in a metric decomposition.

## Generation and metric inputs

1. Generate each paid ad cell and compute its paid sessions as `round(clicks * landing_rate)`. Allocate that integer total across the five categories using an exact integer split. Assert that the allocated cells sum to the original total. Generate organic sessions from their own channel, region and category volume, seasonality and trend.
2. Draw at most one order attempt per session with a binomial model at day, channel, region and category grain. Assign a SKU in that category, quantity, amount, payment outcome and test-account flag to each attempt. Include roughly 6% cancelled or refunded attempts and 1% test-account attempts. Apply the registry's valid-order filter to derive the realized order and GMV totals. Valid order counts must stay within available sessions. Unpaid attempts have no paid date.
3. For paid spend and valid paid GMV, aggregate each separately to day, paid channel and region before joining. Use the paid spend keys as the denominator spine, retaining spend on cells with zero valid orders. A missing spend observation and a recorded zero have distinct meanings.
4. Materialize refresh metadata with the expected load and actual row count. Evaluate freshness against the simulated as-of time for each replay request. A historical partition with valid refresh metadata can pass when assessed on its simulated day.

The registry defines GMV, Traffic, CVR, AOV and Paid ROAS. Null ratios remain null when their denominator is zero. Missing source data is evaluated by DQ before a healthy no-order cell is represented as zero valid orders and zero GMV.

## Anomaly calendar

The five business injections and the Sunday control use six distinct weekdays. Continuous replay still excludes any earlier DQ-failed days from the eligible history, including on a shared weekday. Expected effects below are evaluated against both clean counterfactuals and the configured operational baselines.

| ID | Day and date | Weekday | Mechanism and expected result |
| --- | --- | --- | --- |
| S1 | 50, 2026-10-20 | Tue | Cut `paid_feed` spend and clicks by 60%. Detect a Traffic and GMV drop and identify `paid_feed` as the leading channel. This is the business case for Slice 1. |
| S2 | 58, 2026-10-28 | Wed | Halve the checkout conversion probability in `east`. Detect a CVR and GMV drop and identify `east`. |
| S3 | 68, 2026-11-07 | Sat | Remove high-price electronics SKUs from the purchase mix. Measure the realized category AOV effect against the 35% design target. Attribute the resulting GMV decline chiefly to AOV. |
| S4 | 74, 2026-11-13 | Fri | Raise `social_kol` traffic 45% and cut `paid_search` traffic 25%. Verify the effect on net GMV and the direction of the traffic, conversion and order-value effects from realized volumes and mix. |
| S5 | 77, 2026-11-16 | Mon | Raise `paid_search` CPC 85% with clicks and order outcomes held fixed in the paired replay. Expect Paid ROAS to fall and `paid_search` to lead the decline. |
| S6 | 80, 2026-11-19 | Thu | Load 35% of expected orders and log `delayed`. DQ must halt diagnosis. This is the fault case for Slice 1. |
| S7 | 84, 2026-11-23 | Mon | Inject repeated order IDs into the replay table, targeting roughly 90% extra apparent GMV. The fixture preserves the duplicates so the logical key check can reject the partition. |
| S8 | 90, 2026-11-29 | Sun | Retain ordinary Sunday seasonality, targeting about 15% below typical healthy Friday levels. Expect no alert when compared with eligible prior Sundays. |

## Replay modes

- In isolated replay, apply one scenario to a clean 90-day fixture so the same-weekday baseline has no earlier injections.
- In continuous replay, apply all eight to one fixture. Use only data available at each target time. Use a separately identified stress replay for consecutive same-weekday injections and report its results separately.

Lock the scenario definitions on development data before evaluating held-out seeds. Measure realized amplitudes and retain any failures. Changing the detector or prompt after inspecting a holdout requires a fresh holdout for the next final evaluation.
