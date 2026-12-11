# DataPilot 诊断报告 / Diagnosis Report

- 请求（Request）`manual-gmv-2026-11-13`
- 状态（Status）`completed`
- 证据校验（Evidence validation）`true`

成交额上升的主导观察贡献来自流量，方向为正；转化率和客单价方向为负，抵消了部分正向贡献。细分渠道中，social_kol 贡献居首，且其访问占比差异通过显著性检验；观察到 social_kol 访问量上升、paid_search 访问量下降。这些是观察到的变化，不代表已确认因果关系。
监控基线（同星期中位数）为 60,502.00 CNY [monitor-gmv-2026-11-13]。
成交额由历史日均 60,462.50 元变为 61,574.00 元，净变化 +1,111.50 元。流量贡献 +1,947.58 元，转化率贡献 -439.72 元，客单价贡献 -396.36 元 [shapley-1-2026-11-13]。
贡献最高的细分项 social_kol 变动 +4,835.33 CNY，占净变化 +435.03% [rank-gmv-channel_id-2-2026-11-13]。
social_kol 的访问占比检验（traffic_share，two_proportion_z）原始 p = 5.23e-69，目标日样本 12293 次访问，历史合并样本 71441 次访问，校正阈值 0.003125 [rank-gmv-channel_id-2-2026-11-13]。历史日合并后，日间波动可能影响这一检验的 p 值。
social_kol 的访问量相对历史日均变化 +807.5 次，广告花费由 2,374.02 元变为 3,522.72 元 [ad-spend-3-2026-11-13]。
paid_search 的访问量相对历史日均变化 -546.3 次，广告花费由 3,896.10 元变为 2,976.94 元 [ad-spend-3-2026-11-13]。

## GMV 渠道贡献 / GMV contribution by channel

| 渠道 | 历史日均（元） | 目标日（元） | GMV 贡献（元） | 占净变化 | 证据 |
| --- | ---: | ---: | ---: | ---: | --- |
| `social_kol` | 8,313.67 | 13,149.00 | +4,835.33 | +435.0% | `rank-gmv-channel_id-2-2026-11-13` |
| `paid_feed` | 27,327.33 | 27,370.00 | +42.67 | +3.8% | `rank-gmv-channel_id-2-2026-11-13` |
| `direct_repeat` | 5,560.83 | 5,017.00 | -543.83 | -48.9% | `rank-gmv-channel_id-2-2026-11-13` |
| `paid_search` | 11,033.83 | 10,293.00 | -740.83 | -66.7% | `rank-gmv-channel_id-2-2026-11-13` |
| `organic_search` | 8,226.83 | 5,745.00 | -2,481.83 | -223.3% | `rank-gmv-channel_id-2-2026-11-13` |

## 待核查 / Next checks

- 核查付费渠道的预算和投放状态，了解 paid_search 访问量下降是否与投放调整或渠道状态变化同时出现。
- 检查 social_kol 的流量来源、活动安排和归因口径，确认访问量与访问占比变化是否能在一致口径下复现。
- 进一步分解转化率和客单价的负向贡献，核查其是否集中在特定渠道或流量人群。

## 证据 / Evidence

- `dq-2026-11-13` · `dq_gate` · `success`
- `shapley-1-2026-11-13` · `gmv_shapley` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), traffic AS (SELECT t.date AS metric_date, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date), orders AS (SELECT o.paid_date AS metric_date, COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date), revenue AS (SELECT o.paid_date AS metric_date, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date)
        SELECT metric_date, COALESCE(traffic.sessions, 0), COALESCE(orders.valid_orders, 0),
               COALESCE(revenue.valid_gmv, 0)
        FROM observation_dates
        LEFT JOIN traffic USING (metric_date)
        LEFT JOIN orders USING (metric_date)
        LEFT JOIN revenue USING (metric_date)
        ORDER BY metric_date
```

- `rank-gmv-channel_id-2-2026-11-13` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.channel_id, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.channel_id), denominator AS (SELECT t.date AS metric_date, t.channel_id, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date, t.channel_id)
        SELECT metric_date, channel_id, COALESCE(numerator.valid_gmv, 0),
               COALESCE(denominator.sessions, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, channel_id)
```

- `rank-gmv-region_id-2-2026-11-13` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.region_id, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.region_id), denominator AS (SELECT t.date AS metric_date, t.region_id, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date, t.region_id)
        SELECT metric_date, region_id, COALESCE(numerator.valid_gmv, 0),
               COALESCE(denominator.sessions, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, region_id)
```

- `rank-gmv-category-2-2026-11-13` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, product.category, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o JOIN dim_product AS product ON o.sku_id = product.sku_id WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, product.category), denominator AS (SELECT t.date AS metric_date, t.category, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date, t.category)
        SELECT metric_date, category, COALESCE(numerator.valid_gmv, 0),
               COALESCE(denominator.sessions, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, category)
```

- `dimension-scan-2-2026-11-13` · `dimension_scan` · `success`
- `ad-spend-3-2026-11-13` · `safe_sql` · `success`

```sql
SELECT * FROM (WITH traffic AS (SELECT date, channel_id, SUM(sessions) AS sessions FROM fact_traffic WHERE channel_id IN (?, ?) AND date IN (?, ?, ?, ?, ?, ?, ?) GROUP BY date, channel_id), spend AS (SELECT a.date, a.channel_id, SUM(a.ad_spend) AS ad_spend FROM fact_ad_spend AS a JOIN traffic USING (date, channel_id) GROUP BY a.date, a.channel_id) SELECT traffic.date AS activity_date, channel_id, sessions, ad_spend FROM traffic LEFT JOIN spend USING (date, channel_id) ORDER BY channel_id, activity_date) AS diagnostic_result LIMIT 200
```

- `monitor-gmv-2026-11-13` · `monitoring_baseline` · `success`

```sql
SELECT valid_gmv FROM (SELECT COALESCE(SUM(o.order_amount), 0) AS valid_gmv FROM fact_orders AS o  WHERE o.paid_date = ? AND o.order_status = 'paid' AND o.is_test_account = FALSE) AS valid_gmv_daily
```
