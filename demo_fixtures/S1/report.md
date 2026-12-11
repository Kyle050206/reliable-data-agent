# DataPilot 诊断报告 / Diagnosis Report

- 请求（Request）`monitor-gmv-2026-10-20`
- 状态（Status）`completed`
- 证据校验（Evidence validation）`true`

成交额下降的观察中，流量贡献为负且是主导因素；转化率和客单价贡献为正，方向上有所抵消。细分项中，paid_feed 贡献居首，其访问占比差异在相应显著性检验中通过检验；同时观察到 paid_feed 广告花费下降。
监控基线（同星期中位数）为 57,392.00 CNY [monitor-gmv-2026-10-20]。
成交额由历史日均 58,616.00 元变为 49,378.00 元，净变化 -9,238.00 元。流量贡献 -15,579.91 元，转化率贡献 +1,530.05 元，客单价贡献 +4,811.86 元 [shapley-1-2026-10-20]。
正向因素合计抵消 6,341.91 元 [shapley-1-2026-10-20]。
贡献最高的细分项 paid_feed 变动 -16,443.33 CNY，占净变化 +178.00% [rank-gmv-channel_id-2-2026-10-20]。
同一维度的其他细分项合计抵消 7,205.33 CNY [rank-gmv-channel_id-2-2026-10-20]。
paid_feed 的访问占比检验（traffic_share，two_proportion_z）原始 p = 7.52e-271，目标日样本 8542 次访问，历史合并样本 68373 次访问，校正阈值 0.003125 [rank-gmv-channel_id-2-2026-10-20]。历史日合并后，日间波动可能影响这一检验的 p 值。
paid_feed 的广告花费由历史日均 5,764.93 元变为 2,364.25 元，净变化 -3,400.68 元 [ad-spend-3-2026-10-20]。

## GMV 渠道贡献 / GMV contribution by channel

| 渠道 | 历史日均（元） | 目标日（元） | GMV 贡献（元） | 占净变化 | 证据 |
| --- | ---: | ---: | ---: | ---: | --- |
| `paid_feed` | 24,899.33 | 8,456.00 | -16,443.33 | +178.0% | `rank-gmv-channel_id-2-2026-10-20` |
| `paid_search` | 12,175.67 | 12,906.00 | +730.33 | -7.9% | `rank-gmv-channel_id-2-2026-10-20` |
| `direct_repeat` | 5,556.83 | 7,044.00 | +1,487.17 | -16.1% | `rank-gmv-channel_id-2-2026-10-20` |
| `social_kol` | 8,177.83 | 10,553.00 | +2,375.17 | -25.7% | `rank-gmv-channel_id-2-2026-10-20` |
| `organic_search` | 7,806.33 | 10,419.00 | +2,612.67 | -28.3% | `rank-gmv-channel_id-2-2026-10-20` |

## 待核查 / Next checks

- 核查付费渠道的预算和投放状态，确认 paid_feed 花费下降是否伴随预算调整、投放暂停或投放节奏变化。
- 复核 paid_feed 的访问占比统计口径及流量来源，了解该差异对应的渠道流量变化。

## 证据 / Evidence

- `dq-2026-10-20` · `dq_gate` · `success`
- `shapley-1-2026-10-20` · `gmv_shapley` · `success`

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

- `rank-gmv-channel_id-2-2026-10-20` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.channel_id, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.channel_id), denominator AS (SELECT t.date AS metric_date, t.channel_id, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date, t.channel_id)
        SELECT metric_date, channel_id, COALESCE(numerator.valid_gmv, 0),
               COALESCE(denominator.sessions, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, channel_id)
```

- `rank-gmv-region_id-2-2026-10-20` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.region_id, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.region_id), denominator AS (SELECT t.date AS metric_date, t.region_id, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date, t.region_id)
        SELECT metric_date, region_id, COALESCE(numerator.valid_gmv, 0),
               COALESCE(denominator.sessions, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, region_id)
```

- `rank-gmv-category-2-2026-10-20` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, product.category, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o JOIN dim_product AS product ON o.sku_id = product.sku_id WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, product.category), denominator AS (SELECT t.date AS metric_date, t.category, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date, t.category)
        SELECT metric_date, category, COALESCE(numerator.valid_gmv, 0),
               COALESCE(denominator.sessions, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, category)
```

- `dimension-scan-2-2026-10-20` · `dimension_scan` · `success`
- `ad-spend-3-2026-10-20` · `safe_sql` · `success`

```sql
SELECT * FROM (SELECT date AS spend_date, SUM(ad_spend) AS ad_spend FROM fact_ad_spend WHERE channel_id = ? AND date IN (?, ?, ?, ?, ?, ?, ?) GROUP BY date ORDER BY date) AS diagnostic_result LIMIT 200
```

- `monitor-gmv-2026-10-20` · `monitoring_baseline` · `success`

```sql
SELECT valid_gmv FROM (SELECT COALESCE(SUM(o.order_amount), 0) AS valid_gmv FROM fact_orders AS o  WHERE o.paid_date = ? AND o.order_status = 'paid' AND o.is_test_account = FALSE) AS valid_gmv_daily
```
