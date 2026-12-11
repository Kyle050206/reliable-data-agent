# DataPilot 诊断报告 / Diagnosis Report

- 请求（Request）`monitor-aov-2026-11-07`
- 状态（Status）`completed`
- 证据校验（Evidence validation）`true`

观察到 AOV 较合格历史基线走低；electronics 是细分项中贡献最突出的项目，其客单价差异通过了显著性检验。该检验结论仅针对 electronics 的客单价差异，不代表整体变化的因果解释。
监控基线（同星期中位数）为 141.77 CNY [monitor-aov-2026-11-07]。
贡献最高的细分项 electronics 变动 -30.45 CNY，占净变化 +92.28% [rank-aov-category-1-2026-11-07]。
electronics 的客单价检验（segment_aov，welch_t）原始 p = 1.7e-34，目标日样本 79 笔订单，历史合并样本 486 笔订单，校正阈值 0.003125 [rank-aov-category-1-2026-11-07]。历史日合并后，日间波动可能影响这一检验的 p 值。
electronics 的分组客单价由 362.63 元 变为 222.78 元 [rank-aov-category-1-2026-11-07]。

## 待核查 / Next checks

- electronics 的商品组合、定价或促销变化可能与其客单价差异有关；可核查相关商品构成及价格、促销策略。
- 付费渠道的预算或投放状态变化可能影响整体 AOV；可核查付费渠道的预算和投放状态。

## 证据 / Evidence

- `dq-2026-11-07` · `dq_gate` · `success`
- `rank-aov-channel_id-1-2026-11-07` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.channel_id, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.channel_id), denominator AS (SELECT o.paid_date AS metric_date, o.channel_id, COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.channel_id)
        SELECT metric_date, channel_id, COALESCE(numerator.valid_gmv, 0),
               COALESCE(denominator.valid_orders, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, channel_id)
```

- `rank-aov-region_id-1-2026-11-07` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.region_id, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.region_id), denominator AS (SELECT o.paid_date AS metric_date, o.region_id, COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.region_id)
        SELECT metric_date, region_id, COALESCE(numerator.valid_gmv, 0),
               COALESCE(denominator.valid_orders, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, region_id)
```

- `rank-aov-category-1-2026-11-07` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, product.category, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o JOIN dim_product AS product ON o.sku_id = product.sku_id WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, product.category), denominator AS (SELECT o.paid_date AS metric_date, product.category, COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o JOIN dim_product AS product ON o.sku_id = product.sku_id WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, product.category)
        SELECT metric_date, category, COALESCE(numerator.valid_gmv, 0),
               COALESCE(denominator.valid_orders, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, category)
```

- `dimension-scan-1-2026-11-07` · `dimension_scan` · `success`
- `rank-aov-category-2-2026-11-07` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, product.category, SUM(o.order_amount) AS valid_gmv FROM fact_orders AS o JOIN dim_product AS product ON o.sku_id = product.sku_id WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, product.category), denominator AS (SELECT o.paid_date AS metric_date, product.category, COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o JOIN dim_product AS product ON o.sku_id = product.sku_id WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, product.category)
        SELECT metric_date, category, COALESCE(numerator.valid_gmv, 0),
               COALESCE(denominator.valid_orders, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, category)
```

- `monitor-aov-2026-11-07` · `monitoring_baseline` · `success`

```sql
SELECT valid_gmv / NULLIF(valid_orders, 0) FROM (SELECT COALESCE(SUM(o.order_amount), 0) AS valid_gmv FROM fact_orders AS o  WHERE o.paid_date = ? AND o.order_status = 'paid' AND o.is_test_account = FALSE) AS valid_gmv_daily CROSS JOIN (SELECT COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o  WHERE o.paid_date = ? AND o.order_status = 'paid' AND o.is_test_account = FALSE) AS valid_orders_daily
```
