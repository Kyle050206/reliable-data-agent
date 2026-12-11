# DataPilot 诊断报告 / Diagnosis Report

- 请求（Request）`manual-cvr-2026-10-28`
- 状态（Status）`completed`
- 证据校验（Evidence validation）`true`

相较合格历史基线，CVR 有所下降；east 是细分项中贡献最突出的观察项，其转化率差异通过了显著性检验。这些观察仅说明与本次检验目标相关的差异，不代表已确认原因。
监控基线（同星期中位数）为 0.04 ratio [monitor-cvr-2026-10-28]。
贡献最高的细分项 east 变动 -0.45 pct_points，占净变化 +72.96% [rank-cvr-region_id-1-2026-10-28]。
east 的转化率检验（cvr，two_proportion_z）原始 p = 1.33e-06，目标日样本 2666 次访问，历史合并样本 15840 次访问，校正阈值 0.003125 [rank-cvr-region_id-1-2026-10-28]。历史日合并后，日间波动可能影响这一检验的 p 值。
east 的分组转化率由 3.78% 变为 1.91% [rank-cvr-region_id-1-2026-10-28]。

## 待核查 / Next checks

- 可核查付费渠道的预算和投放状态，判断其是否与 east 的表现变化相对应。
- 可检查 east 的流量来源与受众构成，确认是否存在结构变化。
- 可复核 east 的转化追踪与落地页体验，排查测量或流程问题。

## 证据 / Evidence

- `dq-2026-10-28` · `dq_gate` · `success`
- `rank-cvr-channel_id-1-2026-10-28` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.channel_id, COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.channel_id), denominator AS (SELECT t.date AS metric_date, t.channel_id, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date, t.channel_id)
        SELECT metric_date, channel_id, COALESCE(numerator.valid_orders, 0),
               COALESCE(denominator.sessions, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, channel_id)
```

- `rank-cvr-region_id-1-2026-10-28` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.region_id, COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.region_id), denominator AS (SELECT t.date AS metric_date, t.region_id, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date, t.region_id)
        SELECT metric_date, region_id, COALESCE(numerator.valid_orders, 0),
               COALESCE(denominator.sessions, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, region_id)
```

- `rank-cvr-category-1-2026-10-28` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, product.category, COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o JOIN dim_product AS product ON o.sku_id = product.sku_id WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, product.category), denominator AS (SELECT t.date AS metric_date, t.category, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date, t.category)
        SELECT metric_date, category, COALESCE(numerator.valid_orders, 0),
               COALESCE(denominator.sessions, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, category)
```

- `dimension-scan-1-2026-10-28` · `dimension_scan` · `success`
- `rank-cvr-region_id-2-2026-10-28` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.region_id, COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o  WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE GROUP BY o.paid_date, o.region_id), denominator AS (SELECT t.date AS metric_date, t.region_id, SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date IN (SELECT metric_date FROM observation_dates) GROUP BY t.date, t.region_id)
        SELECT metric_date, region_id, COALESCE(numerator.valid_orders, 0),
               COALESCE(denominator.sessions, 0), 0
        FROM numerator FULL JOIN denominator USING (metric_date, region_id)
```

- `monitor-cvr-2026-10-28` · `monitoring_baseline` · `success`

```sql
SELECT valid_orders / NULLIF(sessions, 0) FROM (SELECT COUNT(DISTINCT o.order_id) AS valid_orders FROM fact_orders AS o  WHERE o.paid_date = ? AND o.order_status = 'paid' AND o.is_test_account = FALSE) AS valid_orders_daily CROSS JOIN (SELECT SUM(t.sessions) AS sessions FROM fact_traffic AS t  WHERE t.date = ?) AS sessions_daily
```
