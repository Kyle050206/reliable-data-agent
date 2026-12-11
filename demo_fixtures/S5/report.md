# DataPilot 诊断报告 / Diagnosis Report

- 请求（Request）`monitor-paid_roas-2026-11-16`
- 状态（Status）`completed`
- 证据校验（Evidence validation）`true`

观察到 paid_roas 相对合格历史基线走弱；paid_feed 是较突出的细分贡献项，且其广告花费上升。整体广告回报变化的主要贡献与广告花费相关，重点渠道为 paid_search。两项渠道观察可能指向不同层面的变化，现有信息不足以判断彼此是否抵消或构成因果关系。
监控基线（同星期中位数）为 4.11 ratio [monitor-paid_roas-2026-11-16]。
贡献最高的细分项 paid_feed 变动 -0.61 ratio，占净变化 +52.13% [rank-paid_roas-channel_id-1-2026-11-16]。
付费广告回报由历史基线 4.12 倍变为 2.95 倍。付费成交额贡献 -0.294，广告花费贡献 -0.879 [paid-roas-1-2026-11-16]。
花费变化的主要渠道为 paid_search，变动 +3,156.79 元 [paid-roas-1-2026-11-16]。
该渠道每次点击成本由 1.36 元变为 2.48 元，点击量由历史日均 2,735.5 变为 2,770 [paid-roas-1-2026-11-16]。
paid_feed 的广告花费由历史日均 5,680.09 元变为 5,762.36 元，净变化 +82.27 元 [ad-spend-2-2026-11-16]。
paid_feed 的广告花费由历史日均 5,680.09 元变为 5,762.36 元，净变化 +82.27 元 [ad-spend-3-2026-11-16]。

## 描述性成本拆解（非统计假设检验）

`paid_search` 占总花费增量 **94.9%** [paid-roas-1-2026-11-16]。

## 待核查 / Next checks

- paid_feed 花费上升可能与该细分项的贡献变化有关；核查其预算、投放状态及花费构成。
- paid_search 的花费变化可能与广告回报走弱有关；核查该渠道的预算和投放状态，并检查回报变化与花费变化是否同步。
- paid_feed 与 paid_search 的表现方向可能不同；按渠道核对回报和花费变化，确认是否存在相互抵消。

## 证据 / Evidence

- `dq-2026-11-16` · `dq_gate` · `success`
- `rank-paid_roas-channel_id-1-2026-11-16` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.channel_id, o.region_id, SUM(o.order_amount) AS paid_valid_gmv FROM fact_orders AS o JOIN dim_channel AS c ON o.channel_id = c.channel_id WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE AND c.channel_type = 'paid' GROUP BY o.paid_date, o.channel_id, o.region_id), denominator AS (SELECT a.date AS metric_date, a.channel_id, a.region_id, SUM(a.ad_spend) AS ad_spend FROM fact_ad_spend AS a  WHERE a.date IN (SELECT metric_date FROM observation_dates) GROUP BY a.date, a.channel_id, a.region_id)
            SELECT metric_date, channel_id, COALESCE(SUM(numerator.paid_valid_gmv), 0),
                   COALESCE(SUM(denominator.ad_spend), 0),
                   COUNT(*) FILTER (WHERE denominator.metric_date IS NULL)
            FROM denominator FULL JOIN numerator USING (metric_date, channel_id, region_id)
            GROUP BY metric_date, channel_id
```

- `rank-paid_roas-region_id-1-2026-11-16` · `dimension_contribution` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), numerator AS (SELECT o.paid_date AS metric_date, o.channel_id, o.region_id, SUM(o.order_amount) AS paid_valid_gmv FROM fact_orders AS o JOIN dim_channel AS c ON o.channel_id = c.channel_id WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE AND c.channel_type = 'paid' GROUP BY o.paid_date, o.channel_id, o.region_id), denominator AS (SELECT a.date AS metric_date, a.channel_id, a.region_id, SUM(a.ad_spend) AS ad_spend FROM fact_ad_spend AS a  WHERE a.date IN (SELECT metric_date FROM observation_dates) GROUP BY a.date, a.channel_id, a.region_id)
            SELECT metric_date, region_id, COALESCE(SUM(numerator.paid_valid_gmv), 0),
                   COALESCE(SUM(denominator.ad_spend), 0),
                   COUNT(*) FILTER (WHERE denominator.metric_date IS NULL)
            FROM denominator FULL JOIN numerator USING (metric_date, channel_id, region_id)
            GROUP BY metric_date, region_id
```

- `dimension-scan-1-2026-11-16` · `dimension_scan` · `success`
- `paid-roas-1-2026-11-16` · `paid_roas_decomposition` · `success`

```sql
WITH observation_dates(metric_date) AS (VALUES (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE)), (CAST(? AS DATE))), revenue AS (SELECT o.paid_date AS metric_date, o.channel_id, o.region_id, SUM(o.order_amount) AS paid_valid_gmv FROM fact_orders AS o JOIN dim_channel AS c ON o.channel_id = c.channel_id WHERE o.paid_date IN (SELECT metric_date FROM observation_dates) AND o.order_status = 'paid' AND o.is_test_account = FALSE AND c.channel_type = 'paid' GROUP BY o.paid_date, o.channel_id, o.region_id), spend AS (SELECT a.date AS metric_date, a.channel_id, a.region_id, SUM(a.ad_spend) AS ad_spend, SUM(a.clicks) AS clicks FROM fact_ad_spend AS a  WHERE a.date IN (SELECT metric_date FROM observation_dates) GROUP BY a.date, a.channel_id, a.region_id)
        SELECT metric_date = CAST(? AS DATE) AS is_current, channel_id,
               COALESCE(SUM(paid_valid_gmv), 0), COALESCE(SUM(ad_spend), 0), COALESCE(SUM(clicks), 0),
               COUNT(*) FILTER (WHERE spend.metric_date IS NULL)
        FROM spend FULL JOIN revenue USING (metric_date, channel_id, region_id)
        GROUP BY is_current, channel_id
```

- `ad-spend-2-2026-11-16` · `safe_sql` · `success`

```sql
SELECT * FROM (SELECT date AS spend_date, SUM(ad_spend) AS ad_spend FROM fact_ad_spend WHERE channel_id = ? AND date IN (?, ?, ?, ?, ?, ?, ?) GROUP BY date ORDER BY date) AS diagnostic_result LIMIT 200
```

- `ad-spend-3-2026-11-16` · `safe_sql` · `success`

```sql
SELECT * FROM (SELECT date AS spend_date, SUM(ad_spend) AS ad_spend FROM fact_ad_spend WHERE channel_id = ? AND date IN (?, ?, ?, ?, ?, ?, ?) GROUP BY date ORDER BY date) AS diagnostic_result LIMIT 200
```

- `monitor-paid_roas-2026-11-16` · `monitoring_baseline` · `success`

```sql

            WITH revenue AS (SELECT o.channel_id, o.region_id, SUM(o.order_amount) AS paid_valid_gmv FROM fact_orders AS o JOIN dim_channel AS c ON o.channel_id = c.channel_id WHERE o.paid_date = ? AND o.order_status = 'paid' AND o.is_test_account = FALSE AND c.channel_type = 'paid' GROUP BY o.channel_id, o.region_id), spend AS (SELECT a.channel_id, a.region_id, SUM(a.ad_spend) AS ad_spend FROM fact_ad_spend AS a  WHERE a.date = ? GROUP BY a.channel_id, a.region_id), daily AS (
                SELECT COALESCE(SUM(revenue.paid_valid_gmv), 0) AS paid_valid_gmv,
                       SUM(spend.ad_spend) AS ad_spend,
                       COUNT(*) FILTER (WHERE spend.channel_id IS NULL) AS missing_spend
                FROM spend FULL JOIN revenue USING (channel_id, region_id)
            )
            SELECT CASE WHEN missing_spend > 0 THEN NULL ELSE paid_valid_gmv / NULLIF(ad_spend, 0) END FROM daily
```
