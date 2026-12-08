# DataPilot contracts and evaluation

## Workflow and milestones

The scheduled statistical monitor and manual metric/date input feed one `DiagnosisRequest`. The monitor checks DQ before calculating an abnormality and deduplicates emitted events by metric, scope and target date. Record blocked monitor runs as DQ outcomes. A manual request passes through the same deterministic gate without needing an event. After DQ, LangGraph plans a bounded diagnosis, invokes the semantic layer and vetted tools, validates structured evidence and renders the same report as JSON and Markdown. The UI exposes observable tool and validation records.

Sprint 0 establishes the root rules, data specification, metric registry, this contract and the Python dependency pins. Verify that a fresh Codex session at the repository root loads the committed rules. Then implement the minimal contracts and their tests before the generator and diagnosis graph.

The late-December application milestone is a repeatable, demonstrable Slice 1 with measured results. The full six-week P0 adds the remaining scenarios, the independent benchmark and 2–3 controlled ablations, plus the minimal UI and delivery documentation.

## Contract fields

Use Pydantic v2 for external contracts. The graph state is an internal typed mapping. Metric names are `gmv`, `traffic`, `cvr`, `aov` and `paid_roas`. Validate calendar dates in `YYYY-MM-DD` format. Percent changes are ratios (0.08 represents 8%). Serialized numeric values must be finite or explicitly null where allowed.

| Contract | Fields and invariants |
| --- | --- |
| `AnomalyEvent` | `event_id`, `metric_name`, `target_date`, `current_value`, `monitoring_baseline`, nullable `delta_pct` and `robust_z_score`, `detector_status`, and `severity`. Severity is low, medium or high. Record detector statuses `alert`, `normal`, `insufficient_history` or `mad_zero_fallback` when a baseline is available. Emit an actionable event only when an alert rule passes. |
| `DiagnosisRequest` | `request_id`, `trigger_source` (`auto_monitor` or `manual_query`), `metric_name`, `target_date`, optional `user_question` and optional `anomaly_event`. Auto requests require an actionable event. Any embedded event must match the metric and date. |
| `ToolEvidence` | `evidence_id`, `step_id`, `tool_name`, `parameters`, optional `sql_query`, `filters_applied`, `comparison_window`, `unit`, `summary_metrics`, at most 20 `preview_rows`, `execution_status` (`success` or `error`) and optional `error_message`. IDs are unique within a report. |
| `DiagnosisReport` | `request_id`, optional `event_id`, `status`, populated `dq_summary`, `executive_summary`, optional `monitoring_baseline` and `attribution_baseline` with their evidence IDs, optional `metric_decomposition`, `top_contributors`, `confidence_level`, `evidence_list`, `unverified_hypotheses` and `validation_passed`. Report statuses are `completed`, `halted_dq_issue`, `insufficient_evidence` and `failed_max_retries`. |
| `AgentState` | `request`, `dq_passed`, `dq_summary`, `semantic_context`, `plan_steps`, `current_step`, `sql_retry_count`, `evidence_store`, `last_error`, `draft_report` and `validation_errors`. Cap plans at six steps and allow at most three SQL correction attempts per request after the initial attempt. A blocked DQ decision exits immediately. |

A decomposition contains `traffic_effect`, `cvr_effect`, `aov_effect`, `total_delta`, `baseline_gmv`, `current_gmv` and `evidence_id`. Each contributor contains `dimension`, `segment`, `current_val`, `baseline_val`, `contribution_value`, nullable `contribution_pct` and `p_value`, `test_method`, `is_significant` and `evidence_id`. Use `not_applicable` for metrics without a defined statistical test. An untested contributor has a null p-value. Its boolean significance field makes no statistical assertion.

`halted_dq_issue`, `insufficient_evidence` and `failed_max_retries` carry no attribution values or contributors. A halted report also has no metric baselines. It may carry validated DQ evidence, with `validation_passed` indicating report verification. A completed or insufficient-evidence report includes at least one unverified hypothesis or next check.

All attribution and baseline references must resolve to successful tool evidence. Quantitative details in `dq_summary` require DQ evidence. Produce numeric prose from verified structured values. Evidence validation checks values, definitions, filters, windows and units separately from schema validation.

## Statistical rules

### Same-weekday monitor

Use the previous six same-weekday dates (`t - 7k` for `k = 1..6`). Keep dates that pass DQ and have a defined metric value. Use their median and median absolute deviation (MAD). Record `insufficient_history` and skip the alert when fewer than four are eligible. Record unavailable metrics and DQ blocks separately.

When the median is nonzero and MAD is positive, use `z = 0.6745 * (current - median) / MAD` and `delta_pct = (current - median) / abs(median)`. Alert when both `abs(z) >= 3.0` and `abs(delta_pct) >= 0.08`. When the median is zero, record that the relative rule is unavailable and emit no relative-change alert. When MAD is zero and current equals the median, record a normal outcome with zero score. When MAD is zero and the median is nonzero and current differs, record `mad_zero_fallback`, leave the z-score null and use the 0.08 relative threshold alone.

### Closed Shapley baseline

The monitoring baseline is the median for the monitored metric. For GMV attribution, compute `T0`, `O0` and `G0` as average daily sessions, valid orders and GMV from the same DQ-qualified lookback dates. Derive `C0 = O0 / T0` and `A0 = G0 / O0`, so `T0 * C0 * A0 = G0` for defined factors. Derive current factors from the same valid-order population and scope. If a required rate or average is undefined, return insufficient evidence for the decomposition.

For each factor, hold the other two at baseline, at the two one-current combinations, and both at current. Weight those four marginal contributions by 1/3, 1/6, 1/6 and 1/3 respectively. This is the average across the six possible factor orders. On unrounded values require `abs(sum(effects) - (current_gmv - G0)) < 1e-6`. Report the two baselines and label the attribution delta. For a negative total delta, a negative effect's signed share is `effect / total_delta`. Offsetting effects can make a share exceed one.

Rank contributions within one dimension at a time. For additive metrics use each segment's current-minus-baseline amount. For a ratio with numerator `x` and denominator `n`, a segment's contribution to the overall rate change is its current numerator divided by the current total denominator, minus its baseline numerator divided by the baseline total denominator. Express CVR contribution in percentage points. Leave relative contribution undefined at zero total delta. Use the same aligned revenue and spend inputs for Paid ROAS, which has no GMV Shapley decomposition.

### Statistical testing

- Compare disjoint groups of eligible sessions for CVR. Given successes `x1` and `x2` out of `n1` and `n2`, use the pooled fraction `p = (x1 + x2) / (n1 + n2)` and a two-sided proportions Z test when all four expected counts, `n1*p`, `n1*(1-p)`, `n2*p` and `n2*(1-p)`, are at least five. Otherwise use two-sided Fisher exact when both groups contain at least 20 sessions. Below that project threshold, record `insufficient_sample` with a null p-value.
- Use a two-sided Welch test for independent valid order amounts if each group has at least 20 observations and the statistic is defined. Report `insufficient_sample` when sample size or a degenerate variance prevents testing.
- Report the method, observed sample sizes and p-value. Treat `p < 0.05` as a within-comparison flag. Record the size of the tested family and apply a predeclared multiple-testing policy before making simultaneous claims. Significance is separate from contribution magnitude and causality.

## SQL controls and execution

The trusted data generator owns writes. On the diagnosis path allow read-only access to `fact_orders`, `fact_traffic`, `fact_ad_spend`, `dim_channel`, `dim_region`, `dim_product` and `metric_definitions`. DQ reads `data_refresh_log` through deterministic code. Disable external access when opening the diagnostic connection. Parse against the DuckDB dialect. Permit a single supported `SELECT` and check referenced physical tables and allowed operations across the statement. Reject unsupported syntax and functions.

Cap returned rows at 200 and expose at most 20 previews to model context. Compute aggregates before applying display caps. Use a fresh diagnostic connection per execution, with a five-second timer that calls `conn.interrupt`. Cancel and join the timer before closing the connection so the interrupt cannot leak to another query. Verify on the pinned version that a bounded local cancellation test actually stops execution and returns a typed timeout before six seconds. A row cap and an execution deadline are separate controls.

## Independent evaluation

The evaluator supplies distinct held-out seeds and reads `eval/ground_truth.json` outside the diagnosis runtime. The runtime receives only the observable replay database, request and cutoff. Seed 42 is used for development. Hold out dataset realizations, labels and cases from threshold and prompt tuning. Report isolated and continuous runs separately.

Use target date, metric and monitored scope to match predicted and expected events. Count distinct labeled events for detection precision and recall, and use eligible healthy observations for false-positive rate. S8 must produce no alert. Additional phrasing of a request measures input robustness separately. Measure DQ halt accuracy on S6/S7, attribution direction and top contributors, and deterministic evidence consistency. Log denominators, failed cases and experiment settings.

Run the fixed versus dynamic workflow, semantic context and bounded SQL correction comparisons on identical held-out inputs. Change one factor at a time while holding the model, data, budgets and metrics fixed. Keep the same canonical metric semantics in all experiment variants.

## Slice 1 acceptance

1. **Day 50, 2026-10-20.** The development replay emits a GMV alert, passes DQ, runs read-only diagnostics, attributes the decline using the closed Shapley baseline, ranks `paid_feed` first by channel and retrieves its ad-spend evidence. On this development fixture the traffic effect should explain over 80% of the measured GMV drop. Treat this as a test of the simulated result and report a failure if it does not hold. Verify every reported number and save the JSON and Markdown reports.
2. **Day 80, 2026-11-19.** Submit a manual GMV diagnosis. Confirm the refresh log and actual order partition fail DQ. The graph returns `halted_dq_issue` with verified DQ evidence, null decomposition and no contributors. Assert that no diagnostic SQL or attribution tool runs. Also verify that the scheduled monitor records the DQ block before measuring an anomaly.
