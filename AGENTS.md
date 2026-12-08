# DataPilot repository instructions

## Mission and data boundary

DataPilot (`Kyle050206/reliable-data-agent`) monitors business metrics and produces verifiable anomaly diagnoses. The first business domain is ecommerce. Use controlled synthetic data exclusively. Former employers' internal data, schemas, metric definitions and proprietary code are prohibited.

## Authorization and change control

- Limit work to the files and outcome authorized for the current task. Review requests are read-only.
- Obtain owner approval before changing core architecture, table grain or keys, canonical metric definitions, frozen contracts or graph state, or the P0/P1 boundary.
- Fix implementation bugs within the approved scope. Record material design changes and update the affected specifications and tests together.

## Authoritative specifications

- [Data specification](docs/DATA_SPEC.md) owns the eight tables, generation rules, anomaly calendar and replay modes.
- [Contracts and evaluation](docs/CONTRACTS_AND_EVAL.md) owns the workflow, contracts, statistical rules, SQL controls, acceptance criteria and milestones.
- [Metric registry](configs/metrics.yaml) owns executable metric formulas and filters. The database's `metric_definitions` table is derived from this file.
- [Project configuration](pyproject.toml) owns the Python floor and pinned direct dependencies.

## Scope

- **P0** includes 90 days, eight DuckDB tables and eight replay scenarios. Include a schedulable MAD monitor and a simple manual entry point, deterministic data quality checks, a semantic layer, bounded read-only SQL, exact three-factor Shapley, dimensional contributions and significance tests. Use one LangGraph workflow with bounded correction, traceable evidence, structured JSON and Markdown reports, a minimal single-page view, isolated evaluation, tests and documentation.
- **P1** includes external dataset migration, Airflow/dbt, advanced forecasting, multi-agent workflows, vector RAG, parallel tools, model routing, complex chat or human-in-the-loop approval, Docker and CI. These require completion of P0 acceptance and owner authorization.

## Analytical and engineering requirements

- Compute all numerical claims in deterministic SQL or Python. Describe observational results as contributions and list unverified hypotheses when the report has substantive findings.
- Bind quantitative claims to executed evidence. The runtime must have no access to held-out labels or evaluation seed configuration.
- Bound SQL execution and return at most 20 preview rows to model context. Keep the execution trace, relevant summary values and evidence identifiers.

## Execution and acceptance

Codex builds the instruction chain at session startup. After the root rules are committed, start a fresh session at the Git root and confirm instruction loading before writing feature code. The first slice pairs the Day 50 paid-feed drop with the Day 80 order refresh delay.

For authorized coding work, state the files, edge cases and acceptance checks before editing. Use Python 3.11 or newer, type annotate public code and document non-obvious behaviour. Cover normal, boundary and failure paths with tests. Report the exact test commands and outcomes.
