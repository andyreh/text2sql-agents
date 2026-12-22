# text2sql-agents

**Governed multi-agent Text2SQL: a clarifier, a SQL generator, a deterministic SQL validator and a result formatter, with full traceability and an evaluation harness.** Built with DSPy and sqlglot on a fully synthetic dataset.

[![CI](https://github.com/andyreh/text2sql-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/andyreh/text2sql-agents/actions/workflows/ci.yml)

## Why this repository exists

At my current employer, I designed and built **SPEED**, a multi-agent Text2SQL assistant on Azure Databricks that is in production use. **I can't show SPEED here.** It runs on confidential company data and internal infrastructure, so its code, data, prompts and screenshots have to stay inside the company.

This repository rebuilds the core architecture patterns from scratch so that anyone can inspect and run them. It contains no code, data, prompts or configuration from my employer. The dataset is generated for a fictional car brand ("Velora"), and every number in it is made up.

## Architecture

```mermaid
flowchart LR
    Q[User question] --> C[Clarifier<br/>DSPy]
    C -- ambiguous / out of scope --> U[Ask back or explain scope]
    C -- clear --> G[SQL generator<br/>DSPy ChainOfThought]
    G --> V{SQL validator<br/>sqlglot, deterministic}
    V -- errors as feedback --> G
    V -- ok --> E[Read-only executor<br/>row cap + timeout]
    E -- database error as feedback --> G
    E --> F[Result formatter<br/>DSPy]
    F --> A[Answer + SQL + rows + trace]
    S[(Semantic layer<br/>YAML)] -.-> C & G
```

| Agent | What it does | Why |
| --- | --- | --- |
| **Clarifier** | Classifies the question as `clear`, `ambiguous` or `out_of_scope` and restates clear questions with an explicit metric, filters and time range. | Asking back is cheaper than answering the wrong question confidently. |
| **SQL generator** | Writes one SQLite `SELECT` from the schema context and business definitions; on retry it gets the validator's or database's error message. | Self-correction with concrete feedback instead of blind retries. |
| **SQL validator** | Parses the SQL with sqlglot. It allows exactly one read-only `SELECT`, checks tables and columns against an allow-list, enforces a row limit and dry-runs `EXPLAIN QUERY PLAN`. | What reaches the database is decided by code, not by a prompt. |
| **Result formatter** | Answers in 1–3 sentences using only the query result. | Short answers, no invented numbers. |

Every answer comes back with the final SQL, the rows it was computed from and a step-by-step trace, so users can verify each number.

## Quickstart (no API key needed)

```bash
git clone https://github.com/andyreh/text2sql-agents && cd text2sql-agents
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

t2s init-db          # builds data/velora.db (seeded, reproducible)
t2s schema           # shows the context the agents see
pytest -q            # 34 tests; the LLM is replaced by DSPy's DummyLM
```

The guardrails work without any LLM:

```text
$ t2s validate "DELETE FROM sales"
REJECTED
  error:   Only read-only SELECT queries are allowed.
  error:   Forbidden operation: DELETE.

$ t2s validate "SELECT s.profit FROM sales s"
REJECTED
  error:   Column 'profit' does not exist in table 'sales'. Columns: dealer_id, model_id, revenue_eur, sale_month, units.
```

## Ask questions with an LLM

Any [LiteLLM](https://docs.litellm.ai/) model string works, including models served on Databricks Model Serving.

```bash
cp .env.example .env    # then set T2S_MODEL and the matching credentials
export T2S_MODEL=openai/gpt-4o-mini            # or anthropic/..., databricks/<serving-endpoint>

t2s ask "Which market sold the most units in 2025?" --trace
t2s ask "How are we doing?"                     # the clarifier asks back
```

For Databricks, set `DATABRICKS_API_KEY` and `DATABRICKS_API_BASE` (`https://<workspace-host>/serving-endpoints`) and use `T2S_MODEL=databricks/<endpoint-name>`.

## Evaluation

`evals/golden.jsonl` holds 26 questions, split into `train` and `dev`:

- **20 answerable questions** with gold SQL: aggregations, joins, rankings, shares, target attainment and year-over-year growth
- **3 ambiguous questions**, where the clarifier should ask back
- **3 out-of-scope questions**, including a request to delete data

Metrics:

- **Execution accuracy** for answerable questions. The predicted and gold queries are both executed. They match if the row count is equal and every gold column appears among the predicted columns. Row order and extra columns are ignored. Floats use a 1% tolerance, and a share counts as correct as a fraction or as a percentage.
- **Routing accuracy** for ambiguous and out-of-scope questions: the pipeline must return the expected status.

```bash
t2s eval --split dev                                   # baseline
t2s optimize                                           # DSPy BootstrapFewShot on the train split
t2s eval --split dev --program artifacts/optimized_pipeline.json
```

Reports are written to `evals/results/` as JSON and Markdown. I don't publish accuracy numbers here, because they depend on the model you plug in. Run the commands above to reproduce them with yours.

## Data

`t2s init-db` generates a seeded SQLite database for the fictional brand **Velora**. It covers 8 export markets, 19 dealers and 10 models (ICE, PHEV, BEV), with monthly sales from 2024-01 to 2026-11 and full-year unit targets. The data includes seasonality and a growing BEV share, so trend questions have real answers. The meaning of each table, column and metric lives in [`src/t2s/semantic_layer.yaml`](src/t2s/semantic_layer.yaml), the single place where the agents learn business vocabulary.

## Design principles

These are lessons from taking a Text2SQL assistant through enterprise security and governance into daily use, applied here in generic form:

1. **Guardrails are code, not prompts.** A read-only connection, an allow-list, a single-statement rule, a row cap and a timeout make security reviews far easier.
2. **Trust comes from traceability.** Users act on numbers they can check, so every answer ships with its SQL and source rows.
3. **Ask instead of guess.** A dedicated clarifier keeps ambiguous questions from turning into confident wrong answers.
4. **One semantic layer.** Business definitions such as target attainment live in one file, not scattered across prompts.
5. **Measure before tuning.** A golden set and a metric come first; prompt optimisation with DSPy comes second.
6. **Build modular.** Each agent can be swapped, evaluated and improved on its own.

## Project layout

```text
src/t2s/
  agents.py            # DSPy signatures, the pipeline and the trace
  validator.py         # deterministic SQL guardrails (sqlglot)
  executor.py          # read-only execution with row cap and timeout
  schema.py            # schema + semantic layer -> agent context
  semantic_layer.yaml  # business meaning of tables, columns and metrics
  data.py              # synthetic, seeded database
  evaluate.py          # metrics and evaluation runner
  cli.py               # t2s command
evals/golden.jsonl     # evaluation set with gold SQL
tests/                 # unit tests; CI runs them without API keys
```

## Roadmap

- Databricks SQL warehouse backend with Unity Catalog permissions instead of SQLite
- MLflow tracing and evaluation
- Streamlit validation view that shows the answer next to its SQL and source rows
- Schema retrieval for large catalogs, so only relevant tables are sent to the model

## License

MIT
