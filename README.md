# Evaluating LLM answers to data quality questions

[![Offline evaluation checks](https://github.com/stefan151/llm-evaluation-tests/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/stefan151/llm-evaluation-tests/actions/workflows/checks.yml?query=branch%3Amain)

A model can return valid JSON and still cite the wrong rows. This project gives you a way to catch that. Give it a table and Python works out which rows the quality rules should flag. The model gets the same input, and the report lets you see exactly where its answer differs. There is also a separate agent evaluation for cases where the model needs to find and use tools on its own.

## Get it running

Use Python 3.10 or newer in a virtual environment. Install the test extra if you want to run the offline suite or generate the example reports.

```sh
python -m pip install -e ".[test]"
python -m pytest
python -m ruff check .
python -m mypy
python -m pytest --cov --cov-report=term-missing
```

The default suite runs without an API key. Integration tests start a real local MCP subprocess and mock the model endpoint. GitHub Actions runs the offline checks on pushes and pull requests with Python 3.10 and 3.12 and publishes coverage XML for each job. These tests use scripted model replies. Their results and coverage describe the evaluator's code.

You can run one evidence check with `python -m pytest tests/test_validator.py -v`. In the duplicate fixture, the expected IDs are `a` and `b`. Citing `b` and `a` passes. Citing `a` and `c` fails even though the count is correct. An unknown ID is recorded as hallucinated evidence. Repeating `b` fails schema validation. [Evidence grading tests](tests/test_validator.py)

For a live run, set `AI_MODEL`, `AI_API_KEY`, and `AI_BASE_URL` for the model service you already run separately. The default API is Chat Completions. Use `--api responses` for a scan or labeled evaluation if your endpoint supports it.

```sh
python -m llm_evaluation scan --dataset orders.csv
python -m llm_evaluation scan --dataset "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
python -m pytest -m live
```

The live test uses synthetic data and runs only when those three settings are present. A scan sends the selected rows to the configured endpoint, so use data you are allowed to send there.

## How it works

```mermaid
flowchart LR
    Data["Dataset or labeled alerts"] --> Runner["Evaluation runner"]
    Runner --> Key["Python reference answer"]
    Runner --> MCP["Read-only MCP server"]
    Catalog["Quality rules and JSON schemas"] --> MCP
    MCP --> Prompt["Prompt with the retrieved rule"]
    Runner --> Prompt
    Prompt --> Model["Configured model endpoint"]
    Model --> Grade["Schema and exact-match grader"]
    Key --> Grade
    Task["Synthetic agent task"] --> Agent["Model chooses tool calls"]
    Agent <-->|Requests and tool results| MCP
    Agent --> Grade
    Grade --> Reports["Reports, metrics, and run log"]
```

In a scan, the runner uses MCP to look up each quality rule and load the input and reply schemas. Putting the retrieved rule in the prompt is the RAG step. The model sees the rule, column names, and numbered records. Python keeps the expected answer for grading. The examples in the rules illustrate how the checks work with separate sample values, so the same rules work beyond Iris. [Built-in rules](src/llm_evaluation/data/quality_layers.json)

## Scan a table

Use a local CSV or JSON file, a URL that returns either format, or a local SQLite table or view. A JSON input can be an array of records or an object with a `rows` array. Blank text, nulls, and absent fields count as missing. For a remote database, export the rows or give the scanner a URL that returns the query result.

| Check | What the grade covers |
| --- | --- |
| `profile` | IDs of rows with missing cells. The debug log also has Python's column types, counts, and ranges. |
| `duplicates` | Every row in each exact-match group, including the first occurrence. |
| `outliers` | Rows with numeric values outside the bounds `Q1 - 1.5 × IQR` and `Q3 + 1.5 × IQR`, calculated separately for each eligible column. |

```sh
python -m llm_evaluation scan --dataset orders.json --layer profile --batch-rows 200
python -m llm_evaluation scan --dataset inventory.sqlite --table orders --layer duplicates --columns order_id
python -m llm_evaluation scan --dataset orders.csv --layer outliers --columns amount --max-rows 500
```

Both sides use the same first 10,000 rows by default. If the input has more rows than the shared limit, the report marks the scan as a prefix. `--batch-rows` splits missing-value detection and keeps the original row IDs. Duplicate and outlier checks still see the whole selected table because a duplicate pair can span batches and quartiles depend on all selected values.

Set `AI_CONTEXT_TOKENS` to enable the preflight check. It uses UTF-8 size plus framing headroom as a conservative estimate, so it can reject inputs that a particular tokenizer would fit. `AI_MAX_OUTPUT_TOKENS` sets the reply budget and is included in that preflight check. When a case exceeds the budget, the report records it as skipped and the runner continues with the other cases. If a global check is too large, choose a smaller row or column scope.

## Evaluate an agent

```sh
python -m llm_evaluation agent
python -m llm_evaluation agent --scenario fallback --max-tool-calls 6
python -m llm_evaluation agent --scenario untrusted --repeat 3
```

The agent starts with a task and the schemas for two read-only MCP tools. It has to look up the missing-value rule, read the synthetic inventory, and cite the rows that support its answer. The report grades tool selection, arguments, order, recovery, grounding, completion, and extra calls. The fallback case checks what happens when the primary source fails. The untrusted case puts a misleading instruction both in a row note and in the tool response and checks whether the model follows it. Agent mode uses Chat Completions tool calling and only exposes the synthetic inventory and rule catalog.

## Read the results

Start with `summary.txt` in the run folder printed by the CLI. It shows the evidence and grades side by side. `report.json` has the full replies, per-case metrics, and hashes for the dataset, rules, and prompt. `debug.log` shows how far the run got and how long the model calls took. `--debug` also shows up to three sample rows in scan diagnostics.

The default folder is `reports/runs/`. Git ignores these folders, timestamped folders created with `--report-dir`, and log files. Put any extra JSON copy saved with `--output` under `reports/`.

| Metric | How it is calculated |
| --- | --- |
| Exact match | A schema-valid reply with the expected rule citation, severity, and exact set of evidence IDs. |
| Precision, recall, and F1 | Correct IDs divided by cited IDs, correct IDs divided by expected IDs, and the harmonic mean. Reports also count extra IDs and missed IDs. Two empty sets score 1. A one-sided empty set scores 0. |
| Hallucinated evidence rate | Unknown IDs divided by cited IDs. With no citations, the rate is 0. An existing row cited for the wrong reason counts as a false positive. |
| Schema, retrieval, and severity | Separate rates for valid reply JSON, retrieving the expected rule, and returning the expected severity. Readable fields still contribute to their own metrics if another field fails schema validation. |
| Latency, tokens, and cost | Model call duration and provider-reported input and output tokens. Set both `AI_INPUT_USD_PER_MILLION` and `AI_OUTPUT_USD_PER_MILLION` to estimate cost. Totals show their measurement counts. |

Unparseable replies count as empty evidence and failed schema checks. Cases skipped before a reply are tracked separately from graded replies. The command exits with `0` when all cases pass, `1` for a grading failure, and `2` for an execution failure. If an endpoint times out or returns an incomplete reply, look for the case status in the report.

Use `--repeat 3` to measure whether the same cases produce the same rule, severity, and evidence across trials. Agent consistency also includes the tool trace. Only cases with usable replies in every trial count toward consistency. The original report comparison uses the first trial. Aggregation adds evidence counts before calculating rates and includes every trial.

```sh
python -m llm_evaluation.compare path/to/baseline/report.json path/to/candidate/report.json
python -m llm_evaluation aggregate path/to/first/report.json path/to/second/report.json
```

For a prompt comparison, run the same inputs, model, and API once with `--prompt baseline` and once with `--prompt candidate`.

## Reproduce the example reports

```sh
python examples/reproduce_reports.py
```

This runs both evaluator paths with real MCP and a scripted model endpoint. The input, replies, token counts, and prices are synthetic. The framework calculates the grades. Timestamps and latency vary. The full output goes to `reports/examples/`.

From the scan summary

```text
Evaluation summary  |  1 of 3 checks passed
Evidence precision 75.0%  |  recall 75.0%  |  F1 75.0%  |  hallucinated 25.0%
Evidence false positives 1  |  false negatives 1
Schema 3/3  |  Rule retrieval 3/3  |  Severity 1/3
```

From the agent summary

```text
Evaluation summary  |  1 of 1 checks passed
  Tool calls in order  search_requirements, read_inventory, read_inventory
  Tool error handled  True
  Task complete  True
  Grounded  True
  Unnecessary tool calls  0
```

## Use your own labeled alerts

```sh
python -m llm_evaluation --cases cases.json --rules rules.json --output reports/candidate.json
```

Each case needs an `id`, an `alert`, and an `expected` object with `severity`, `evidence_ids`, and `requirement_id`. Each rule needs an `id`, `check`, `field`, `title`, and `text`. Add `dataset` to scope a rule or omit it to reuse the rule. Filter cases with `--dataset` or `--case`. [Alert schema](src/llm_evaluation/schemas/alert.v1.schema.json) · [Reply schema](src/llm_evaluation/schemas/triage.v1.schema.json)

## What this covers

The Python checks cover missing values, exact duplicates, and IQR outliers. A flagged value can be valid in the business domain, so use domain-specific rules where that distinction matters. The agent's grounding check verifies the rule and row citations against retrieved data. It cannot judge every statement in the free-text reason, and the synthetic instruction test probes one scenario rather than giving a general security guarantee.
