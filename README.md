# Evaluating LLM answers to data quality questions

[![Offline evaluation checks](https://github.com/stefan151/llm-evaluation-tests/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/stefan151/llm-evaluation-tests/actions/workflows/checks.yml?query=branch%3Amain)

A model flags two orders as duplicates. Its JSON is valid and the count is right. Did it cite the right two orders?

This evaluator gives Python and the model the same table. Python computes the expected rows locally. The model receives the numbered records and a rule retrieved through MCP. The grader compares the reply with the rule ID, severity and exact set of affected rows.

**[35 offline tests passed](https://github.com/stefan151/llm-evaluation-tests/actions/runs/49801962103)** on Python 3.10 and 3.12 on 16 December 2026. Combined statement and branch coverage was **87.8%** for `llm_evaluation`. These numbers describe the evaluator. The tests use scripted model replies, so the run provides no estimate of live model accuracy.

## Try the grader without an API key

Use a Python 3.10 or newer virtual environment. Run from the repository root.

```sh
python -m pip install -e ".[test]"
python -m unittest discover -s tests -p "test_validator.py" -v
python -m unittest discover -s tests
```

In the [duplicate fixture](tests/test_validator.py), the visible IDs are `a`, `b` and `c`. The expected pair is `a` and `b`. With the same correct rule and severity, the grader makes these distinctions.

| Cited IDs | Result | Reason |
| --- | --- | --- |
| `["b", "a"]` | Pass | Citation order is irrelevant. |
| `["a", "c"]` | Fail | The count is right, but the second row is wrong. |
| `["a", "invented"]` | Fail | The reply cites an unknown row and misses `b`. |
| `["a", "b", "b"]` | Fail | The JSON schema requires unique citations. |

The [comparison tests](tests/test_compare.py) cover a less obvious failure. Two prompts can have the same pass rate while fixing one case and breaking another. The comparison reports those cases by ID.

## Architecture and test strategy

1. **Prepare the evidence.** [The scanner](src/llm_evaluation/scan.py) selects rows and columns. [Python checks](src/llm_evaluation/quality.py) produce the answer key. The first data row has ID `1`.
2. **Retrieve a rule.** [The MCP client](src/llm_evaluation/rag.py) reads the [alert](src/llm_evaluation/schemas/alert.v1.schema.json) and [reply](src/llm_evaluation/schemas/triage.v1.schema.json) contracts from a local subprocess and searches the [rule catalog](src/llm_evaluation/data/quality_layers.json). The runner stops before a model call if the retrieved rule ID differs from the expected one.
3. **Build the prompt.** The retrieval-augmented generation (RAG) step adds the rule to the prompt. [The runner](src/llm_evaluation/runner.py) sends each check separately and keeps the answer key local.
4. **Grade and diagnose.** [The validator](src/llm_evaluation/validator.py) rejects duplicate JSON keys and schema violations, then checks severity, rule citation and evidence. It requires a nonblank reason and leaves the meaning of that explanation for human review.

[Integration tests](tests/test_quality_scan.py) exercise the CLI, a real MCP subprocess and a simulated model HTTP endpoint. [Tool tests](tests/test_rag.py) also send invalid limits to an in-process MCP server and retry in the same session. The test client chooses the calls. Testing whether an autonomous agent chooses the right tool is outside this suite.

## Run a live scan

Set `AI_MODEL`, `AI_API_KEY` and `AI_BASE_URL` in your shell for a compatible endpoint. Chat Completions is the default. Pass `--api responses` for a service that supports the Responses API. Live calls can incur charges and transmit the selected rows. Use public or synthetic data.

```sh
python -m llm_evaluation scan --dataset "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv" --max-rows 20
python -m llm_evaluation scan --help
```

The scanner accepts local CSV and JSON files, URLs returning either format, and read-only SQLite tables or views. JSON can be an array of records or an object with a `rows` array. Use `--format csv` or `--format json` when detection is ambiguous.

| Layer | Expected evidence |
| --- | --- |
| `profile` | Rows with a blank, null or absent field. |
| `duplicates` | Every row in an exact match across the selected columns, including the first occurrence. |
| `outliers` | Rows outside the inclusive bounds `Q1 - 1.5 × IQR` and `Q3 + 1.5 × IQR` in any eligible numeric column. |

The default scan runs all three checks. Each request must fit the model’s context window. Both sides use the first 10,000 rows at most. Narrowing the input can change duplicate groups and quartiles.

```sh
python -m llm_evaluation scan --dataset orders.json --layer profile
python -m llm_evaluation scan --dataset orders.csv --layer outliers --columns amount --max-rows 500
python -m llm_evaluation scan --dataset inventory.sqlite --table orders --layer duplicates --columns order_id
```

## Read a run and compare prompts

Open `summary.txt` in the timestamped folder printed by the CLI. It shows expected and cited rows, missed evidence and extra IDs. Completed runs include `report.json` with raw replies. The log records parsing, retrieval and timing. The `--debug` flag also prints sample rows. Keep all three files under the ignored `reports/` directory.

Exit code `0` means all checks passed, `1` means at least one reply failed grading and `2` indicates a handled execution error. A timeout or truncated response needs separate investigation from a wrong answer.

Repeat the same scan with `--prompt baseline` and `--prompt candidate`. Keep the model, API, selected rows and rules constant. Pass the two completed reports in that order.

```sh
python -m llm_evaluation.compare path/to/baseline/report.json path/to/candidate/report.json
```

For [labeled alerts](tests/eval_examples.py), supply a cases file and a rules file instead of a table.

```sh
python -m llm_evaluation --cases cases.json --rules rules.json --output reports/candidate.json
```

Each case needs `id`, `alert` and an `expected` object with `severity`, `evidence_ids` and `requirement_id`. Each rule needs `id`, `check`, `field`, `title` and `text`. Set `dataset` on a rule to restrict its scope. Use `--case` or `--dataset` to select cases.

## Repeat the CI checks

```sh
python -m pip check
python -m ruff check .
python -m mypy
python -m coverage run -m unittest discover -s tests
python -m coverage report -m
```

[GitHub Actions](.github/workflows/checks.yml) publishes a coverage table in each job summary. Coverage measures the test process, including the in-process MCP server. Code executed only in a separate subprocess is outside that measurement.
