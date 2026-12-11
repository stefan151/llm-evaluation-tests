# LLM Evaluation Tests

Give this project a dataset and it checks how well a language model can find missing values, duplicate rows, and numeric outliers. Python calculates the reference answers from the data you supply. The model gets the same rows and a rule that explains what to look for, then Python grades the reply.

## Run your first evaluation

From the repository, install the project in a Python 3.10 or newer virtual environment.

```sh
python -m pip install -e .
```

Run your model service independently, then set `AI_MODEL`, `AI_API_KEY`, and `AI_BASE_URL` in the evaluation terminal so the CLI can connect to it. The CLI uses Chat Completions by default. Use `--api responses` if your endpoint supports the Responses API.

Try it with a CSV you already have, or use the public Iris dataset.

```sh
python -m llm_evaluation scan --dataset orders.csv
python -m llm_evaluation scan --dataset "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
```

The same rules apply to both inputs. The scanner reads the columns from the table you give it, and the worked examples in the rule catalog illustrate the method with separate sample values. [Built-in quality rules](src/llm_evaluation/data/quality_layers.json)

## What happens during a scan

1. **Python reads the table and builds the answer key.** It calculates which rows each rule should flag. Python and the model use the same rows and columns, with a shared limit of 10,000 rows. Row IDs start at `1` for the first data row.
2. **The runner looks up the rule through MCP.** Each evaluation starts a local Model Context Protocol (MCP) subprocess and closes it when the lookup finishes. The subprocess supplies the rule and the JSON contracts. Adding the retrieved rule to the model prompt is the retrieval-augmented generation (RAG) step. [Input contract](src/llm_evaluation/schemas/alert.v1.schema.json) · [Reply contract](src/llm_evaluation/schemas/triage.v1.schema.json)
3. **The model checks the table.** Each selected check gets one request with its rule, the column names, and all selected rows. Each row carries an ID so the model can cite it. The default `candidate` prompt explains the row layout and asks for a JSON reply with `requirement_id`, `severity`, `evidence_ids`, and `reason`. Python keeps its calculations and expected IDs in the local grader.
4. **Python grades the reply.** It checks the JSON format, then compares the cited rule, severity, and exact set of row IDs with the answer key. The reports show why a reply received its grade.

The complete table and the model's reply need to fit the endpoint's context window. Use `--max-rows` to lower the limit for both sides or `--columns` to focus on specific fields.

## Choose a dataset and checks

The scanner accepts local CSV and JSON files, URLs that return CSV or JSON, and local SQLite tables or views. JSON can be an array of record objects or an object with a `rows` array. Cells can contain strings, numbers, booleans, or null. Blank text, nulls, and absent JSON fields count as missing. For a remote database or paginated API, export the records or provide a query result in a single CSV or JSON response.

The scan runs all three checks by default. Use `--layer` to run one at a time.

| Check | What it looks for |
| --- | --- |
| `profile` | Grades whether the model finds rows with missing cells. Python also records column types, missing and distinct counts, and numeric ranges in the debug log. |
| `duplicates` | Finds exact matches across all selected columns. Every row in a matching group counts, including its first occurrence. |
| `outliers` | Checks each eligible numeric column separately. It flags values strictly below `Q1 - 1.5 × IQR` or above `Q3 + 1.5 × IQR`, where IQR is `Q3 - Q1`. |

```sh
python -m llm_evaluation scan --dataset orders.json --layer profile
python -m llm_evaluation scan --dataset orders.csv --layer outliers --columns amount --max-rows 500
python -m llm_evaluation scan --dataset inventory.sqlite --table orders --layer duplicates --columns order_id
```

Use `--format csv` or `--format json` when the input format cannot be inferred. SQLite connections open in read-only mode. For the full list of options, run `python -m llm_evaluation scan --help`.

## See why a check passed or failed

The CLI prints the location of a timestamped run folder under `reports/runs/`, relative to where you ran the command. Open `summary.txt` first.

| File | What you'll find |
| --- | --- |
| `summary.txt` | Pass/fail by check, reply format errors, what Python expected, and what the model returned. Failed checks show missing and unexpected row IDs, with Python's matching groups or outlier bounds where applicable. If the run stops early, this file shows the error. |
| `report.json` | The raw model replies and grading differences from a completed run, including runs with failed checks. |
| `debug.log` | The execution trace, including dataset parsing, Python's counts and cutoffs, MCP lookups, model response times, and grading details. |

Add `--debug` to mirror diagnostics in the terminal and include up to three sample rows from a scan. Use `--report-dir` to choose another folder for run files. Git ignores the `reports/` directory, generated run folders, and `.log` files. Scan JSON goes to stdout, and the run path and diagnostics go to stderr.

A run exits with `0` when all checks pass, `1` when a model reply fails grading, or `2` for a handled run error such as a missing file or unreachable endpoint.

## Compare the two prompts

Run the same scan with `--prompt baseline` and `--prompt candidate`. Keep the model, API, dataset, selected checks, and row limit the same. Use the `report.json` in each run folder and pass the baseline path first to see which checks improved or regressed.

```sh
python -m llm_evaluation.compare "path/to/baseline/report.json" "path/to/candidate/report.json"
```

## Evaluate your own labeled alerts

Use labeled alerts when you already know the expected outcome and want to check how the model handles specific examples.

```sh
python -m llm_evaluation --cases cases.json --rules rules.json
```

- `cases.json` is an array of cases or an object with a `cases` array. Each case has an `id`, an `alert`, and an `expected` object with `severity`, `evidence_ids`, and `requirement_id`. [Alert format](src/llm_evaluation/schemas/alert.v1.schema.json)
- `rules.json` is an array of rules with a unique `id`, `check`, `field`, `title`, and `text`. Set `dataset` to scope a rule to a single dataset. Rules without `dataset` can be reused across inputs. `source` is optional.
- Use `--dataset` to filter cases by dataset name or `--case` to run a single case by ID. Use `--output` to write an extra copy of the JSON results. Save that copy under `reports/` so Git ignores it.
