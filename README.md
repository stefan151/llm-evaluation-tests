# LLM Evaluation Tests

Test whether an LLM can triage a data-quality alert. The runner retrieves the matching rule and JSON contract through MCP, then grades the model's format, severity, and citations.

## Evaluate model triage

Use Python 3.10 or newer in a virtual environment.

```text
python -m pip install -e .
```

Set `AI_MODEL` and `AI_API_KEY` for your model. Set `AI_BASE_URL` for a local server or another compatible endpoint. Supply labeled alerts and their rules for each run.

```text
python -m llm_evaluation --cases path/to/cases.json --rules path/to/rules.json
```

- The cases file is a JSON array or an object with a `cases` array. Each case has an `id`, an `alert`, and `expected` values for `severity`, `evidence_ids`, and `requirement_id`. The alert's `dataset` can be any nonempty name. [Alert contract](src/llm_evaluation/schemas/alert.v1.schema.json)
- The rules file is a JSON array. Each rule has a unique `id`, `check`, `field`, `title`, and `text`. Add `dataset` to scope a rule to one dataset. Omit it to reuse the rule across datasets. `source` is optional.
- `--dataset` filters the supplied labeled cases by name. `--case` runs one case by ID.

## Scan a dataset

Use `scan` to check a table with any column names. It runs all three quality layers by default and prints a JSON report. It runs locally without model credentials.

```text
python -m llm_evaluation scan --dataset orders.csv
python -m llm_evaluation scan --dataset orders.json --layer profile
python -m llm_evaluation scan --dataset inventory.sqlite --table orders --layer duplicates --columns order_id
python -m llm_evaluation scan --dataset https://example.com/api/orders --layer outliers --columns amount
```

| Layer | What it reports |
| --- | --- |
| `profile` | Inferred column types, missing counts, distinct nonmissing counts, up to five distinct samples per column, and min/max for numeric columns. |
| `duplicates` | Groups of matching rows and the number of extra copies. It compares entire rows by default. Use `--columns` to compare a key such as `order_id`. |
| `outliers` | Numeric readings outside the quartile bounds. The bounds extend 1.5 times the interquartile range below the first quartile and above the third quartile. |

Layer descriptions are also available in `scan --help`. [Layer definitions](src/llm_evaluation/data/quality_layers.json)

Use a file path or a URL that returns the data. JSON can be an array of row objects or an object with a `rows` array. Each cell can contain a string, number, boolean, or null. Use `--format csv` or `--format json` if the response provides neither a recognized file extension nor a data content type. Blank text, nulls, and absent JSON fields count as missing. The report numbers data rows starting at 1.

For SQLite, pass the database file and a table or view name. The scan opens the database read-only. For a server database, expose the result of a read-only query through a JSON endpoint or save it as a local JSON or CSV file. The scanner reads one complete result into memory, so for a paginated API provide the combined result when you want whole-dataset counts.

<details>
<summary>Start local Qwen on Windows</summary>

Use the Q4_K_M model and x64 Vulkan build. [Qwen weights](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf) · [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)

```powershell
& '<path-to-llama-server.exe>' -m '<path-to-model.gguf>' `
  --host 127.0.0.1 --port 1234 --alias qwen3-4b-instruct-2507 `
  --ctx-size 4096 --n-gpu-layers 99 --parallel 1 --api-key local-only --no-ui
```

In Windows user environment variables, set `AI_BASE_URL=http://127.0.0.1:1234/v1`, `AI_MODEL=qwen3-4b-instruct-2507`, and `AI_API_KEY=local-only`. Reopen your terminal or IDE after changing them and leave the model server running.

</details>

## Results

Qwen passed 1 of 5 public alerts with the baseline prompt and 3 of 5 with the candidate. [Eval report](EVAL_REPORT.md)
