# Running the evals

Install the project in your virtual environment with `python -m pip install -e .`. Run commands from this repo's root.

## Live evals

Set `AI_MODEL` and `AI_API_KEY` for your provider. Set `AI_BASE_URL` when using a local server or an OpenAI-compatible provider. [Local Qwen setup](local-qwen.md)

| Provider | `AI_BASE_URL` | API |
| --- | --- | --- |
| OpenAI | Unset | `chat` or `responses` |
| [Gemini](https://aistudio.google.com/docs/openai) | `https://generativelanguage.googleapis.com/v1beta/openai/` | `chat` |
| Local Qwen | `http://127.0.0.1:1234/v1` | `chat` |

Run `python -m llm_data_quality_evals` to call the model using Chat Completions and the candidate prompt.

To prepare the five public cases once, run `python -m llm_data_quality_evals.public_data`. This writes the report to `reports/public/rag-cases.json`. Pass `--dataset` to fetch and scan one dataset on demand. When no report exists, the default run uses the 13 bundled cases.

| Option | Use it to |
| --- | --- |
| `--case AIR-MISSING-001` | Run one alert by ID. |
| `--dataset beijing_pm25` | Fetch one UCI dataset. It also accepts `bike_hourly`. |
| `--cases path/to/cases.json` | Use a specific case file or scan report. |
| `--output reports/candidate.json` | Save scores and raw model replies. |
| `--api responses` | Use a provider's Responses endpoint. |
| `--prompt baseline` | Run the original instructions for a comparison. |

Choose one of `--dataset` and `--cases` per run.

## Compare prompts

Use the same model and case file. Run both commands even if a model reply fails a check.

```text
python -m llm_data_quality_evals --prompt baseline --output reports/baseline.json
python -m llm_data_quality_evals --output reports/candidate.json
python -m llm_data_quality_evals.compare reports/baseline.json reports/candidate.json
```

The comparison lists cases that improved, regressed, or failed both times.

## Scan synthetic orders

```text
python -m llm_data_quality_evals.batch generate reports/batch/orders.csv --rows 10000 --seed 42
python -m llm_data_quality_evals.batch scan reports/batch/orders.csv --output reports/batch/scan.json
python -m llm_data_quality_evals --cases reports/batch/scan.json
```
