# LLM Alert Workflow

Give it a small data-quality alert and it asks a model for a severity, an explanation, and the rows that support the answer. For a public dataset, it looks up the rule and JSON contract through MCP before making the model call.

## Run it

Use Python 3.10 or newer in a virtual environment. From this repo, install the project and try the PM2.5 alert.

```text
python -m pip install -e .
python -m llm_alert_workflow examples/pm25_alert.json
```

Set `AI_BASE_URL`, `AI_MODEL`, and `AI_API_KEY` in your environment before running the example. Use `--api responses` for a provider that uses the Responses endpoint. [Local Qwen setup](docs/local-qwen.md)

The example shows two missing PM2.5 readings. The program prints the raw reply so you can see which rows and rule the model cites.

## Where to look

- [`public_data.py`](src/llm_alert_workflow/public_data.py) reads and scans the UCI data.
- [`rag.py`](src/llm_alert_workflow/rag.py) looks up the rule through MCP and builds the prompt.
- [`provider.py`](src/llm_alert_workflow/provider.py) sends the request and returns the reply.

The answer keys and pytest checks are in the [QA repo](https://github.com/stefan151/llm-qa-evals). [Eval report](https://github.com/stefan151/llm-qa-evals/blob/main/docs/eval-report.md)
