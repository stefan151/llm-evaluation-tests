# LLM Evaluation Tests

Test how a model handles a data-quality alert. The evals check JSON format, severity, and evidence IDs. For public-data alerts, the runner retrieves the relevant requirement and response contract from the MCP server. The grader also checks that the model cites the right requirement.

## Run it

Use Python 3.10 or newer in a virtual environment. The install pulls in the CSV scanner from the [data quality repo](https://github.com/stefan151/data-quality-pytest-tests).

```text
python -m pip install -e .
```

With a running model server, fetch the Beijing dataset and grade the model's replies. [Local Qwen setup](docs/local-qwen.md) · [Run flags](docs/running.md)

```text
python -m llm_data_quality_evals --dataset beijing_pm25
```

To see the model reply on its own, run `python -m llm_alert_workflow examples/pm25_alert.json`. The answer key lives in the eval cases.

Run `python -m unittest discover -s tests` to check the grader and retrieval code offline.

## Results

Qwen passed one of the five public alerts with the baseline prompt and three with the candidate. [Eval report](docs/eval-report.md)
