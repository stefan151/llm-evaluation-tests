# LLM Evaluation Tests

Test whether an LLM can triage a data-quality alert. For public datasets, the runner scans the CSV, retrieves the matching requirement and JSON contract through MCP, then sends the alert and context to the model. It grades the format, severity, cited rows, and rule citation.

## Run it

Install with Python 3.10 or newer in a virtual environment. This also installs the CSV scanner. [Data quality project](https://github.com/stefan151/data-quality-pytest-tests)

```text
python -m pip install -e .
```

Set `AI_MODEL` and `AI_API_KEY`. Set `AI_BASE_URL` for a custom endpoint. [Local Qwen setup](docs/local-qwen.md) · [Gemini setup](https://aistudio.google.com/docs/openai)

```text
python -m llm_data_quality_evals --dataset beijing_pm25
```

Add `--case AIR-MISSING-001` to run one case or `--output reports/run.json` to save the raw replies and scores. Use `--help` for the other options.

Run `python -m unittest discover -s tests` to check the grader and retrieval code offline.

## Results

Qwen passed 1 of 5 public alerts with the baseline prompt and 3 of 5 with the candidate. [Results and reproduction steps](docs/eval-report.md)
