# LLM Evaluation Tests

Test whether an LLM can triage a data-quality alert. The runner retrieves the matching rule and JSON contract through MCP, then grades the model's format, severity, and citations.

## Run it

Use Python 3.10 or newer in a virtual environment. The install includes the [CSV scanner](https://github.com/stefan151/data-quality-pytest-tests).

```text
python -m pip install -e .
```

Set `AI_MODEL` and `AI_API_KEY` for your model. Set `AI_BASE_URL` for a local server or another compatible endpoint. This command scans the Beijing PM2.5 dataset and evaluates its alerts.

```text
python -m llm_evaluation --dataset beijing_pm25
```

Use `--help` for options. Run `python -m unittest discover -s tests` for offline checks.

The source is in `src/llm_evaluation/`. Start with `__main__.py` for the runner, `rag.py` and `mcp_server.py` for retrieval, or `validator.py` for the reply checks.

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
