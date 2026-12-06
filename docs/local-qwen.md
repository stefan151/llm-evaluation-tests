# Run Qwen locally

I ran this on Windows with an RTX 2060 and 6 GB of VRAM, using Qwen3 4B Instruct Q4_K_M and the x64 Vulkan build of llama.cpp. [Model file](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf) · [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)

Replace the two paths and leave the server running.

```powershell
& '<path-to-llama-server.exe>' -m '<path-to-model.gguf>' `
  --host 127.0.0.1 --port 1234 --alias qwen3-4b-instruct-2507 `
  --ctx-size 4096 --n-gpu-layers 99 --parallel 1 --api-key local-only --no-ui
```

Set these under **Edit environment variables for your account → User variables**, then restart your terminal or IDE once.

| Variable | Value |
| --- | --- |
| `AI_BASE_URL` | `http://127.0.0.1:1234/v1` |
| `AI_MODEL` | `qwen3-4b-instruct-2507` |
| `AI_API_KEY` | `local-only` |

`local-only` is the token supplied to the local server in the command above. Run the example from the [workflow README](../README.md#run-it).
