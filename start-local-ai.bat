@echo off
setlocal EnableExtensions DisableDelayedExpansion

if not defined LLAMA_SERVER_EXE set "LLAMA_SERVER_EXE=%~dp0..\reports\local-runtime\llama-b12977-vulkan\llama-server.exe"
if not defined QWEN_MODEL_PATH set "QWEN_MODEL_PATH=D:\LLM-Models\unsloth\Qwen3-4B-Instruct-2507-GGUF\Qwen3-4B-Instruct-2507-Q4_K_M.gguf"

if not exist "%LLAMA_SERVER_EXE%" (
    >&2 echo llama-server.exe was not found at "%LLAMA_SERVER_EXE%".
    >&2 echo Set LLAMA_SERVER_EXE to the path of your llama-server.exe.
    exit /b 1
)
if not exist "%QWEN_MODEL_PATH%" (
    >&2 echo The Qwen model was not found at "%QWEN_MODEL_PATH%".
    >&2 echo Set QWEN_MODEL_PATH to the path of your Qwen GGUF file.
    exit /b 1
)

for %%I in ("%LLAMA_SERVER_EXE%") do (
    set "LLAMA_SERVER_EXE=%%~fI"
    set "LLAMA_SERVER_DIR=%%~dpI"
)
for %%I in ("%QWEN_MODEL_PATH%") do set "QWEN_MODEL_PATH=%%~fI"

echo Starting Qwen on http://127.0.0.1:1234/v1. Press Ctrl+C to stop it.
pushd "%LLAMA_SERVER_DIR%" || exit /b 1
"%LLAMA_SERVER_EXE%" -m "%QWEN_MODEL_PATH%" ^
  --host 127.0.0.1 --port 1234 --alias qwen3-4b-instruct-2507 ^
  --ctx-size 8192 --n-gpu-layers 99 --parallel 1 --api-key local-only --no-ui
set "SERVER_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %SERVER_EXIT_CODE%
