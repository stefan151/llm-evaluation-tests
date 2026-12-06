# Prompt experiment

I wanted to see if Qwen would abstain when an alert showed too little evidence. The first candidate added that instruction. The follow-up also told Qwen to return bare JSON.

## Measured results

Both runs used the same 13 [curated alerts](../src/llm_data_quality_evals/data/alerts.json), Qwen2.5-1.5B-Instruct Q4_K_M, llama.cpp b12842, temperature 0, and a 256-token limit. Each prompt got one reply per case. [Model weights](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_k_m.gguf) · [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12842)

| Run | Prompt | Bare JSON | All checks passed |
| --- | --- | ---: | ---: |
| [Initial run](https://github.com/stefan151/llm-data-quality-evals/actions/runs/47407626929) | Baseline | 8/13 | 1/13 |
| Initial run | Evidence coverage | 0/13 | 0/13 |
| [Follow-up](https://github.com/stefan151/llm-data-quality-evals/actions/runs/47415478969) | Baseline | 8/13 | 3/13 |
| Follow-up | Evidence coverage + bare JSON | 13/13 | 4/13 |

## A failure worth keeping

In the first run, the baseline got `duplicate_pair` right inside a Markdown code fence. The parser rejected the wrapper. I kept the exact reply in [a regression test](../tests/test_grading.py). In the follow-up, the refined prompt returned bare JSON for all 13 cases. Two cases became passes, and `duplicate_pair` regressed to `low` with no citations.

All three insufficient-evidence cases still failed. One reply even described the lack of evidence while returning `low`. Another reply passed the automated checks and wrongly called a valid zero missing. I check those explanations by hand.

The baseline's full-pass count changed between runs. I'd repeat the comparison and add unseen alerts before drawing a broader conclusion. [Run the comparison](running.md#compare-prompts).
