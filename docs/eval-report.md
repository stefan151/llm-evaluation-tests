# Local Qwen eval report

On December 6, 2026, the baseline prompt passed **1 of 5** public-data alerts and the candidate passed **3 of 5**. The candidate fixed two duplicate-hour cases.

## What ran

- Qwen3 4B Instruct Q4_K_M on an RTX 2060 using llama.cpp b12977, Chat Completions, temperature 0, and a 256-token limit. [Model file](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf)
- Five alerts from full scans of UCI Bike Sharing (17,379 rows) and Beijing PM2.5 (43,824 rows). Each prompt got one reply per case. [Bike Sharing](https://doi.org/10.24432/C5W894) · [Beijing PM2.5](https://doi.org/10.24432/C5JS49)

## Results

| Alert | Expected severity | Baseline | Candidate |
| --- | --- | --- | --- |
| `BIKE-HOUR-001` | `insufficient_evidence` | Fail | Pass |
| `BIKE-TOTAL-001` | `insufficient_evidence` | Fail | Fail |
| `AIR-HOUR-001` | `insufficient_evidence` | Fail | Pass |
| `AIR-MISSING-001` | `high` | Pass | Pass |
| `AIR-RANGE-001` | `insufficient_evidence` | Fail | Fail |

All six failures were severity mismatches. On `BIKE-TOTAL-001`, both prompts returned `low` after checking the two visible rows. The expected rating is `insufficient_evidence` because the alert shows only an excerpt.

## Repeat the run

Prepare the cases once so both prompts see the same inputs. Run both evals even when they report failures. [Local Qwen setup](local-qwen.md)

```text
python -m llm_data_quality_evals.public_data
python -m llm_data_quality_evals --cases reports/public/rag-cases.json --prompt baseline --output reports/baseline.json
python -m llm_data_quality_evals --cases reports/public/rag-cases.json --output reports/candidate.json
python -m llm_data_quality_evals.compare reports/baseline.json reports/candidate.json
```
