# Local Qwen eval report

I ran the five public alerts on December 6, 2026. I reproduced the same results with the standalone eval command below. The baseline passed **1 of 5** and the candidate passed **3 of 5**. Both prompts got the missing-reading alert right. The candidate improved on two duplicate-hour alerts and still underestimated the uncertainty in two excerpts.

## What ran

- Qwen3 4B Instruct Q4_K_M on an RTX 2060 using llama.cpp b12977, Chat Completions, temperature 0, and a 256-token limit. [Model file](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf)
- Five alerts from full scans of UCI Bike Sharing (17,379 rows) and Beijing PM2.5 (43,824 rows). Each prompt got one reply per case. [Bike Sharing](https://doi.org/10.24432/C5W894) · [Beijing PM2.5](https://doi.org/10.24432/C5JS49)
- The workflow fetched the rule through MCP and sent the alert to the model. The grader checked severity, evidence, and rule citation. [Original workflow revision](https://github.com/stefan151/llm-evaluation-tests/commit/a84c1215d99569e5e3bd7025d676c3abd394cc91)

## Results

| Alert | Expected severity | Baseline | Candidate |
| --- | --- | --- | --- |
| `BIKE-HOUR-001` | `insufficient_evidence` | Fail | Pass |
| `BIKE-TOTAL-001` | `insufficient_evidence` | Fail | Fail |
| `AIR-HOUR-001` | `insufficient_evidence` | Fail | Pass |
| `AIR-MISSING-001` | `high` | Pass | Pass |
| `AIR-RANGE-001` | `insufficient_evidence` | Fail | Fail |

For `AIR-MISSING-001`, the candidate cited the two rows with null readings, `r000001` and `r000002`. For `BIKE-TOTAL-001`, both replies correctly added the values in the two visible rows and then assigned `low`. The case shows only an excerpt. The expected `insufficient_evidence` rating reflects the rest of the dataset being unseen.

All six failures in this run were severity mismatches. I'd add more clean excerpts to test where the model still jumps to `low`. This run measures these five cases once per prompt. [Earlier experiment on the bundled alerts](prompt-experiment.md)

## Repeat the run

Install this project and start a model server. [Live setup](running.md#live-evals)

```text
python -m llm_data_quality_evals.public_data
python -m llm_data_quality_evals --prompt baseline --output reports/baseline.json
python -m llm_data_quality_evals --output reports/candidate.json
python -m llm_data_quality_evals.compare reports/baseline.json reports/candidate.json
```
