# Qwen3.5-4B overnight preliminary run (parser v2)

The detached DGX workflow completed on 2026-12-18. It used the project-local Qwen3.5-4B BF16 checkpoint, no optional reasoning channel, a 256-token cap, actions 1/2/4/8, and one candidate group per question. The 1,200 response-bank records contain up to 9,600 candidate responses.

The controller trained on 300 GSM8K questions and tuned policy prices on 300 validation questions. Calibration used 50 questions each from GSM8K and SVAMP. Evaluation used 100 questions from each dataset in both the standard and concise prompts: 400 question/template rows, representing 200 unique questions. The concise template was excluded from controller training and validation.

## Aggregate held-out metrics

| Policy | Accuracy | Mean generated tokens | Mean generation latency (ms) | Parse failure |
|---|---:|---:|---:|---:|
| Fixed 1 | 0.76 | 172.2 | 3,861 | 0.00 |
| Fixed 2 | 0.76 | 347.2 | 7,787 | 0.00 |
| Fixed 4 | 0.80 | 713.0 | 12,084 | 0.00 |
| Fixed 8 | 0.81 | 1,480.4 | 16,607 | 0.00 |
| Fixed matched budget | 0.80 | 713.0 | 12,084 | 0.00 |
| Learned controller | 0.79 | 552.9 | 8,905 | 0.00 |
| Learned, recalibrated | 0.79 | 540.8 | 8,837 | 0.00 |
| Length heuristic | 0.79 | 609.1 | 8,960 | 0.00 |
| First-answer heuristic | 0.76 | 172.2 | 3,861 | 0.00 |
| Offline oracle | 0.84 | 232.7 | 4,671 | 0.00 |

## Dataset and prompt-format slices

| Policy | GSM8K standard | GSM8K concise | SVAMP standard | SVAMP concise |
|---|---:|---:|---:|---:|
| Fixed 1 | 0.47 | 0.73 | 0.87 | 0.95 |
| Fixed 4 | 0.53 | 0.80 | 0.92 | 0.93 |
| Learned controller | 0.51 | 0.78 | 0.91 | 0.95 |
| Learned, recalibrated | 0.48 | 0.80 | 0.92 | 0.94 |
| Offline oracle | 0.58 | 0.85 | 0.95 | 0.97 |

Each slice has 100 rows, but the two prompt rows for each underlying question are correlated. The table is descriptive and does not include uncertainty intervals. GSM8K results are lower than SVAMP results, and the prompt-format shift changes the observed accuracies.

## Parser correction

The first report used parser v1, which missed many answers when the model placed the numeric result on a new line after `Final Answer:**`. Parser v2 searches through the final-answer section, reparsed all cached candidate text, restored 905 previously missing parses from 9,600 candidates, then retrained and reevaluated all three cached runs. Parser-v1 summary files are preserved with `.parser_v1.*`; the original overnight bank backup is `data/response_banks_qwen35_4b_overnight/response_banks.jsonl.parser_v1.bak` on the DGX.

## Interpretation

At the validation target derived from fixed-4, the learned controller used about 553 tokens per question and scored 0.79, versus 713 tokens and 0.80 for fixed-4. It is therefore close in accuracy while spending less compute, but it did not improve accuracy over the fixed baseline. Recalibration did not materially change this result. The simple first-answer heuristic selected the minimum budget in this run and matched fixed-1. The offline oracle uses test outcomes and is not deployable.

This is a preliminary result for one 4B model, one response group per question, and two datasets. It is not a paper-scale study. The complete exported tables are in `summary.json`, `summary.csv`, and `per_question.jsonl`; the DGX run status is `step=complete` in `~/Project/logs/run_4b_preliminary.status`.

The collection code was subsequently corrected to seed each candidate independently; these cached records predate that correction and do not include per-candidate seed metadata. They remain usable as the reported preliminary sample, while exact candidate-level reproducibility requires recollection with the updated code.
