# Qwen3.5-4B feasibility run (parser v2)

DGX checkpoint: `models/Qwen3.5-4B` in the project directory (BF16). Optional reasoning mode was disabled, generation was capped at 256 new tokens, actions were 1/2/4/8, and each question used one response group of up to eight candidates.

The run used 40 GSM8K train and 40 validation questions, held out the concise prompt, reserved five calibration questions per dataset, and evaluated five questions each from GSM8K and SVAMP in two prompt formats. That is 20 question/template rows but only 10 unique math questions.

## Corrected metrics

| Policy | Accuracy | Mean generated tokens | Mean measured latency (ms) |
|---|---:|---:|---:|
| Fixed 1 | 0.80 | 176.7 | 3,950 |
| Fixed 2 | 0.80 | 350.4 | 7,834 |
| Fixed 4 | 0.90 | 740.4 | 12,401 |
| Fixed 8 | 0.90 | 1,562.8 | 17,230 |
| Learned controller | 0.90 | 473.0 | 8,489 |
| Learned, recalibrated | 0.95 | 774.4 | 11,288 |
| Length heuristic | 0.85 | 702.4 | 10,192 |
| First-answer heuristic | 0.80 | 176.7 | 3,950 |
| Offline oracle | 0.95 | 306.7 | 5,527 |

An audit found that parser v1 did not read numeric answers on the line after `Final Answer:**`. Parser v2 searches the full final-answer section, reparsed all saved responses, restored 64 answers from 960 candidate texts in this pilot, and retrained the controller. Previous parser-v1 outputs remain in files ending `.parser_v1.*`; the raw response bank is backed up with `.parser_v1.bak` on the DGX.

These results remain a pipeline check, not evidence for a research claim. The 20 prompt-expanded rows are correlated and represent only 10 distinct questions. The corrected fixed-4 and learned accuracies tie at 0.90 in this tiny sample; recalibrated learned is 0.95 while spending slightly more than fixed-4. The offline oracle is not deployable.

The full tables are in `summary.json` and `per_question.jsonl`. The larger preliminary run is reported in `results/qwen35_4b_overnight/evaluation_report.md`.
