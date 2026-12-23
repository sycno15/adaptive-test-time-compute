# Question-clustered bootstrap summary

Input: `results/qwen35_4b_overnight/per_question.jsonl`. 10,000 stratified bootstrap draws with seed 20261219.

Questions are the resampling unit; standard and concise prompt versions stay paired. Dataset strata are resampled separately and averaged equally. Intervals condition on the single cached response group per question; they do not measure generation-seed variance.

## Policy metrics

| Policy | Accuracy (95% CI) | Tokens/question (95% CI) | Unique questions by dataset |
|---|---:|---:|---|
| first_answer_heuristic | 0.755 (0.710, 0.800) | 172.2 (166.0, 178.2) | gsm8k: 100, svamp: 100 |
| first_answer_heuristic_recalibrated | 0.755 (0.708, 0.800) | 172.2 (166.1, 178.3) | gsm8k: 100, svamp: 100 |
| fixed_1 | 0.755 (0.708, 0.800) | 172.2 (166.0, 178.4) | gsm8k: 100, svamp: 100 |
| fixed_2 | 0.758 (0.710, 0.805) | 347.2 (335.4, 359.1) | gsm8k: 100, svamp: 100 |
| fixed_4 | 0.795 (0.750, 0.840) | 713.0 (690.2, 736.4) | gsm8k: 100, svamp: 100 |
| fixed_8 | 0.808 (0.762, 0.850) | 1480.4 (1434.2, 1526.9) | gsm8k: 100, svamp: 100 |
| fixed_matched_budget | 0.795 (0.748, 0.837) | 713.0 (689.3, 736.5) | gsm8k: 100, svamp: 100 |
| learned | 0.788 (0.740, 0.833) | 552.9 (491.7, 615.2) | gsm8k: 100, svamp: 100 |
| learned_recalibrated | 0.785 (0.740, 0.828) | 540.8 (486.4, 597.0) | gsm8k: 100, svamp: 100 |
| length_heuristic | 0.788 (0.742, 0.830) | 609.1 (533.4, 689.1) | gsm8k: 100, svamp: 100 |
| length_heuristic_recalibrated | 0.788 (0.742, 0.833) | 686.7 (598.2, 775.3) | gsm8k: 100, svamp: 100 |
| oracle | 0.837 (0.797, 0.875) | 232.7 (206.8, 261.3) | gsm8k: 100, svamp: 100 |

## Paired policy differences

Positive accuracy favors the first policy; negative token differences mean it uses fewer tokens.

| Comparison | Accuracy difference (95% CI) | Token difference (95% CI) |
|---|---:|---:|
| learned minus fixed_4 | -0.007 (-0.025, 0.007) | -160.2 (-211.0, -108.2) |
| learned_recalibrated minus fixed_4 | -0.010 (-0.025, 0.005) | -172.2 (-214.5, -128.6) |
| length_heuristic minus fixed_4 | -0.007 (-0.030, 0.015) | -103.9 (-174.2, -32.4) |
| first_answer_heuristic minus fixed_1 | 0.000 (0.000, 0.000) | 0.0 (0.0, 0.0) |
| learned minus fixed_1 | 0.033 (0.007, 0.060) | 380.7 (323.5, 439.9) |
| learned_recalibrated minus learned | -0.003 (-0.015, 0.010) | -12.1 (-49.2, 25.6) |

## Prompt-format shift

| Policy | Concise minus standard accuracy (95% CI) |
|---|---:|
| first_answer_heuristic | 0.170 (0.110, 0.230) |
| first_answer_heuristic_recalibrated | 0.170 (0.110, 0.230) |
| fixed_1 | 0.170 (0.115, 0.230) |
| fixed_2 | 0.185 (0.130, 0.240) |
| fixed_4 | 0.140 (0.090, 0.190) |
| fixed_8 | 0.155 (0.105, 0.205) |
| fixed_matched_budget | 0.140 (0.095, 0.190) |
| learned | 0.155 (0.105, 0.205) |
| learned_recalibrated | 0.170 (0.120, 0.220) |
| length_heuristic | 0.175 (0.115, 0.235) |
| length_heuristic_recalibrated | 0.165 (0.115, 0.215) |
| oracle | 0.145 (0.095, 0.195) |
