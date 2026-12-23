# Qwen3.5-27B smoke run (parser v2)

This was the first pipeline check on the DGX, using the staged Qwen3.5-27B BF16 checkpoint, actions 1/2, and one response group. The controller trained on 8 bank rows and the test covers only 2 unique math problems shown in two prompt formats (4 question/template rows).

| Policy | Rows | Accuracy | Mean generated tokens | Mean generation latency (ms) |
|---|---:|---:|---:|---:|
| Fixed 1 | 4 | 1.00 | 163.5 | 7,060 |
| Fixed 2 | 4 | 0.75 | 352.8 | 15,217 |
| Learned controller | 4 | 1.00 | 233.8 | 10,093 |
| Length heuristic | 4 | 0.75 | 352.8 | 15,217 |
| First-answer heuristic | 4 | 1.00 | 163.5 | 7,060 |
| Offline oracle | 4 | 1.00 | 163.5 | 7,060 |

The live inference check returned 7 for 12 minus 5 in one candidate, with controller overhead below 1 ms. This sample is too small for any performance conclusion.

The report was recomputed with parser v2 after the audit found that parser v1 missed numeric answers on the line after `Final Answer:**`. Three of 48 cached 27B candidate responses were newly parsed. Parser-v1 result exports and the original bank are preserved as `.parser_v1.*` backups.
