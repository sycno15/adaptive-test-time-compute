# Adaptive Test-Time Compute Allocation

A research prototype for choosing how many independent answers a language model should generate for a math problem. It compares a learned budget controller with fixed-budget and heuristic baselines under dataset and prompt-format shifts.

## Explore the recorded experiment

Open [docs/index.html](docs/index.html) in a browser after cloning the repository. It works offline without Python or a GPU. On GitHub, download the HTML file first. Choose a dataset, prompt format, question length and baseline to see how the trade-off changes.

The historical Qwen3.5-4B experiment covered 200 questions with two prompts each.

| Policy | Accuracy | Mean tokens | Mean generation time |
|---|---:|---:|---:|
| Fixed 1 | 75.50% | 172.2 | 3.86 s |
| Learned controller | 78.75% | 552.9 | 8.91 s |
| Fixed 4 | 79.50% | 713.0 | 12.08 s |

The controller used about 22.5% fewer tokens than fixed 4. The observed accuracy gap was −0.75 percentage points. The [paired analysis](results/qwen35_4b_overnight/bootstrap_analysis.md) includes zero in its accuracy interval, so the sample leaves the direction of the difference uncertain.

## Project structure

- [`adaptive_compute/README.md`](adaptive_compute/README.md): experiment design, pipeline commands, and data handling.
- [`docs/project_guide.md`](docs/project_guide.md): quick start and current project status.
- `adaptive_compute/`: dataset preparation, response generation, controller training, evaluation, and single-question inference.
- `configs/`: default smoke, 4B feasibility, and 4B preliminary configurations.
- `results/`: evaluation reports and aggregate metrics. Raw response banks and per-question exports are excluded from Git.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md): upstream model and benchmark sources.
- [`adaptive_intelligence_research_proposal.md`](adaptive_intelligence_research_proposal.md): source proposal.

## Quick start

The CLI runs a local checkpoint. For the recorded Qwen3.5-4B setup, install the Python dependencies, download the weights separately to `models/Qwen3.5-4B`, and run from the project root:

```bash
python -m pip install -r requirements.txt
hf download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B
python -m adaptive_compute run --config configs/qwen35_4b_feasibility.yaml
python -m adaptive_compute infer \
  --config configs/qwen35_4b_feasibility.yaml \
  --template standard \
  --question "A store has 12 apples and sells 5. How many remain?"
```

The weights, response banks, and trained controller artifacts are intentionally not stored in this repository. See the project guide for setup and experiment commands.

## Reproducing the comparison

The archived results used batched sampling and lexical tie breaks. Current training, evaluation and inference use the first sampled answer among tied winners. For an existing response bank, run `train` and then `evaluate --calibration` with the same configuration to apply the new voting rule. Archive previous outputs first if you want to keep them. New collections record individual seeds. Inference reports the vote counts and flags older controllers with `controller_training_rule: legacy`.

To rebuild the standalone dashboard from the historical summary, run `node analysis/build_dashboard.mjs`. The builder weights each quartile by its sample count and excludes the separately reported equal-weight averages.

The preliminary 4B run found similar observed accuracy at lower generated-token use for the learned policy compared with fixed-4. The result is based on one cached response group per source question; it does not establish robustness or general superiority. See [`results/qwen35_4b_overnight/evaluation_report.md`](results/qwen35_4b_overnight/evaluation_report.md) and [`results/qwen35_4b_overnight/bootstrap_analysis.md`](results/qwen35_4b_overnight/bootstrap_analysis.md).
