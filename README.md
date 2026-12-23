# Adaptive Test-Time Compute Allocation

A research prototype for choosing how many independent answers a language model should generate for a math problem. It compares a learned budget controller with fixed-budget and heuristic baselines under dataset and prompt-format shifts.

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

## Current results

The preliminary 4B run found similar observed accuracy at lower generated-token use for the learned policy compared with fixed-4. The result is based on one cached response group per source question; it does not establish robustness or general superiority. See [`results/qwen35_4b_overnight/evaluation_report.md`](results/qwen35_4b_overnight/evaluation_report.md) and [`results/qwen35_4b_overnight/bootstrap_analysis.md`](results/qwen35_4b_overnight/bootstrap_analysis.md).
