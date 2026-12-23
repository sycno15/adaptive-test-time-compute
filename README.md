# Adaptive Intelligence Research Project

This workspace contains a working adaptive inference project and preliminary experiment for the proposal **Robust Adaptive Test-Time Compute Allocation for Reasoning Language Models Under Distribution Shift**.

## Project map

- [`adaptive_compute/README.md`](adaptive_compute/README.md): staged commands, experiment design, data rules, and outputs.
- [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md): quick start, command reference, current status, and limitations.
- `adaptive_compute/`: dataset preparation, response-bank generation, feature extraction, controller training, validation budget tuning, evaluation, and one-question adaptive inference.
- `configs/default.yaml`: model, datasets, prompt variants, compute actions, pilot size, and output paths.
- `configs/qwen35_4b.yaml`: alternate configuration for the downloaded Qwen3.5-4B checkpoint. It uses separate response-bank, artifact, and result paths, so outputs cannot mix with the existing 27B run.
- `configs/qwen35_4b_overnight.yaml`: larger preliminary run with 300 train/validation questions and held-out dataset/prompt samples, in its own output paths.
- [`results/MODEL_SIZE_CHECK.md`](results/MODEL_SIZE_CHECK.md): DGX disk-space check and informal warm-generation timing comparison.
- [`results/SMOKE_REPORT.md`](results/SMOKE_REPORT.md): corrected Qwen3.5-27B pipeline smoke run.
- [`results/qwen35_4b/SMOKE_REPORT.md`](results/qwen35_4b/SMOKE_REPORT.md): corrected small 4B feasibility run.
- [`results/qwen35_4b_overnight/SMOKE_REPORT.md`](results/qwen35_4b_overnight/SMOKE_REPORT.md): corrected larger 4B preliminary evaluation.
- [`results/qwen35_4b_overnight/BOOTSTRAP_REPORT.md`](results/qwen35_4b_overnight/BOOTSTRAP_REPORT.md): paired, question-clustered bootstrap intervals for the overnight evaluation.
- `analysis/bootstrap_metrics.mjs`: reruns the bootstrap from the exported per-question results without Python dependencies.
- `requirements.txt`: Python dependencies.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md): model and benchmark sources and their listed licenses.
- `adaptive_intelligence_research_proposal.md`: source proposal.

The default config is a small pipeline smoke run. The demonstrated 4B configs use GSM8K and SVAMP, actions 1/2/4/8, and held-out prompt variants. See the guide for running inference and reproducing each stage.

Primary cost is generated tokens; latency and GPU time are also recorded. The controller observes the question and first response only. Ground-truth answers are used to create offline training targets and evaluate policies, never as live controller inputs.

For the recorded DGX run, Qwen3.5-4B weights were stored at `models/Qwen3.5-4B` inside the project folder (about 8.8 GiB on disk). Model files are excluded from this repository; download the checkpoint separately and place it at that path to use `configs/qwen35_4b.yaml`. Controller weights are model-specific. The current feasibility config uses actions 1/2/4/8, one candidate group, and a fixed baseline mixed to the validation target budget. Increase the repeat and held-out sample counts for the full study.

The detached DGX workflow in `scripts/run_4b_overnight.sh` completed. It writes logs and status under `~/Project/logs/`; results go under `results/qwen35_4b_overnight/`.
