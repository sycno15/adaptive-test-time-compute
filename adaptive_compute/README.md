# Adaptive Test-Time Compute Allocation

Research scaffold for measuring whether a lightweight controller can choose an inference budget for mathematical reasoning questions, and how that policy transfers under controlled shifts.

## Scope

- One fixed open-weight causal language model; no fine-tuning.
- Independent sampled responses aggregated by normalized majority vote.
- Actions are total candidate counts (default `1,2,4,8`).
- Policies: fixed budgets, a validation-matched randomized fixed-budget mixture, question-length heuristic, first-response parse heuristic, learned MLP controller, and an offline oracle.
- Cost-aware policy selection against a validation-set average generated-token budget.
- Evaluation by in-distribution split, difficulty-prevalence reweighting, cross-dataset transfer, and controlled prompt templates.
- Response bank is cached once and reused for controller training and evaluation.

## Environment

The DGX project root is `~/Project`. The completed 4B experiment uses the checkpoint at `models/Qwen3.5-4B` within that root, with project data, artifacts, logs, and results kept under `~/Project`. Use the explicit 4B configs below for the demonstrated workflow.

The DGX virtual environment used for the recorded run is `.venv`. To create it on a fresh setup:

```bash
cd ~/Project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Staged run

1. Inspect and edit `configs/default.yaml`. Keep the pilot small first.
2. Prepare dataset records:

   ```bash
   python -m adaptive_compute prepare --config configs/default.yaml
   ```

3. Generate and cache candidate banks for the configured train, validation, and test questions:

   ```bash
   python -m adaptive_compute collect --config configs/default.yaml
   ```

4. Fit controllers and choose budget prices on validation only:

   ```bash
   python -m adaptive_compute train --config configs/default.yaml
   ```

5. Evaluate the frozen policies and export tables:

   ```bash
   python -m adaptive_compute evaluate --config configs/default.yaml
   ```

`python -m adaptive_compute run` executes those stages in order. Each stage is restartable and leaves existing cached responses intact unless `--overwrite` is passed. The default config is a tiny smoke run. The recorded 4B run uses actions `[1, 2, 4, 8]`, one response group, and 200 unique held-out questions across GSM8K and SVAMP. It is a working project demonstration and preliminary experiment, not a complete research-scale study.

## Run the demonstrated 4B project

From the DGX terminal, using the project directory shown in WinSCP:

```bash
cd ~/Project
source .venv/bin/activate
python -m adaptive_compute --help
```

To reproduce the small 4B run from cached/local data, run the stages below. `prepare` may need network access to fetch the datasets; model weights are local and configured with local-only loading.

```bash
python -m adaptive_compute prepare --config configs/qwen35_4b_feasibility.yaml
python -m adaptive_compute collect --config configs/qwen35_4b_feasibility.yaml
python -m adaptive_compute train --config configs/qwen35_4b_feasibility.yaml
python -m adaptive_compute evaluate --config configs/qwen35_4b_feasibility.yaml --calibration
```

For the larger 4B preliminary run, substitute `configs/qwen35_4b_preliminary.yaml`. Existing parsed response banks and corrected exports are present under `data/response_banks_qwen35_4b*` and `results/`; the completed run need not be regenerated just to use inference. After installing dependencies, infer on one question with the fitted 4B controller:

```bash
python -m adaptive_compute infer --config configs/qwen35_4b_feasibility.yaml --template standard \
  --question "A store has 12 apples and sells 5. How many remain?"
```

The result reports the selected response budget and answer. Costs are measured generated tokens and latency; controller/feature overhead is separate. `results/qwen35_4b_overnight/bootstrap_analysis.md` contains question-clustered paired uncertainty estimates for the existing larger run.

For one live adaptive decision after fitting:

```bash
python -m adaptive_compute infer --config configs/default.yaml --template standard \
  --question "A store has 12 apples and sells 5. How many remain?"
```

## Data discipline

- Source splits are created before any generations; near duplicate questions should be checked before interpreting controller results.
- Test labels are only consumed by evaluation/oracle calculations. They are never included in live features or fitting.
- A calibration subset is sampled from the validation partition and is disjoint from the final test partition. The initial recalibration changes the cost price/threshold only; it does not refit the language model.
- Repeated response banks are keyed by question id and seed. Generation metadata includes exact prompt, decoding config, model id, text, extracted answer, token count, correctness, latency, and finish metadata.
- Majority vote uses normalized extracted answers; malformed answers count as parse failures and do not silently disappear from reporting.
- The offline oracle is not deployable: it selects an action using observed outcomes. Use it only as a ceiling reference.
- The initial Qwen3.5 pilot disables its optional reasoning channel so short generations include a final answer; set `generation.enable_thinking: true` for a separate reasoning-mode ablation and increase the token cap accordingly.

## Feature and cost contract

The live controller sees question length, basic mathematical structure indicators, and features from the first sampled response (response length, final-answer parse success, numeric answer shape, and response token confidence when returned by the generation backend). It never sees the reference answer or correctness. The first response is part of every policy's measured cost. Adaptive policies generate only the additional candidates needed after action selection. Feature extraction and controller inference overhead are recorded separately.

Generated tokens are the primary budget measure. Latency and GPU seconds are supplementary and depend on batching and system load. Matched-budget comparisons select a cost price on validation data; test labels are not used to tune it.

## Important caveats

- The project is an experimental implementation, not a novelty claim. Complete the proposal's related-work review before describing contributions.
- Exact-match math evaluation and answer extraction can be noisy; manually audit a sample and publish parsing failures.
- Difficulty is estimated from base-model response-bank accuracy on training/validation data, not test outcomes at inference time.
- Evaluation also reports train-defined question-length quartiles and an equal-weighted accuracy over the observed quartiles as a controlled difficulty-prevalence proxy. Length is not a perfect measure of mathematical difficulty.
- Prompt-shift comparisons should preserve problem semantics and be reported separately from dataset shift.
- Check dataset and model licenses and benchmark contamination conditions before running or sharing results.
- GPU is allocated as a B200, but the container has 16 GB system RAM. Start small and avoid loading multiple models concurrently.

## Outputs

`data/processed/` contains prepared question records. `data/response_banks/` contains JSONL generation records. `artifacts/` contains controller weights, normalization metadata, and selected validation cost prices. `results/` contains per-question policy decisions and aggregate CSV/JSON metrics. Keep caches and generated artifacts out of version control.
