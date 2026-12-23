# Project guide

## What works

This project generates multiple independent answers from a local language model, parses and majority-votes numeric answers, trains a small controller to select a candidate count, tunes a cost price on validation data, compares adaptive and fixed/heuristic policies, and serves one-question adaptive inference. Response banks are cached so training and evaluation do not need to regenerate answers.

The completed demonstration uses Qwen3.5-4B on the DGX B200 with GSM8K and SVAMP, actions 1/2/4/8, one sampled response group per question, and standard/concise prompt formats. The larger preliminary evaluation includes 200 unique held-out source questions, each evaluated under both prompt formats. Reports and exported records are in `results/qwen35_4b_overnight/`.

## DGX quick start

```bash
cd ~/Project
source .venv/bin/activate
python -m adaptive_compute infer --config configs/qwen35_4b_feasibility.yaml --template standard \
  --question "A store has 12 apples and sells 5. How many remain?"
```

For a fresh run, see [the pipeline guide](../adaptive_compute/README.md). The larger configuration is `configs/qwen35_4b_preliminary.yaml`. Do not pass `--overwrite` unless you intend to regenerate/replace prepared data or response banks.

## Commands

```text
prepare   Fetch and split configured datasets into processed question records.
collect   Generate and cache candidate response banks with the configured model.
train     Fit the controller and choose policy cost prices from validation banks.
evaluate  Compare policies on held-out banks and export JSON/CSV summaries.
infer     Select a budget and answer one new question using the fitted controller.
reparse   Recompute cached answer extraction after a parser correction.
run       Execute prepare, collect, train, and evaluate in sequence.
```

## Result interpretation

In the larger preliminary run, the learned controller reached about 0.788 accuracy at about 553 generated tokens per question. Fixed-4 reached about 0.795 at about 713 tokens. The question-clustered paired bootstrap estimated a learned-minus-fixed-4 accuracy difference of -0.007 (95% interval -0.025 to 0.007) and token difference of -160 (95% interval -211 to -108). This is evidence of lower token use with similar observed accuracy on this cached sample; it does not establish general superiority or robustness.

The cache has one response group per source question. The confidence intervals resample source questions and keep their two prompt versions paired, but they do not measure randomness across generation seeds. The current collector assigns an explicit seed to each candidate; existing cached records predate that correction and lack per-candidate seed metadata. Recollect response banks to obtain a fully reproducible seed audit. Dataset and prompt effects are preliminary. Question length is only a proxy for difficulty. See the [bootstrap analysis](../results/qwen35_4b_overnight/bootstrap_analysis.md) and [evaluation report](../results/qwen35_4b_overnight/evaluation_report.md).

## What remains before a research-complete study

- Run multiple independent candidate groups/seeds and report seed-level variation.
- Expand train, calibration, and held-out partitions and confirm split/duplicate controls.
- Improve and validate cost-matched baselines and measure controller overhead in the serving path.
- Conduct targeted difficulty-shift experiments and error audits.
- Complete and verify the related-work comparison before claiming novelty.
- Review model and dataset licences and document the exact environment and run configuration.

So this is a working, runnable student project with a preliminary empirical result. It is not yet a completed paper-scale research study.
