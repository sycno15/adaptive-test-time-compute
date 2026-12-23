from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_rows(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def stratified_bootstrap(values_by_dataset: dict[str, np.ndarray], draws: int, rng: np.random.Generator):
    datasets = sorted(values_by_dataset)
    estimates = np.empty(draws, dtype=float)
    for b in range(draws):
        domain_means = []
        for dataset in datasets:
            values = values_by_dataset[dataset]
            sample = rng.integers(0, len(values), size=len(values))
            domain_means.append(float(values[sample].mean()))
        estimates[b] = float(np.mean(domain_means))
    point = float(np.mean([values_by_dataset[d].mean() for d in datasets]))
    lo, hi = np.quantile(estimates, [0.025, 0.975])
    return {"estimate": point, "ci95_low": float(lo), "ci95_high": float(hi)}


def qvalues(rows, policy: str, metric: str):
    grouped = defaultdict(list)
    for row in rows:
        if row["policy"] == policy:
            grouped[(row["dataset"], row["question_id"])].append(row)
    by_dataset = defaultdict(list)
    for (dataset, qid), group in grouped.items():
        prompts = {r["prompt_template"] for r in group}
        if not {"standard", "concise"}.issubset(prompts):
            continue
        by_prompt = {r["prompt_template"]: r for r in group}
        by_dataset[dataset].append(float(np.mean([by_prompt[p][metric] for p in ("standard", "concise")])))
    return {dataset: np.asarray(values, dtype=float) for dataset, values in by_dataset.items()}


def qpaired(rows, policy_a: str, policy_b: str, metric: str):
    values_a = qvalues(rows, policy_a, metric)
    values_b = qvalues(rows, policy_b, metric)
    return {dataset: values_a[dataset] - values_b[dataset] for dataset in values_a.keys() & values_b.keys()}


def prompt_delta(rows, policy: str, metric: str):
    grouped = defaultdict(dict)
    for row in rows:
        if row["policy"] == policy:
            grouped[(row["dataset"], row["question_id"])][row["prompt_template"]] = float(row[metric])
    by_dataset = defaultdict(list)
    for (dataset, qid), prompts in grouped.items():
        if "standard" in prompts and "concise" in prompts:
            by_dataset[dataset].append(prompts["concise"] - prompts["standard"])
    return {dataset: np.asarray(values, dtype=float) for dataset, values in by_dataset.items()}


def main():
    parser = argparse.ArgumentParser(description="Question-clustered, dataset-stratified bootstrap analysis.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    rows = read_rows(args.input)
    rng = np.random.default_rng(args.seed)
    policies = sorted({r["policy"] for r in rows})
    summary = {
        "input": str(args.input), "bootstrap_draws": args.draws, "seed": args.seed,
        "cluster_unit": "source question; prompt versions remain paired",
        "dataset_strata": {}, "policy_metrics": {}, "paired_differences": {},
        "prompt_effects": {},
    }
    for policy in policies:
        accuracy = qvalues(rows, policy, "correct")
        tokens = qvalues(rows, policy, "generated_tokens")
        summary["policy_metrics"][policy] = {
            "accuracy": stratified_bootstrap(accuracy, args.draws, rng),
            "generated_tokens": stratified_bootstrap(tokens, args.draws, rng),
            "unique_questions_by_dataset": {d: int(len(v)) for d, v in accuracy.items()},
        }
    comparisons = [
        ("learned", "fixed_4"), ("learned_recalibrated", "fixed_4"),
        ("length_heuristic", "fixed_4"), ("first_answer_heuristic", "fixed_1"),
        ("learned", "fixed_1"), ("learned_recalibrated", "learned"),
    ]
    for a, b in comparisons:
        if a not in policies or b not in policies:
            continue
        acc_diff = qpaired(rows, a, b, "correct")
        cost_diff = qpaired(rows, a, b, "generated_tokens")
        summary["paired_differences"][f"{a} minus {b}"] = {
            "accuracy": stratified_bootstrap(acc_diff, args.draws, rng),
            "generated_tokens": stratified_bootstrap(cost_diff, args.draws, rng),
        }
    for policy in policies:
        effect = prompt_delta(rows, policy, "correct")
        if effect:
            summary["prompt_effects"][policy] = {
                "concise_minus_standard_accuracy": stratified_bootstrap(effect, args.draws, rng),
            }
    for dataset, qids in sorted({r["dataset"]: set() for r in rows}.items()):
        summary["dataset_strata"][dataset] = len({r["question_id"] for r in rows if r["dataset"] == dataset})

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Question-clustered bootstrap summary", "",
        f"Input: `{args.input}`. {args.draws:,} stratified bootstrap draws with seed {args.seed}.",
        "Questions are the resampling unit; standard and concise prompt versions stay paired. Dataset strata are resampled separately and averaged equally.",
        "Intervals condition on the single cached response group per question; they do not measure generation-seed variance.", "",
        "## Policy metrics", "",
        "| Policy | Accuracy (95% CI) | Tokens/question (95% CI) | Unique questions by dataset |",
        "|---|---:|---:|---|",
    ]
    for policy, data in summary["policy_metrics"].items():
        a, c = data["accuracy"], data["generated_tokens"]
        strata = ", ".join(f"{d}: {n}" for d, n in data["unique_questions_by_dataset"].items())
        lines.append(f"| {policy} | {a['estimate']:.3f} ({a['ci95_low']:.3f}, {a['ci95_high']:.3f}) | {c['estimate']:.1f} ({c['ci95_low']:.1f}, {c['ci95_high']:.1f}) | {strata} |")
    lines += ["", "## Paired policy differences", "", "Positive accuracy favors the first policy; negative token differences mean it uses fewer tokens.", "",
              "| Comparison | Accuracy difference (95% CI) | Token difference (95% CI) |", "|---|---:|---:|"]
    for label, data in summary["paired_differences"].items():
        a, c = data["accuracy"], data["generated_tokens"]
        lines.append(f"| {label} | {a['estimate']:+.3f} ({a['ci95_low']:+.3f}, {a['ci95_high']:+.3f}) | {c['estimate']:+.1f} ({c['ci95_low']:+.1f}, {c['ci95_high']:+.1f}) |")
    lines += ["", "## Prompt-format shift", "", "| Policy | Concise minus standard accuracy (95% CI) |", "|---|---:|"]
    for policy, data in summary["prompt_effects"].items():
        a = data["concise_minus_standard_accuracy"]
        lines.append(f"| {policy} | {a['estimate']:+.3f} ({a['ci95_low']:+.3f}, {a['ci95_high']:+.3f}) |")
    args.markdown_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.json_out} and {args.markdown_out}")


if __name__ == "__main__":
    main()
