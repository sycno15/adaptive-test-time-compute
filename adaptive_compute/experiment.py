from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .controller import bank_features, load_controller, predict, train as train_controller
from .data import append_jsonl, read_jsonl
from .features import extract_answer, normalize_answer
from .model import Generator


def _bank_key(row: dict[str, Any], repeat: int) -> str:
    return f"{row['question_id']}:{row['prompt_template']}:{repeat}"


def collect(cfg: dict[str, Any], overwrite: bool = False) -> None:
    questions_path = Path(cfg["paths"]["processed_dir"]) / "questions.jsonl"
    if not questions_path.exists():
        raise FileNotFoundError("Run prepare first")
    bank_path = Path(cfg["paths"]["bank_dir"]) / "response_banks.jsonl"
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and bank_path.exists():
        bank_path.unlink()
    existing = read_jsonl(bank_path) if bank_path.exists() else []
    done = {b["bank_key"] for b in existing}
    rows = read_jsonl(questions_path)
    generator = Generator(cfg)
    from .features import normalize_answer

    max_action = max(cfg["actions"])
    total = len(rows) * int(cfg["generation"]["repeats"])
    completed = 0
    for row in rows:
        for repeat in range(int(cfg["generation"]["repeats"])):
            key = _bank_key(row, repeat)
            if key in done:
                completed += 1
                continue
            candidates = []
            seed_prefix = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)
            candidate_index = 0
            while candidate_index < max_action:
                next_action = min((a for a in cfg["actions"] if a > candidate_index), default=max_action)
                batch_count = min(max_action - candidate_index, next_action - candidate_index)
                seeds = [
                    (int(cfg["seed"]) + seed_prefix + index) % (2**31 - 1)
                    for index in range(candidate_index, candidate_index + batch_count)
                ]
                results = generator.generate_many(row["question"], row["template"], seeds)
                for offset, result in enumerate(results):
                    index = candidate_index + offset
                    parsed = extract_answer(result["text"])
                    result.update({
                        "candidate_index": index,
                        "parsed_answer": parsed,
                        "correct": bool(parsed is not None and normalize_answer(parsed) == normalize_answer(row["reference_answer"])),
                    })
                    candidates.append(result)
                candidate_index += batch_count
            bank = {
                **row, "bank_key": key, "repeat": repeat, "model_id": generator.model_id,
                "generation": cfg["generation"], "candidates": candidates,
            }
            append_jsonl(bank_path, bank)
            done.add(key)
            completed += 1
            if completed % 10 == 0 or completed == total:
                print(f"Cached {completed}/{total} response banks")
    print(f"Response bank: {bank_path}")


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    banks = read_jsonl(Path(cfg["paths"]["bank_dir"]) / "response_banks.jsonl")
    state = train_controller(cfg, banks)
    cfg["_mean_action_costs"] = state["mean_action_costs"]
    tune_and_save_prices(cfg, banks, state)
    return state


def _bank_metrics(bank: dict[str, Any], actions: list[int]) -> dict[str, list[float]]:
    candidates = bank["candidates"]
    correct, tokens, latency, failures = [], [], [], []
    for n in actions:
        subset = candidates[:n]
        votes = Counter(c["parsed_answer"] for c in subset if c.get("parsed_answer") is not None)
        # Counter preserves insertion order, so equal vote counts resolve to the
        # earliest sampled candidate instead of an arbitrary lexical ordering.
        answer = votes.most_common(1)[0][0] if votes else None
        correct.append(float(answer is not None and normalize_answer(answer) == normalize_answer(bank["reference_answer"])))
        tokens.append(float(sum(c["generated_tokens"] for c in subset)))
        latency.append(float(sum(c["latency_ms"] for c in subset)))
        failures.append(float(answer is None))
    return {"correct": correct, "tokens": tokens, "latency": latency, "parse_fail": failures}


def _scores(cfg: dict[str, Any], bank: dict[str, Any], kind: str, predictions: np.ndarray | None,
            zparams: tuple[float, float], length_thresholds: tuple[float, float], lam: float,
            cost_reference: float) -> int:
    actions = cfg["actions"]
    mean_costs = np.asarray(cfg["_mean_action_costs"], dtype=float)
    if kind == "learned":
        reward = np.asarray(predictions, dtype=float)
    elif kind == "length_heuristic":
        x = bank_features(bank)[0]
        mu, sd = zparams
        z = (x - mu) / max(sd, 1e-6)
        expected = np.asarray([0.65 + 0.01 * i + z * 0.012 * i for i in range(len(actions))])
        reward = expected
    elif kind == "first_answer_heuristic":
        parsed = bool(bank_features(bank)[9])
        reward = np.asarray([0.66 + (0.04 if parsed and i == 0 else (0.04 * i if not parsed else -0.01 * i))
                             for i in range(len(actions))])
    else:
        raise ValueError(kind)
    utility = reward - lam * mean_costs / max(cost_reference, 1.0)
    return int(np.argmax(utility))


def _policy_predictions(cfg: dict[str, Any], banks: list[dict[str, Any]], model, state,
                        kind: str, lam: float, cost_reference: float,
                        zparams: tuple[float, float], length_thresholds: tuple[float, float]) -> list[int]:
    out = []
    for bank in banks:
        pred = predict(model, state, bank) if kind == "learned" else None
        if kind == "oracle":
            metric = _bank_metrics(bank, cfg["actions"])
            utility = np.asarray(metric["correct"]) - lam * np.asarray(metric["tokens"]) / max(cost_reference, 1.0)
            out.append(int(np.argmax(utility)))
        else:
            out.append(_scores(cfg, bank, kind, pred, zparams, length_thresholds, lam, cost_reference))
    return out


def _evaluate_policy(cfg: dict[str, Any], banks: list[dict[str, Any]], choices: list[int], name: str) -> list[dict[str, Any]]:
    actions = cfg["actions"]
    rows = []
    for bank, action_index in zip(banks, choices):
        metrics = _bank_metrics(bank, actions)
        idx = action_index
        rows.append({
            "policy": name, "question_id": bank["question_id"], "dataset": bank["dataset"],
            "role": bank["role"], "prompt_template": bank["prompt_template"],
            "parser_version": bank.get("parser_version", "legacy"),
            "repeat": bank["repeat"], "action": actions[idx],
            "correct": metrics["correct"][idx], "generated_tokens": metrics["tokens"][idx],
            "latency_ms": metrics["latency"][idx], "parse_failure": metrics["parse_fail"][idx],
            "question_char_length": len(bank["question"]),
        })
    return rows


def _matched_fixed_choices(cfg: dict[str, Any], validation_banks: list[dict[str, Any]],
                           evaluation_banks: list[dict[str, Any]], target_tokens: float) -> list[int]:
    """Deterministic hash-based mixture of adjacent fixed actions at the target cost."""
    actions = cfg["actions"]
    if not validation_banks:
        return [0] * len(evaluation_banks)
    action_costs = [float(np.mean([_bank_metrics(b, actions)["tokens"][i]
                                   for b in validation_banks])) for i in range(len(actions))]
    lower = [i for i, cost in enumerate(action_costs) if cost <= target_tokens]
    upper = [i for i, cost in enumerate(action_costs) if cost >= target_tokens]
    if not lower or not upper:
        nearest = min(range(len(actions)), key=lambda i: abs(action_costs[i] - target_tokens))
        return [nearest] * len(evaluation_banks)
    lo = max(lower, key=lambda i: action_costs[i])
    hi = min(upper, key=lambda i: action_costs[i])
    if lo == hi or action_costs[hi] == action_costs[lo]:
        return [lo] * len(evaluation_banks)
    p_high = min(1.0, max(0.0, (target_tokens - action_costs[lo]) / (action_costs[hi] - action_costs[lo])))
    choices = []
    for bank in evaluation_banks:
        key = f"{bank['question_id']}:{bank['prompt_template']}:{bank['repeat']}"
        value = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:12], 16) / float(16**12)
        choices.append(hi if value < p_high else lo)
    return choices


def _tune_lambda(cfg: dict[str, Any], banks: list[dict[str, Any]], model, state, kind: str,
                 target_tokens: float, zparams: tuple[float, float]) -> float:
    if not banks:
        return 0.0
    # Prices are tuned using validation or a separately named calibration partition only.
    lambdas = np.concatenate(([0.0], np.logspace(-3, 2.5, 120)))
    best: tuple[float, float, float] | None = None
    for lam in lambdas:
        choices = _policy_predictions(cfg, banks, model, state, kind, float(lam), target_tokens, zparams, (0, 0))
        rows = _evaluate_policy(cfg, banks, choices, kind)
        avg_tokens = float(np.mean([r["generated_tokens"] for r in rows]))
        avg_acc = float(np.mean([r["correct"] for r in rows]))
        # Favor accuracy at/under the target; if no price meets it, the least costly price wins.
        feasible = avg_tokens <= target_tokens * (1 + float(cfg["budget"]["tolerance"]))
        key = (1.0 if feasible else 0.0, avg_acc if feasible else -avg_tokens, -abs(avg_tokens - target_tokens))
        if best is None or key > best:
            best = key
            best_lam = float(lam)
    return best_lam


def tune_and_save_prices(cfg: dict[str, Any], banks: list[dict[str, Any]], state: dict[str, Any] | None = None) -> dict[str, Any]:
    if state is None:
        _, state = load_controller(Path(cfg["paths"]["artifact_dir"]) / "controller.pt")
    model, _ = load_controller(Path(cfg["paths"]["artifact_dir"]) / "controller.pt")
    actions = cfg["actions"]
    val = [b for b in banks if b["role"] == "validation"]
    if not val:
        raise ValueError("No validation banks available for budget tuning")
    target_action = int(cfg["budget"]["reference_action"])
    target_idx = actions.index(target_action)
    target_tokens = float(np.mean([_bank_metrics(b, actions)["tokens"][target_idx] for b in val]))
    qlength = np.asarray([bank_features(b)[0] for b in val], dtype=float)
    zparams = (float(np.mean(qlength)), float(np.std(qlength) or 1.0))
    prices = {kind: _tune_lambda(cfg, val, model, state, kind, target_tokens, zparams)
              for kind in ("learned", "length_heuristic", "first_answer_heuristic", "oracle")}
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    price_data = {
        "prices": prices, "target_action": target_action, "target_tokens": target_tokens,
        "mean_action_costs": state["mean_action_costs"],
        "length_feature_mean": zparams[0], "length_feature_std": zparams[1],
        "validation_banks": len(val),
    }
    with (artifact_dir / "policy_prices.json").open("w", encoding="utf-8") as f:
        json.dump(price_data, f, indent=2)
    print(f"Validation target: {target_tokens:.1f} generated tokens/question; saved policy prices")
    return price_data


def evaluate(cfg: dict[str, Any], calibration: bool = False) -> None:
    bank_path = Path(cfg["paths"]["bank_dir"]) / "response_banks.jsonl"
    banks = read_jsonl(bank_path)
    model, state = load_controller(Path(cfg["paths"]["artifact_dir"]) / "controller.pt")
    price_path = Path(cfg["paths"]["artifact_dir"]) / "policy_prices.json"
    with price_path.open("r", encoding="utf-8") as f:
        price_data = json.load(f)
    cfg["_mean_action_costs"] = state["mean_action_costs"]
    target_tokens = float(price_data["target_tokens"])
    zparams = (float(price_data["length_feature_mean"]), float(price_data["length_feature_std"]))
    test = [b for b in banks if b["role"] in ("test", "cross_dataset_test")]
    if not test:
        raise ValueError("No test banks found")
    train_lengths = np.asarray([bank_features(b)[0] for b in banks if b["role"] == "train"], dtype=float)
    length_cutoffs = np.quantile(train_lengths, [0.25, 0.5, 0.75]) if len(train_lengths) else np.asarray([0, 0, 0])
    results = []
    policies = ["fixed_1", "fixed_2", "fixed_4", "fixed_8"]
    available = {int(a): i for i, a in enumerate(cfg["actions"])}
    validation = [b for b in banks if b["role"] == "validation"]
    results.extend(_evaluate_policy(cfg, test,
                                   _matched_fixed_choices(cfg, validation, test, target_tokens),
                                   "fixed_matched_budget"))
    for fixed in policies:
        n = int(fixed.split("_")[1])
        if n not in available:
            continue
        results.extend(_evaluate_policy(cfg, test, [available[n]] * len(test), fixed))
    # Prices tuned on validation are frozen for the untouched test set.
    for kind in ("learned", "length_heuristic", "first_answer_heuristic", "oracle"):
        choices = _policy_predictions(cfg, test, model, state, kind,
                                      float(price_data["prices"][kind]), target_tokens, zparams, (0, 0))
        results.extend(_evaluate_policy(cfg, test, choices, kind))
    if calibration:
        # Recalibration only retunes the policy price on the distinct calibration split.
        cal = [b for b in banks if b["role"] == "calibration"]
        if cal:
            # Calibrate each target dataset/template on its own held-out calibration partition.
            for target_group in sorted({(b["dataset"], b["prompt_template"]) for b in test}):
                target_test = [b for b in test if (b["dataset"], b["prompt_template"]) == target_group]
                target_cal = [b for b in cal if (b["dataset"], b["prompt_template"]) == target_group]
                if not target_cal:
                    continue
                ref_idx = available[int(price_data["target_action"])]
                cal_target = float(np.mean([_bank_metrics(b, cfg["actions"])["tokens"][ref_idx] for b in target_cal]))
                for kind in ("learned", "length_heuristic", "first_answer_heuristic"):
                    lam = _tune_lambda(cfg, target_cal, model, state, kind, cal_target, zparams)
                    choices = _policy_predictions(cfg, target_test, model, state, kind, lam, cal_target, zparams, (0, 0))
                    results.extend(_evaluate_policy(cfg, target_test, choices, f"{kind}_recalibrated"))
    source_lookup = {(b["question_id"], b["prompt_template"], b["repeat"]): b for b in test}
    for result in results:
        source_bank = source_lookup[(result["question_id"], result["prompt_template"], result["repeat"])]
        qlen = bank_features(source_bank)[0]
        result["length_bucket"] = f"Q{int(np.searchsorted(length_cutoffs, qlen, side='right')) + 1}"
    outdir = Path(cfg["paths"]["result_dir"])
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize(results)
    with (outdir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    try:
        import csv
        with (outdir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    except (ImportError, IndexError):
        pass
    print(f"Evaluated {len(test)} response-bank rows; summaries saved under {outdir}")
    for row in summary:
        print(f"{row['policy']:28s} acc={row['accuracy']:.3f} tokens={row['mean_tokens']:.1f} latency_ms={row['mean_latency_ms']:.1f}")


def infer_one(cfg: dict[str, Any], question: str, template_name: str = "standard") -> dict[str, Any]:
    import time
    from .features import extract_answer

    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    controller, state = load_controller(artifact_dir / "controller.pt")
    with (artifact_dir / "policy_prices.json").open("r", encoding="utf-8") as f:
        prices = json.load(f)
    cfg["_mean_action_costs"] = state["mean_action_costs"]
    templates = cfg["prompt_templates"]
    if template_name not in templates:
        raise ValueError(f"Unknown template {template_name!r}; available: {', '.join(templates)}")
    generator = Generator(cfg)
    first = generator.generate(question, templates[template_name], int(cfg["seed"]))
    first["parsed_answer"] = extract_answer(first["text"])
    bank = {"question": question, "candidates": [first]}
    start = time.perf_counter()
    reward = predict(controller, state, bank)
    action_idx = _scores(cfg, bank, "learned", reward, (0, 1), (0, 0),
                         float(prices["prices"]["learned"]), float(prices["target_tokens"]))
    controller_ms = (time.perf_counter() - start) * 1000.0
    chosen = cfg["actions"][action_idx]
    if chosen > 1:
        extra = generator.generate_many(
            question, templates[template_name],
            [int(cfg["seed"]) + idx for idx in range(1, chosen)],
        )
        for candidate in extra:
            candidate["parsed_answer"] = extract_answer(candidate["text"])
            bank["candidates"].append(candidate)
    votes = Counter(c["parsed_answer"] for c in bank["candidates"] if c.get("parsed_answer") is not None)
    answer = votes.most_common(1)[0][0] if votes else None
    parsed_candidate_count = sum(c.get("parsed_answer") is not None for c in bank["candidates"])
    return {
        "question": question, "answer": answer, "selected_action": chosen,
        "candidates": bank["candidates"],
        "generated_tokens": sum(c["generated_tokens"] for c in bank["candidates"]),
        "generation_latency_ms": sum(c["latency_ms"] for c in bank["candidates"]),
        "controller_overhead_ms": controller_ms,
        "parsed_candidates": parsed_candidate_count,
        "unique_parsed_answers": len(votes),
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["policy"], row["dataset"], row["prompt_template"], row["length_bucket"]), []).append(row)
    output = []
    for (policy, dataset, template, length_bucket), group in sorted(groups.items()):
        output.append({
            "policy": policy, "dataset": dataset, "prompt_template": template,
            "parser_version": group[0].get("parser_version", "legacy"),
            "length_bucket": length_bucket,
            "n": len(group), "accuracy": float(np.mean([r["correct"] for r in group])),
            "mean_tokens": float(np.mean([r["generated_tokens"] for r in group])),
            "mean_latency_ms": float(np.mean([r["latency_ms"] for r in group])),
            "mean_candidates": float(np.mean([r["action"] for r in group])),
            "parse_failure_rate": float(np.mean([r["parse_failure"] for r in group])),
        })
    # Reweight the train-derived length strata equally to expose prevalence sensitivity.
    macro_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for (policy, dataset, template, bucket), group in groups.items():
        macro_groups.setdefault((policy, dataset, template), []).append({
            "accuracy": np.mean([r["correct"] for r in group]),
            "tokens": np.mean([r["generated_tokens"] for r in group]),
            "latency": np.mean([r["latency_ms"] for r in group]),
            "action": np.mean([r["action"] for r in group]),
            "parse_failure": np.mean([r["parse_failure"] for r in group]),
        })
    for (policy, dataset, template), strata in sorted(macro_groups.items()):
        output.append({
            "policy": policy, "dataset": dataset, "prompt_template": template,
            "parser_version": rows[0].get("parser_version", "legacy"),
            "length_bucket": "equal_weight_length_buckets", "n": len(strata),
            "accuracy": float(np.mean([s["accuracy"] for s in strata])),
            "mean_tokens": float(np.mean([s["tokens"] for s in strata])),
            "mean_latency_ms": float(np.mean([s["latency"] for s in strata])),
            "mean_candidates": float(np.mean([s["action"] for s in strata])),
            "parse_failure_rate": float(np.mean([s["parse_failure"] for s in strata])),
        })
    return output


def run_all(cfg: dict[str, Any], overwrite: bool = False, calibration: bool = False) -> None:
    from .data import prepare
    questions_path = Path(cfg["paths"]["processed_dir"]) / "questions.jsonl"
    if overwrite or not questions_path.exists():
        prepare(cfg, overwrite=True)
    collect(cfg, overwrite=overwrite)
    train(cfg)
    evaluate(cfg, calibration=calibration)
