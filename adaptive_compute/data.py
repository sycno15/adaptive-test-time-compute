from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


def stable_id(dataset: str, question: str) -> str:
    return hashlib.sha1(f"{dataset}\0{question}".encode("utf-8")).hexdigest()[:16]


def _answer_from_record(row: dict[str, Any]) -> str:
    lowered = {str(k).lower(): v for k, v in row.items()}
    for key in ("answer", "Answer", "target", "label"):
        value = lowered.get(key.lower())
        if value is not None:
            raw = str(value).strip()
            # GSM8K target contains work followed by #### final value.
            if "####" in raw:
                raw = raw.rsplit("####", 1)[-1].strip()
            return raw
    raise ValueError(f"Cannot find reference answer in fields {list(row)}")


def _question_from_record(row: dict[str, Any]) -> str:
    lowered = {str(k).lower(): v for k, v in row.items()}
    if lowered.get("question") and lowered.get("body"):
        return f"{str(lowered['body']).strip()} {str(lowered['question']).strip()}"
    for key in ("question", "problem", "input", "prompt"):
        if lowered.get(key):
            return str(lowered[key]).strip()
    raise ValueError(f"Cannot find question in fields {list(row)}")


def _load_hf(dataset_cfg: dict[str, Any], split: str):
    from datasets import load_dataset

    dsid = dataset_cfg["id"]
    config = dataset_cfg.get("config")
    try:
        return load_dataset(dsid, config, split=split, trust_remote_code=False)
    except Exception as exc:
        if dataset_cfg.get("allow_trust_remote_code", False):
            return load_dataset(dsid, config, split=split, trust_remote_code=True)
        raise RuntimeError(
            f"Could not load {dsid!r} split {split!r}. Check dataset id/config and license. "
            "For a reviewed dataset that requires a loading script, explicitly set "
            "allow_trust_remote_code: true."
        ) from exc


def prepare(cfg: dict[str, Any], overwrite: bool = False) -> None:
    from .features import normalize_answer

    outdir = Path(cfg["paths"]["processed_dir"])
    outdir.mkdir(parents=True, exist_ok=True)
    primary = cfg["datasets"][0]
    rng = random.Random(cfg["seed"])
    rows: list[dict[str, Any]] = []
    train_split = primary.get("train_split", "train")
    source = _load_hf(primary, train_split)
    items = []
    for row in source:
        question = _question_from_record(row)
        answer = normalize_answer(_answer_from_record(row))
        if answer:
            items.append((question, answer))
    rng.shuffle(items)
    n = len(items)
    n_train = int(n * cfg["splits"]["train_fraction"])
    n_val = int(n * cfg["splits"]["validation_fraction"])
    partitions = {
        "train": items[:n_train],
        "validation": items[n_train:n_train + n_val],
        "calibration": items[n_train + n_val:],
    }
    records = []
    for role, partition in partitions.items():
        for question, answer in partition:
            records.append(_record(primary, role, question, answer))
    # The official test split is reserved for final evaluation only.
    for question, answer in _dataset_items(primary, primary.get("test_split", "test")):
        records.append(_record(primary, "test", question, answer))
    # Additional datasets contribute test records for zero-shot transfer only.
    for dataset_cfg in cfg["datasets"][1:]:
        # A disjoint labelled calibration subset from the target dataset's train partition
        # supports the explicitly budgeted recalibration condition.
        calibration_count = int(cfg.get("calibration", {}).get("examples_per_dataset", 0))
        if calibration_count:
            calibration_items = list(_dataset_items(dataset_cfg, dataset_cfg.get("train_split", "train")))
            random.Random(cfg["seed"] + 17).shuffle(calibration_items)
            for question, answer in calibration_items[:calibration_count]:
                records.append(_record(dataset_cfg, "calibration", question, answer))
        for question, answer in _dataset_items(dataset_cfg, dataset_cfg.get("test_split", "test")):
            records.append(_record(dataset_cfg, "cross_dataset_test", question, answer))

    prompt_templates = cfg.get("prompt_templates", {"standard": ""})
    expanded = []
    for rec in records:
        template_items = prompt_templates.items()
        if rec["role"] in ("train", "validation"):
            # Hold out all alternate prompt templates for the explicit format-shift test.
            baseline = cfg.get("baseline_template", "standard")
            template_items = [(baseline, prompt_templates[baseline])]
        for template_name, template in template_items:
            expanded.append({**rec, "prompt_template": template_name, "template": template})
    if cfg.get("pilot", {}).get("max_questions"):
        # Preserve the split membership but cap records independently per dataset and role.
        cap = int(cfg["pilot"]["max_questions"])
        limited = []
        seen: dict[tuple[str, str, str], int] = {}
        per_role = cfg.get("pilot", {}).get("per_role", {})
        for rec in expanded:
            key = (rec["dataset"], rec["role"], rec["prompt_template"])
            limit = int(per_role.get(rec["role"], cap))
            if seen.get(key, 0) < limit:
                limited.append(rec)
                seen[key] = seen.get(key, 0) + 1
        expanded = limited
    path = outdir / "questions.jsonl"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace prepared records")
    _write_jsonl(path, expanded)
    print(f"Prepared {len(expanded)} question/template records at {path}")


def _dataset_items(dataset_cfg: dict[str, Any], split: str):
    from .features import normalize_answer

    source = _load_hf(dataset_cfg, split)
    for row in source:
        try:
            question = _question_from_record(row)
            answer = normalize_answer(_answer_from_record(row))
        except (ValueError, KeyError):
            continue
        if answer:
            yield question, answer


def _record(dataset_cfg: dict[str, Any], role: str, question: str, answer: str) -> dict[str, Any]:
    return {
        "question_id": stable_id(dataset_cfg["name"], question),
        "dataset": dataset_cfg["name"], "dataset_id": dataset_cfg["id"],
        "role": role, "question": question, "reference_answer": answer,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
