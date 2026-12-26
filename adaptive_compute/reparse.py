from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from .features import PARSER_VERSION, extract_answer, normalize_answer


def reparse_bank(path: str | Path) -> dict[str, Any]:
    """Recompute cached answer annotations while preserving a first-version backup."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    backup = path.with_name(path.name + ".parser_v1.bak")
    if not backup.exists():
        shutil.copy2(path, backup)
    temp = path.with_name(path.name + f".reparse.{os.getpid()}.tmp")
    banks = candidates = repaired = correct = 0
    try:
        with path.open("r", encoding="utf-8") as src, temp.open("w", encoding="utf-8") as dst:
            for line in src:
                if not line.strip():
                    continue
                bank = json.loads(line)
                banks += 1
                reference = normalize_answer(bank.get("reference_answer"))
                for candidate in bank.get("candidates", []):
                    candidates += 1
                    old = candidate.get("parsed_answer")
                    answer = extract_answer(candidate.get("text", ""))
                    candidate["parsed_answer"] = answer
                    candidate["correct"] = bool(answer is not None and answer == reference)
                    correct += int(candidate["correct"])
                    repaired += int(old is None and answer is not None)
                bank["parser_version"] = PARSER_VERSION
                dst.write(json.dumps(bank, ensure_ascii=False) + "\n")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    return {
        "path": str(path), "backup": str(backup), "banks": banks,
        "candidates": candidates, "newly_parsed": repaired,
        "candidate_accuracy": correct / candidates if candidates else 0.0,
    }
