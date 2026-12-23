from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    root = path.parent.parent.resolve()
    cfg["_root"] = str(root)
    if cfg.get("model", {}).get("local_files_only", False):
        model_path = Path(cfg["model"]["id"])
        if not model_path.is_absolute():
            cfg["model"]["id"] = str((root / model_path).resolve())
    for key in ("processed_dir", "bank_dir", "artifact_dir", "result_dir"):
        cfg["paths"][key] = str((root / cfg["paths"][key]).resolve())
    if not cfg["actions"] or cfg["actions"][0] != 1:
        raise ValueError("actions must start with 1 so every policy shares the first response")
    if sorted(set(cfg["actions"])) != cfg["actions"]:
        raise ValueError("actions must be sorted and unique")
    return cfg
