from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .data import prepare
from .experiment import collect, evaluate, infer_one, run_all, train
from .reparse import reparse_bank


def main() -> None:
    parser = argparse.ArgumentParser(prog="adaptive_compute")
    parser.add_argument("command", choices=("prepare", "collect", "train", "evaluate", "infer", "reparse", "run"))
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--calibration", action="store_true", help="Evaluate the separate recalibration condition")
    parser.add_argument("--question", help="Question text used with the infer command")
    parser.add_argument("--template", default="standard", help="Prompt template name for infer")
    args = parser.parse_args()
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    if args.command == "prepare":
        prepare(cfg, overwrite=args.overwrite)
    elif args.command == "collect":
        collect(cfg, overwrite=args.overwrite)
    elif args.command == "train":
        train(cfg)
    elif args.command == "evaluate":
        evaluate(cfg, calibration=args.calibration)
    elif args.command == "infer":
        if not args.question:
            parser.error("infer requires --question")
        import json
        print(json.dumps(infer_one(cfg, args.question, args.template), ensure_ascii=False, indent=2))
    elif args.command == "reparse":
        import json
        bank_path = Path(cfg["paths"]["bank_dir"]) / "response_banks.jsonl"
        print(json.dumps(reparse_bank(bank_path), ensure_ascii=False, indent=2))
    else:
        run_all(cfg, overwrite=args.overwrite, calibration=args.calibration)
