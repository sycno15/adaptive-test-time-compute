from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Generator:
    def __init__(self, cfg: dict[str, Any]):
        model_cfg = cfg["model"]
        model_id = model_cfg["id"]
        local_only = bool(model_cfg.get("local_files_only", False))
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = getattr(torch, model_cfg.get("dtype", "bfloat16"))
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto",
            local_files_only=local_only, low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.cfg = cfg
        self.model_id = model_id

    def format_prompt(self, question: str, template: str = "") -> str:
        instruction = template.strip() or "Solve the math problem carefully. Give the final answer on its own line."
        messages = [{"role": "user", "content": f"{instruction}\n\nProblem:\n{question}"}]
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=bool(self.cfg["generation"].get("enable_thinking", False)),
            )
        except (AttributeError, ValueError):
            return f"{instruction}\n\nProblem:\n{question}\n\nSolution:"

    @torch.inference_mode()
    def generate(self, question: str, template: str, seed: int) -> dict[str, Any]:
        return self.generate_many(question, template, [seed])[0]

    @torch.inference_mode()
    def generate_many(self, question: str, template: str, seeds: list[int]) -> list[dict[str, Any]]:
        if not seeds:
            return []
        prompt = self.format_prompt(question, template)
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        start = time.perf_counter()
        # Generate each candidate with its own seed. A single generate(num_return_sequences=N)
        # call does not expose independent per-sequence seeds in Transformers.
        generated = []
        for seed in seeds:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
            generated.append(self.model.generate(
                **encoded,
                max_new_tokens=int(self.cfg["generation"]["max_new_tokens"]),
                do_sample=True,
                temperature=float(self.cfg["generation"]["temperature"]),
                top_p=float(self.cfg["generation"]["top_p"]),
                repetition_penalty=float(self.cfg["generation"].get("repetition_penalty", 1.0)),
                num_return_sequences=1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )[0])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        results = []
        for i, sequence in enumerate(generated):
            new_tokens = sequence[encoded["input_ids"].shape[1]:]
            results.append({
                "text": self.tokenizer.decode(new_tokens, skip_special_tokens=True),
                "generated_tokens": int(new_tokens.numel()),
                "latency_ms": elapsed_ms / len(seeds),
                "seed": int(seeds[i]),
                "finish_reason": "eos" if sequence[-1].item() == self.tokenizer.eos_token_id else "length_or_other",
                "prompt_tokens": int(encoded["input_ids"].shape[1]),
            })
        return results
