from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .features import FEATURE_NAMES, VOTING_RULE, normalize_answer, question_features, vote


class MLP(nn.Module):
    def __init__(self, n_features: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, n_actions),
        )

    def forward(self, x):
        return self.net(x)


def _labels(bank: dict[str, Any], actions: list[int]) -> tuple[list[float], list[float]]:
    candidates = bank["candidates"]
    targets, costs = [], []
    for n in actions:
        prefix = candidates[:n]
        predicted, _ = vote(prefix)
        reference = normalize_answer(bank["reference_answer"])
        targets.append(float(predicted is not None and predicted == reference))
        costs.append(float(sum(c["generated_tokens"] for c in prefix)))
    return targets, costs


def bank_features(bank: dict[str, Any]) -> list[float]:
    from .features import extract_answer

    first = bank["candidates"][0]
    return question_features(bank["question"], first["text"], first)


def train(cfg: dict[str, Any], train_banks: list[dict[str, Any]]) -> dict[str, Any]:
    actions = cfg["actions"]
    rows = [b for b in train_banks if b["role"] == "train"]
    minimum = int(cfg["controller"].get("minimum_training_rows", 20))
    if len(rows) < minimum:
        raise ValueError(f"Need at least {minimum} training response-bank rows, found {len(rows)}")
    x = np.asarray([bank_features(b) for b in rows], dtype=np.float32)
    labels, token_costs = zip(*(_labels(b, actions) for b in rows))
    y = np.asarray(labels, dtype=np.float32)
    costs = np.asarray(token_costs, dtype=np.float32)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    xs = (x - mean) / std
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    model = MLP(xs.shape[1], len(actions))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["controller"]["learning_rate"]))
    tx = torch.from_numpy(xs)
    ty = torch.from_numpy(y)
    epochs = int(cfg["controller"]["epochs"])
    batch_size = min(int(cfg["controller"]["batch_size"]), len(rows))
    for _ in range(epochs):
        order = torch.randperm(len(rows))
        model.train()
        for start in range(0, len(rows), batch_size):
            idx = order[start:start + batch_size]
            pred = model(tx[idx])
            loss = torch.nn.functional.mse_loss(pred, ty[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "state_dict": model.state_dict(), "mean": mean.tolist(), "std": std.tolist(),
        "actions": actions, "feature_names": FEATURE_NAMES,
        "mean_action_costs": costs.mean(axis=0).tolist(),
        "model_id": cfg["model"]["id"],
        "voting_rule": VOTING_RULE,
    }
    path = artifact_dir / "controller.pt"
    torch.save(state, path)
    print(f"Fitted MLP on {len(rows)} bank rows; saved {path}")
    return state


def load_controller(path: str | Path) -> tuple[MLP, dict[str, Any]]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = MLP(len(state["mean"]), len(state["actions"]))
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model, state


def predict(model: MLP, state: dict[str, Any], bank: dict[str, Any]) -> np.ndarray:
    x = np.asarray(bank_features(bank), dtype=np.float32)
    x = (x - np.asarray(state["mean"], dtype=np.float32)) / np.asarray(state["std"], dtype=np.float32)
    with torch.inference_mode():
        return model(torch.from_numpy(x[None, :]))[0].numpy()
