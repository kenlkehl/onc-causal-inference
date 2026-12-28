"""The shared nuisance model: three separate MLP heads for e, mu0, and mu1.

Every method (true values, extracted values, frozen and adapted Qwen) uses
these heads, this loss, these splits, and this stopping rule, so methods
differ only in the representation the heads receive.
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import TrainingConfig


class ThreeHeads(nn.Module):
    """Logits of P(A=1|z), P(Y=1|A=0,z), P(Y=1|A=1,z) on inputs standardized with training statistics."""

    def __init__(self, center: torch.Tensor, scale: torch.Tensor, hidden: int):
        super().__init__()
        self.register_buffer("center", center.float())
        self.register_buffer("scale", torch.where(scale > 1e-6, scale, torch.ones_like(scale)).float())
        size = len(center)
        self.heads = nn.ModuleList(nn.Sequential(
            nn.Linear(size, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            for _ in range(3))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = (z.float() - self.center) / self.scale
        return torch.cat([head(z) for head in self.heads], dim=1)


def losses(logits: torch.Tensor, a: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-patient treatment loss and factual-outcome loss (the other arm's head gets no gradient)."""

    factual = torch.where(a > 0.5, logits[:, 2], logits[:, 1])
    return (F.binary_cross_entropy_with_logits(logits[:, 0], a, reduction="none"),
            F.binary_cross_entropy_with_logits(factual, y, reduction="none"))


def validation_split(train: np.ndarray, seed: int, fold: int, fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """(fit rows, validation rows) inside one training set; the same for every method."""

    order = np.random.default_rng(np.random.SeedSequence([int(seed), 7600, int(fold)])).permutation(train)
    size = int(round(fraction * len(train)))
    return np.sort(order[size:]), np.sort(order[:size])


class EarlyStopping:
    """Best validation loss with patience; restores the best state."""

    def __init__(self, patience: int):
        self.patience, self.best, self.best_epoch, self.state, self.bad = patience, float("inf"), -1, None, 0

    def update(self, epoch: int, loss: float, state: Callable[[], Any]) -> bool:
        if not np.isfinite(loss):
            raise RuntimeError(f"validation loss is not finite at epoch {epoch}")
        if loss < self.best - 1e-6:
            self.best, self.best_epoch, self.state, self.bad = loss, epoch, copy.deepcopy(state()), 0
        else:
            self.bad += 1
        return self.bad >= self.patience


def fit_heads(x: np.ndarray, a: np.ndarray, y: np.ndarray, fit: np.ndarray, validation: np.ndarray,
              config: TrainingConfig, seed: int) -> tuple[ThreeHeads, dict[str, Any]]:
    """Train the heads on fixed inputs, with early stopping on the summed validation loss."""

    torch.manual_seed(seed)
    order = np.random.default_rng(seed)
    x_t, a_t, y_t = torch.tensor(x), torch.tensor(a).float(), torch.tensor(y).float()
    model = ThreeHeads(x_t[fit].double().mean(0), x_t[fit].double().std(0, unbiased=False), config.hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.head_learning_rate, weight_decay=config.weight_decay)
    stopping, history = EarlyStopping(config.patience), []
    for epoch in range(config.max_epochs):
        model.train()
        rows, total = order.permutation(fit), 0.0
        for start in range(0, len(rows), config.batch_size):
            batch = rows[start:start + config.batch_size]
            loss = sum(losses(model(x_t[batch]), a_t[batch], y_t[batch])).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        model.eval()
        with torch.no_grad():
            parts = [float(part.mean()) for part in losses(model(x_t[validation]), a_t[validation], y_t[validation])]
        history.append({"epoch": epoch, "train_loss": total / len(rows), "validation_treatment_loss": parts[0],
                        "validation_outcome_loss": parts[1]})
        if stopping.update(epoch, sum(parts), model.state_dict):
            break
    model.load_state_dict(stopping.state)
    model.eval()
    return model, {"best_epoch": stopping.best_epoch, "best_validation_loss": stopping.best, "history": history}


def predict_heads(model: ThreeHeads, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(x))).double().numpy()


def cross_fit(build: Callable[[np.ndarray], np.ndarray], a: np.ndarray, y: np.ndarray, fold: np.ndarray,
              config: TrainingConfig, seed: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Out-of-fold (e, mu0, mu1). ``build(train_rows)`` returns features for all rows, fitted on those rows only."""

    predictions, logs = np.full((len(a), 3), np.nan), []
    for k in sorted(set(fold.tolist())):
        held, train = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        x = build(train)
        fit, validation = validation_split(train, seed, k, config.validation_fraction)
        model, log = fit_heads(x, a, y, fit, validation, config, seed * 100 + k)
        predictions[held] = predict_heads(model, x[held])
        logs.append({"fold": int(k), "inputs": int(x.shape[1]), **log})
    if not np.isfinite(predictions).all():
        raise RuntimeError("some estimation patients have no out-of-fold prediction")
    return predictions, logs


def held_out_losses(x: np.ndarray, a: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
                    config: TrainingConfig, seed: int) -> tuple[float, float]:
    fit, validation = validation_split(train, seed, 0, config.validation_fraction)
    model, _ = fit_heads(x, a, y, fit, validation, config, seed)
    with torch.no_grad():
        parts = losses(model(torch.as_tensor(x[test])), torch.as_tensor(a[test]).float(), torch.as_tensor(y[test]).float())
    return float(parts[0].mean()), float(parts[1].mean())


def drop_one_screen(build: Callable[[np.ndarray], tuple[np.ndarray, list[str]]], a: np.ndarray, y: np.ndarray,
                    fold: np.ndarray, groups: Mapping[str, Sequence[str]], config: TrainingConfig, seed: int, *,
                    inner: int = 3, jobs: int = 1) -> list[dict[str, Any]]:
    """Held-out loss increase after removing each concept, within each outer training set.

    ``groups`` maps each variable to the variables that recode it (itself
    included). They are removed together, because a surviving copy would hide
    the contribution of the one removed.

    A concept is a candidate confounder when, for both the treatment and the
    outcome loss, the increase is positive in at least 80% of the outer folds
    and its mean over folds exceeds two standard errors. The outer training
    sets overlap, so this is a descriptive stability rule and not a test.
    """

    from joblib import Parallel, delayed

    sets, tasks = sorted({tuple(sorted(members)) for members in groups.values()}), []
    for k in sorted(set(fold.tolist())):
        train = np.flatnonzero(fold != k)
        parts = np.array_split(np.random.default_rng([seed, 7700, k]).permutation(train), inner)
        for i, test in enumerate(parts):
            tasks += [(k, i, np.setdiff1d(train, test), np.sort(test), concept) for concept in [(), *sets]]

    def one(k: int, i: int, train: np.ndarray, test: np.ndarray, concept: tuple[str, ...]) -> tuple[float, float]:
        torch.set_num_threads(1)
        x, owners = build(train)
        x = x[:, [owner not in concept for owner in owners]]
        if x.shape[1] == 0:
            x = np.zeros((len(a), 1), np.float32)
        return held_out_losses(x, a, y, train, test, config, seed * 1000 + 10 * k + i)

    results = Parallel(n_jobs=jobs)(delayed(one)(*task) for task in tasks)
    table = {(task[0], task[1], task[4]): result for task, result in zip(tasks, results)}
    folds, rows = sorted(set(fold.tolist())), []
    for concept, members in groups.items():
        key = tuple(sorted(members))
        row: dict[str, Any] = {"concept": concept, "removed_together": list(key)}
        passed = True
        for index, name in enumerate(("treatment", "outcome")):
            change = np.array([np.mean([table[k, i, key][index] - table[k, i, ()][index] for i in range(inner)])
                               for k in folds])
            error = change.std(ddof=1) / np.sqrt(len(change))
            row[f"{name}_loss_change"] = float(change.mean())
            row[f"{name}_loss_change_by_fold"] = change.tolist()
            row[f"{name}_positive_folds"] = int((change > 0).sum())
            passed &= (change > 0).mean() >= 0.8 and change.mean() > 2 * error
        row["candidate_confounder"] = bool(passed)
        rows.append(row)
    return rows
