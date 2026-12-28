"""Direct text methods: frozen Qwen3-1.7B (D1) and the same model with LoRA (D2).

Both encode the whole document as one sequence and take the last nonpadding
token's last-layer hidden state. Neither reads anything but (W, A, Y).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import ExperimentConfig, write_json, write_parquet
from .heads import EarlyStopping, ThreeHeads, losses, validation_split


class Encoder(nn.Module):
    """Qwen backbone with last-token pooling (the HTR extractor's pooling rule)."""

    def __init__(self, config: ExperimentConfig, device: str):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.limit, self.device = config.training.max_input_tokens, device
        self.tokenizer = AutoTokenizer.from_pretrained(config.estimator_model, revision=config.estimator_revision)
        self.tokenizer.padding_side = "right"
        self.backbone = AutoModel.from_pretrained(config.estimator_model, revision=config.estimator_revision,
                                                  dtype=torch.bfloat16).to(device)
        self.backbone.config.use_cache = False

    def tokenize(self, texts: Sequence[str]) -> list[list[int]]:
        ids = self.tokenizer(list(texts), add_special_tokens=False, truncation=False)["input_ids"]
        longest = max(map(len, ids))
        if longest > self.limit:
            raise ValueError(f"a document has {longest} tokens; the limit is {self.limit} and nothing is truncated")
        return ids

    def forward(self, ids: Sequence[Sequence[int]]) -> torch.Tensor:
        from oci.models.hierarchical_transformer_extractor import HierarchicalTransformerExtractor

        batch = self.tokenizer.pad({"input_ids": list(ids)}, return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            hidden = self.backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                   use_cache=False).last_hidden_state
        return HierarchicalTransformerExtractor._last_token_pool(hidden, batch["attention_mask"]).float()


def _token_batches(rows: np.ndarray, ids: Sequence[Sequence[int]], budget: int) -> list[np.ndarray]:
    size = max(1, budget // max(len(ids[i]) for i in rows))
    return [rows[start:start + size] for start in range(0, len(rows), size)]


def embed(texts: Sequence[str], config: ExperimentConfig, device: str) -> np.ndarray:
    """Frozen representations; these never see treatments or outcomes, so folds share them."""

    encoder = Encoder(config, device).eval()
    ids, output = encoder.tokenize(texts), []
    with torch.inference_mode():
        for rows in _token_batches(np.arange(len(ids)), ids, 32768):
            output.append(encoder([ids[i] for i in rows]).cpu().numpy())
    return np.concatenate(output)


def fit_lora_fold(ids: Sequence[Sequence[int]], frozen: np.ndarray, a: np.ndarray, y: np.ndarray, train: np.ndarray,
                  held: np.ndarray, config: ExperimentConfig, seed: int, fold: int, device: str,
                  directory: Path) -> np.ndarray:
    """Adapters and heads trained jointly on one outer training set; returns held-out (e, mu0, mu1)."""

    from peft import LoraConfig, TaskType, get_peft_model

    settings = config.training
    fit, validation = validation_split(train, seed, fold, settings.validation_fraction)
    torch.manual_seed(seed * 100 + fold)
    encoder = Encoder(config, device)
    encoder.backbone = get_peft_model(encoder.backbone, LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION, r=settings.lora_rank, lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout, target_modules=list(settings.lora_targets)))
    longest = max(map(len, ids))
    if longest > 600:
        encoder.backbone.enable_input_require_grads()
        encoder.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    micro_budget = 32 * 160 if longest <= 600 else 8192
    # The heads start on D1's input scale: frozen-embedding statistics of the fit rows.
    reference = torch.as_tensor(frozen[fit], device=device).double()
    heads = ThreeHeads(reference.mean(0), reference.std(0, unbiased=False), settings.hidden).to(device)
    adapters = {name: p for name, p in encoder.backbone.named_parameters() if p.requires_grad}
    if not adapters or any("lora_" not in name for name in adapters):
        raise RuntimeError("only LoRA parameters may be trainable in the backbone")
    parameters = [*adapters.values(), *heads.parameters()]
    optimizer = torch.optim.AdamW([
        {"params": list(adapters.values()), "lr": settings.adapter_learning_rate},
        {"params": list(heads.parameters()), "lr": settings.head_learning_rate}], weight_decay=settings.weight_decay)
    a_t, y_t = torch.tensor(a, device=device).float(), torch.tensor(y, device=device).float()

    def evaluate(rows: np.ndarray) -> torch.Tensor:
        encoder.eval(), heads.eval()
        with torch.inference_mode():
            return torch.cat([heads(encoder([ids[i] for i in part])) for part in _token_batches(rows, ids, 32768)])

    def state() -> dict[str, Any]:
        return {"adapter": {name: p.detach().cpu().clone() for name, p in adapters.items()},
                "heads": {name: v.detach().cpu().clone() for name, v in heads.state_dict().items()}}

    order, stopping, history = np.random.default_rng(seed * 100 + fold), EarlyStopping(settings.patience), []
    for epoch in range(settings.max_epochs):
        began, total = time.time(), 0.0
        encoder.train(), heads.train()
        rows = order.permutation(fit)
        for start in range(0, len(rows), settings.batch_size):
            batch = rows[start:start + settings.batch_size]
            optimizer.zero_grad()
            for part in _token_batches(batch, ids, micro_budget):
                loss = sum(losses(heads(encoder([ids[i] for i in part])), a_t[part], y_t[part])).sum() / len(batch)
                loss.backward()
                total += float(loss.detach()) * len(batch)
            nn.utils.clip_grad_norm_(parameters, settings.gradient_clip)
            optimizer.step()
        logits = evaluate(validation)
        parts = [float(part.mean()) for part in losses(logits, a_t[validation], y_t[validation])]
        history.append({"epoch": epoch, "train_loss": total / len(rows), "validation_treatment_loss": parts[0],
                        "validation_outcome_loss": parts[1], "seconds": time.time() - began})
        print(f"lora fold={fold} {history[-1]}", flush=True)
        if stopping.update(epoch, sum(parts), state):
            break
    with torch.no_grad():
        for name, p in adapters.items():
            p.copy_(stopping.state["adapter"][name].to(device))
    heads.load_state_dict(stopping.state["heads"])
    predictions = torch.sigmoid(evaluate(held)).double().cpu().numpy()
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(stopping.state, directory / f"fold_{fold}.pt")
    write_json({"fold": fold, "best_epoch": stopping.best_epoch, "best_validation_loss": stopping.best,
                "fit_rows": len(fit), "validation_rows": len(validation), "history": history,
                "trainable_adapter_parameters": sum(p.numel() for p in adapters.values()),
                "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 2**30 if device.startswith("cuda") else None},
               directory / f"fold_{fold}.json")
    # Written last: its presence marks the fold complete.
    write_parquet(pd.DataFrame({"row": held, "e": predictions[:, 0], "mu0": predictions[:, 1],
                                "mu1": predictions[:, 2]}), directory / f"fold_{fold}.parquet")
    return predictions
