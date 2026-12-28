"""Configuration, paths, provenance, and atomic writes."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

ESTIMATOR_MODEL = "Qwen/Qwen3-1.7B"
LANGUAGE_MODEL = "Qwen/Qwen3-8B"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBEDDING_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
ORACLE_COLUMNS = frozenset({"C1", "C2", "M", "D1", "D2", "propensity", "p0", "p1", "tau", "y0", "y1",
                            "uniform_treatment", "uniform_outcome"})


@dataclass(frozen=True)
class TrainingConfig:
    hidden: int = 128
    head_learning_rate: float = 1e-3
    adapter_learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    batch_size: int = 32
    max_epochs: int = 10
    patience: int = 2
    validation_fraction: float = 0.15
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = ("q_proj", "v_proj")
    max_input_tokens: int = 4096
    gradient_clip: float = 1.0


@dataclass(frozen=True)
class CatalogConfig:
    chunk_tokens: int = 512
    audit_fraction: float = 0.2          # of the discovery patients
    merge_batch_size: int = 8
    merge_repairs: int = 1
    max_merge_rounds: int = 8
    max_repairs: int = 3
    evidence_excerpts: int = 5
    pilot_patients: int = 200            # discovery patients used by the eligibility filter
    min_informative_fraction: float = 0.05
    variables_per_request: int = 10


@dataclass(frozen=True)
class ExperimentConfig:
    n: int = 5000
    gamma: float = 0.0
    discovery_fraction: float = 0.2
    folds: int = 5
    propensity_clip: float = 0.02
    length_tolerance: float = 0.05
    lengths: tuple[int, ...] = (128, 512, 2048)
    estimator_model: str = ESTIMATOR_MODEL
    estimator_revision: str = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    language_model: str = LANGUAGE_MODEL
    language_revision: str = "b968826d9c46dd6066d109eabc6255188de91218"
    training: TrainingConfig = field(default_factory=TrainingConfig)
    catalog: CatalogConfig = field(default_factory=CatalogConfig)


@dataclass(frozen=True)
class Paths:
    """Everything the estimators read is under ``seed_*``; the truth is under ``oracle``."""

    root: Path

    def seed(self, seed: int) -> Path:
        return self.root / f"seed_{seed}"

    def observed(self, seed: int) -> Path:
        return self.seed(seed) / "observed.parquet"

    def text(self, seed: int, condition: str) -> Path:
        return self.seed(seed) / "texts" / f"{condition}.parquet"

    def run(self, seed: int, condition: str) -> Path:
        return self.seed(seed) / condition

    def prediction(self, seed: int, condition: str, method: str) -> Path:
        return self.run(seed, condition) / "predictions" / f"{method}.parquet"

    def oracle(self, seed: int) -> Path:
        return self.root / "oracle" / f"seed_{seed}.parquet"

    @property
    def evaluation(self) -> Path:
        return self.root / "evaluation"


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def write_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1, ensure_ascii=False, default=str) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_no_oracle_columns(frame: pd.DataFrame, where: str) -> None:
    leaked = sorted(ORACLE_COLUMNS & set(frame.columns))
    if leaked:
        raise ValueError(f"{where} contains oracle columns: {leaked}")


def load_observed(paths: Paths, seed: int, condition: str | None = None) -> pd.DataFrame:
    """(W, A, Y), role, and fold; refuses oracle columns and misaligned texts."""

    frame = pd.read_parquet(paths.observed(seed))
    if condition is not None:
        text = pd.read_parquet(paths.text(seed, condition), columns=["patient_id", "text", "n_tokens"])
        if text["patient_id"].tolist() != frame["patient_id"].tolist():
            raise ValueError(f"{condition} texts do not match the cohort's patients")
        frame = frame.merge(text, on="patient_id", validate="one_to_one")
    assert_no_oracle_columns(frame, "estimator input")
    return frame


def save_config(paths: Paths, config: ExperimentConfig) -> None:
    """Write the configuration once; a later run with other settings is refused."""

    path = paths.root / "config.json"
    current = json.loads(json.dumps(asdict(config)))
    if path.exists():
        if read_json(path) != current:
            raise ValueError(f"{path} was written with different settings; use a new output directory")
        return
    write_json(current, path)


def provenance(extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[2]

    def git(*arguments: str) -> str:
        return subprocess.run(["git", "-C", str(repository), *arguments], capture_output=True, text=True).stdout.strip()

    versions = {}
    for package in ("torch", "transformers", "peft", "accelerate", "numpy", "pandas", "scikit-learn", "openai"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    sources = [*Path(__file__).resolve().parent.glob("*.py"), repository / "synthetic_data" / "probability_dgp.py",
               repository / "synthetic_data" / "prompts.py"]
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_files": git("status", "--short").splitlines(),
            "source_sha256": {str(path.relative_to(repository)): sha256(path) for path in sorted(sources)},
            "versions": versions, **(extra or {})}
