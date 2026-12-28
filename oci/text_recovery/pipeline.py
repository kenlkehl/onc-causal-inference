"""Stages of the text-recovery experiment (scripts/run_text_recovery.py).

Every stage skips outputs that already exist, so a rerun resumes.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthetic_data.probability_dgp import COVARIATES, ProbabilityDGP, generate_probability_cohort

from .config import (ExperimentConfig, Paths, assert_no_oracle_columns, load_observed, provenance, read_json, save_config,
                     sha256, write_json, write_parquet)

PROSE_CORE_TOKENS = 125      # leaves the 128-token condition inside its +/-5% window
OBSERVED = ["patient_id", "treatment", "outcome", "role", "fold"]


def parse_condition(condition: str) -> tuple[str, int]:
    match = re.fullmatch(r"(T1|T2)_(\d+)", condition)
    if match is None:
        raise ValueError(f"condition must look like T1_128 or T2_512, not {condition!r}")
    return match.group(1), int(match.group(2))


def tokenizer_for(config: ExperimentConfig) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.estimator_model, revision=config.estimator_revision)


def record(paths: Paths, stage: str, **extra: Any) -> None:
    stamp = time.strftime("%Y%m%dT%H%M%S")
    write_json(provenance({"stage": stage, "finished": stamp, **extra}), paths.root / "provenance" / f"{stamp}_{stage}.json")


# --------------------------------------------------------------------------- simulation

def stage_cohort(paths: Paths, config: ExperimentConfig, seed: int) -> None:
    """Sample one cohort, assign roles and folds, and store the truth separately."""

    if paths.observed(seed).exists() and paths.oracle(seed).exists():
        return
    dgp = ProbabilityDGP(gamma=config.gamma)
    cohort = generate_probability_cohort(config.n, seed, dgp)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7800]))
    order, held = rng.permutation(config.n), int(round(config.discovery_fraction * config.n))
    fold = np.full(config.n, -1)
    for k, rows in enumerate(np.array_split(order[held:], config.folds)):
        fold[rows] = k
    cohort["role"], cohort["fold"] = np.where(fold < 0, "discovery", "estimation"), fold
    write_parquet(cohort[["patient_id", *COVARIATES, "propensity", "p0", "p1", "tau", "y0", "y1", "uniform_treatment",
                          "uniform_outcome", "treatment", "outcome"]], paths.oracle(seed))
    write_parquet(cohort[OBSERVED], paths.observed(seed))
    write_json({"dgp": dgp.to_dict(), "population": dgp.population(), "n": config.n, "seed": seed},
               paths.root / "oracle" / f"seed_{seed}_dgp.json")


def stage_texts(paths: Paths, config: ExperimentConfig, seed: int, condition: str) -> None:
    from .texts import Assembler, patient_rng, split_sentences, t1_segments

    if paths.text(seed, condition).exists():
        return
    kind, length = parse_condition(condition)
    cohort = pd.read_parquet(paths.oracle(seed))
    assembler = Assembler(tokenizer_for(config), config.length_tolerance)
    if kind == "T2":
        cores = pd.read_parquet(paths.root / "oracle" / "prose" / f"seed_{seed}.parquet")
        if cores["patient_id"].tolist() != cohort["patient_id"].tolist():
            raise ValueError("prose cores do not match the cohort")
    texts = []
    for index, row in enumerate(cohort.to_dict("records")):
        rng = patient_rng(seed, length + (100000 if kind == "T2" else 0), index)
        segments = t1_segments(row, rng) if kind == "T1" else split_sentences(cores["core"].iloc[index])
        texts.append(assembler.assemble(segments, length, rng))
    write_parquet(pd.DataFrame({"patient_id": cohort["patient_id"], "text": texts, "n_tokens": assembler.lengths(texts)}),
                  paths.text(seed, condition))


def stage_prose(paths: Paths, config: ExperimentConfig, seed: int, model: Any) -> None:
    """Generate the T2 cores; the simulator reads the truth, the estimators never read this directory."""

    from .prose import generate_cores

    path = paths.root / "oracle" / "prose" / f"seed_{seed}.parquet"
    if path.exists():
        return
    tokenizer = tokenizer_for(config)
    cores = generate_cores(pd.read_parquet(paths.oracle(seed)), seed, model, max_tokens_allowed=PROSE_CORE_TOKENS,
                           count_tokens=lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"]))
    cores["rejected"] = [list(map(str, drafts)) for drafts in cores["rejected"]]
    write_json({"seed": seed, "patients": len(cores), "fallback": int(cores["fallback"].sum()),
                "first_draft_accepted": float((cores["attempts"] == 1).mean()), "mean_attempts": float(cores["attempts"].mean()),
                "distinct_cores": int(cores["core"].nunique()), "usage": dict(model.usage)},
               path.with_suffix(".json"))
    write_parquet(cores, path)


def stage_audit(paths: Paths, seed: int, condition: str, model: Any, sample: int) -> None:
    from .prose import audit_texts

    path = paths.root / "oracle" / "audit" / f"seed_{seed}_{condition}.json"
    if path.exists():
        return
    frame, summary = audit_texts(pd.read_parquet(paths.text(seed, condition)), pd.read_parquet(paths.oracle(seed)), seed,
                                 model, sample=sample)
    write_json({"summary": summary, "records": frame.to_dict("records")}, path)


# --------------------------------------------------------------------------- explicit method

def stage_catalog(paths: Paths, config: ExperimentConfig, seed: int, condition: str, model: Any) -> None:
    from .catalog import build_catalog

    path = paths.run(seed, condition) / "catalog.json"
    if path.exists():
        return
    frame = load_observed(paths, seed, condition)
    discovery = frame.loc[frame["role"] == "discovery", ["patient_id", "text"]].reset_index(drop=True)
    began = time.time()
    catalog = build_catalog(discovery, tokenizer_for(config), model, config.catalog, seed=seed)
    catalog["seconds"] = time.time() - began
    write_json(catalog, path)


def stage_extract(paths: Paths, config: ExperimentConfig, seed: int, condition: str, model: Any, source: str) -> None:
    from .extraction import extract, supplied_features

    path = paths.run(seed, condition) / f"extraction_{source}.parquet"
    if path.exists():
        return
    features = supplied_features() if source == "supplied" else read_json(paths.run(seed, condition) / "catalog.json")["features"]
    frame = load_observed(paths, seed, condition)
    frame = frame.loc[frame["role"] == "estimation", ["patient_id", "text"]].reset_index(drop=True)
    if not features:
        raise RuntimeError(f"seed {seed} {condition}: the {source} catalog has no variables to extract")
    before, began = dict(model.usage), time.time()
    values = extract(frame, features, model, per_request=config.catalog.variables_per_request)
    write_json({"features": features, "seconds": time.time() - began,
                "usage": {key: model.usage[key] - before[key] for key in before}}, path.with_suffix(".json"))
    write_parquet(values, path)


# --------------------------------------------------------------------------- nuisances and effects

def _estimation(paths: Paths, seed: int, condition: str | None = None) -> pd.DataFrame:
    frame = load_observed(paths, seed, condition)
    return frame[frame["role"] == "estimation"].reset_index(drop=True)


def _save_predictions(frame: pd.DataFrame, nuisances: np.ndarray, logs: Any, config: ExperimentConfig, path: Path) -> None:
    from .estimate import score_frame

    write_json(logs, path.with_name(f"{path.stem}_training.json"))
    write_parquet(score_frame(frame["patient_id"], frame["fold"], frame["treatment"].to_numpy(), frame["outcome"].to_numpy(),
                              nuisances, config.propensity_clip), path)


def stage_oracle_benchmarks(paths: Paths, config: ExperimentConfig, seed: int) -> None:
    """Diagnostic comparisons that read the truth: true nuisances, and true values with the shared heads."""

    from .heads import cross_fit

    directory = paths.root / "oracle" / "predictions" / f"seed_{seed}"
    frame, truth = _estimation(paths, seed), pd.read_parquet(paths.oracle(seed))
    truth = truth.set_index("patient_id").loc[frame["patient_id"]].reset_index()
    if not (directory / "true_nuisances.parquet").exists():
        _save_predictions(frame, truth[["propensity", "p0", "p1"]].to_numpy(), [], config, directory / "true_nuisances.parquet")
    if not (directory / "true_values.parquet").exists():
        x = truth[list(COVARIATES)].to_numpy(dtype=np.float32)
        nuisances, logs = cross_fit(lambda train: x, frame["treatment"].to_numpy(), frame["outcome"].to_numpy(),
                                    frame["fold"].to_numpy(), config.training, seed)
        _save_predictions(frame, nuisances, logs, config, directory / "true_values.parquet")


def stage_explicit(paths: Paths, config: ExperimentConfig, seed: int, condition: str, source: str, jobs: int) -> None:
    from .extraction import design_matrix, redundancy_groups
    from .heads import cross_fit, drop_one_screen

    path = paths.prediction(seed, condition, f"explicit_{source}")
    frame = _estimation(paths, seed)
    stem = paths.run(seed, condition) / f"extraction_{source}"
    values, features = pd.read_parquet(stem.with_suffix(".parquet")), read_json(stem.with_suffix(".json"))["features"]
    assert_no_oracle_columns(values, "extracted values")
    if values["patient_id"].tolist() != frame["patient_id"].tolist():
        raise ValueError("extracted values do not match the estimation patients")
    a, y, fold = (frame[name].to_numpy() for name in ("treatment", "outcome", "fold"))
    if not path.exists():
        nuisances, logs = cross_fit(lambda train: design_matrix(values, features, train)[0], a, y, fold, config.training, seed)
        _save_predictions(frame, nuisances, logs, config, path)
    screen = paths.run(seed, condition) / "screen.json"
    if source == "discovered" and not screen.exists():
        write_json(drop_one_screen(lambda train: design_matrix(values, features, train), a, y, fold,
                                   redundancy_groups(values, features), config.training, seed, jobs=jobs), screen)


def stage_winsorized(paths: Paths, config: ExperimentConfig, seed: int, condition: str) -> None:
    """Sensitivity analysis: ``explicit_discovered`` with numbers clipped to their 1st and 99th training percentiles."""
    from .extraction import design_matrix
    from .heads import cross_fit

    path = paths.prediction(seed, condition, "explicit_discovered_winsorized")
    if path.exists():
        return
    frame = _estimation(paths, seed)
    stem = paths.run(seed, condition) / "extraction_discovered"
    values, features = pd.read_parquet(stem.with_suffix(".parquet")), read_json(stem.with_suffix(".json"))["features"]
    assert_no_oracle_columns(values, "extracted values")
    if values["patient_id"].tolist() != frame["patient_id"].tolist():
        raise ValueError("extracted values do not match the estimation patients")
    a, y, fold = (frame[name].to_numpy() for name in ("treatment", "outcome", "fold"))
    nuisances, logs = cross_fit(lambda train: design_matrix(values, features, train, winsorize=0.01)[0], a, y, fold, config.training, seed)
    _save_predictions(frame, nuisances, logs, config, path)


def _frozen_embeddings(paths: Paths, config: ExperimentConfig, seed: int, condition: str, frame: pd.DataFrame, device: str) -> np.ndarray:
    from .direct import embed

    path, source = paths.run(seed, condition) / "frozen_embeddings.npy", paths.text(seed, condition)
    marker = path.with_suffix(".json")
    if not (path.exists() and marker.exists() and read_json(marker)["text_sha256"] == sha256(source)):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embed(frame["text"].tolist(), config, device))
        write_json({"text_sha256": sha256(source), "model": config.estimator_model, "revision": config.estimator_revision}, marker)
    matrix = np.load(path)
    if len(matrix) != len(frame) or not np.isfinite(matrix).all():
        raise RuntimeError("the frozen embeddings are incomplete")
    return matrix


def stage_frozen(paths: Paths, config: ExperimentConfig, seed: int, condition: str, device: str) -> None:
    from .heads import cross_fit

    path = paths.prediction(seed, condition, "qwen_frozen")
    if path.exists():
        return
    frame = _estimation(paths, seed, condition)
    x = _frozen_embeddings(paths, config, seed, condition, frame, device)
    nuisances, logs = cross_fit(lambda train: x, frame["treatment"].to_numpy(), frame["outcome"].to_numpy(),
                                frame["fold"].to_numpy(), config.training, seed)
    _save_predictions(frame, nuisances, logs, config, path)


def stage_probe(paths: Paths, config: ExperimentConfig, seed: int, condition: str) -> None:
    """Diagnostic that reads the truth: held-out accuracy of a linear probe for each true value.

    Also fits a ridge logistic regression of treatment on the states and
    reports its error against the true propensity, which shows how much of the
    ``qwen_frozen`` error comes from the MLP heads. The probe is fitted on folds 1 to 4 and scored on fold 0.
    """

    import warnings

    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    path = paths.root / "oracle" / "probes" / f"seed_{seed}_{condition}.json"
    if path.exists():
        return
    frame, truth = _estimation(paths, seed), pd.read_parquet(paths.oracle(seed))
    truth = truth.set_index("patient_id").loc[frame["patient_id"]].reset_index()
    x, test = np.load(paths.run(seed, condition) / "frozen_embeddings.npy"), (frame["fold"] == 0).to_numpy()
    result: dict[str, Any] = {}
    targets = {name: (truth[name] > 0).astype(int).to_numpy() for name in COVARIATES}
    targets["linear_propensity"] = frame["treatment"].to_numpy()
    for name, target in targets.items():
        probe = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-5, -1, 5), cv=3,
                                                                     scoring="neg_log_loss", max_iter=300))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probe.fit(x[~test], target[~test])
        if name in COVARIATES:
            result[name] = float((probe.predict(x[test]) == target[test]).mean())
        else:
            error = probe.predict_proba(x[test])[:, 1] - truth["propensity"].to_numpy()[test]
            result["linear_propensity_mse"] = float(np.mean(error**2))
    write_json({"seed": seed, "condition": condition, "test_patients": int(test.sum()), **result}, path)


def stage_lora(paths: Paths, config: ExperimentConfig, seed: int, condition: str, device: str) -> None:
    import torch

    from .direct import fit_lora_fold

    path = paths.prediction(seed, condition, "qwen_lora")
    if path.exists():
        return
    from transformers import AutoTokenizer

    frame = _estimation(paths, seed, condition)
    x = _frozen_embeddings(paths, config, seed, condition, frame, device)
    tokenizer = AutoTokenizer.from_pretrained(config.estimator_model, revision=config.estimator_revision)
    ids = tokenizer(frame["text"].tolist(), add_special_tokens=False, truncation=False)["input_ids"]
    if max(map(len, ids)) > config.training.max_input_tokens:
        raise ValueError("a document exceeds the input limit; nothing is truncated")
    a, y, fold = (frame[name].to_numpy() for name in ("treatment", "outcome", "fold"))
    directory = paths.run(seed, condition) / "lora"
    nuisances, logs = np.full((len(frame), 3), np.nan), []
    for k in range(config.folds):
        if not (directory / f"fold_{k}.parquet").exists():
            fit_lora_fold(ids, x, a, y, np.flatnonzero(fold != k), np.flatnonzero(fold == k), config, seed, k, device, directory)
            torch.cuda.empty_cache()
        part = pd.read_parquet(directory / f"fold_{k}.parquet")
        nuisances[part["row"].to_numpy()] = part[["e", "mu0", "mu1"]].to_numpy()
        logs.append(read_json(directory / f"fold_{k}.json"))
    if not np.isfinite(nuisances).all():
        raise RuntimeError("some estimation patients have no out-of-fold prediction")
    _save_predictions(frame, nuisances, logs, config, path)


# --------------------------------------------------------------------------- command line

STAGES = ("cohort", "prose", "texts", "audit", "catalog", "extract", "benchmarks", "explicit", "winsorized", "frozen", "lora", "probe", "evaluate")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", help="comma-separated, run in the given order for each cell: " + ", ".join(STAGES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", default="101,202,303,404,505")
    parser.add_argument("--conditions", default="T1_128", help="comma-separated, for example T1_128,T2_128")
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--gamma", type=float, default=0.0)
    parser.add_argument("--llm-url", default="http://127.0.0.1:8021/v1")
    parser.add_argument("--workers", type=int, default=160, help="concurrent LLM requests")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--jobs", type=int, default=8, help="processes for the drop-one screen")
    parser.add_argument("--audit-sample", type=int, default=100)
    args = parser.parse_args(argv)
    stages = args.stages.split(",")
    unknown = set(stages) - set(STAGES)
    if unknown:
        parser.error(f"unknown stages: {sorted(unknown)}")
    seeds, conditions = [int(s) for s in args.seeds.split(",")], args.conditions.split(",")
    for condition in conditions:
        parse_condition(condition)
    config, paths = ExperimentConfig(n=args.n, gamma=args.gamma), Paths(args.out.resolve())
    save_config(paths, config)

    def model() -> Any:
        from .llm import LanguageModel
        return LanguageModel(args.llm_url, config.language_model, args.workers)

    def timed(stage: str, seed: int, condition: str, function: Any, *arguments: Any) -> None:
        began = time.time()
        function(paths, *arguments)
        print(f"[{time.strftime('%H:%M:%S')}] {stage} seed={seed} {condition} {time.time() - began:.0f}s", flush=True)

    for seed in seeds:
        for stage in stages:
            if stage == "cohort":
                timed(stage, seed, "", stage_cohort, config, seed)
            elif stage == "prose":
                timed(stage, seed, "", stage_prose, config, seed, model())
            elif stage == "benchmarks":
                timed(stage, seed, "", stage_oracle_benchmarks, config, seed)
        for condition in conditions:
            for stage in stages:
                if stage == "texts":
                    timed(stage, seed, condition, stage_texts, config, seed, condition)
                elif stage == "audit":
                    timed(stage, seed, condition, stage_audit, seed, condition, model(), args.audit_sample)
                elif stage == "catalog":
                    timed(stage, seed, condition, stage_catalog, config, seed, condition, model())
                elif stage == "extract":
                    for source in ("supplied", "discovered"):
                        timed(f"{stage}:{source}", seed, condition, stage_extract, config, seed, condition, model(), source)
                elif stage == "explicit":
                    for source in ("supplied", "discovered"):
                        timed(f"{stage}:{source}", seed, condition, stage_explicit, config, seed, condition, source, args.jobs)
                elif stage == "winsorized":
                    timed(stage, seed, condition, stage_winsorized, config, seed, condition)
                elif stage == "frozen":
                    timed(stage, seed, condition, stage_frozen, config, seed, condition, args.device)
                elif stage == "probe":
                    timed(stage, seed, condition, stage_probe, config, seed, condition)
                elif stage == "lora":
                    timed(stage, seed, condition, stage_lora, config, seed, condition, args.device)
    if "evaluate" in stages:
        from .evaluate import evaluate

        summary = evaluate(paths, config, seeds, ProbabilityDGP(gamma=config.gamma).population())
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    record(paths, args.stages.replace(",", "-"), arguments=vars(args))
