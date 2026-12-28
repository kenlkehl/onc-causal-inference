"""Oracle evaluation of frozen outputs. Nothing here feeds back into a method.

Every file is hashed before the truth is read; results go to ``evaluation/``.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import ExperimentConfig, Paths, read_json, sha256, write_json, write_parquet
from .estimate import ate, unadjusted

ORACLE_CONDITION = "oracle"
# The frozen semantic mapping: which catalog names denote which generating variable.
CONCEPT_PATTERNS = {
    "C1": r"ecog|performance[ _]status",
    "C2": r"creatinine[ _]clearance|\bcrcl\b|(renal|kidney)[ _]function|glomerular|\be?gfr\b",
    "M": r"histolog|adenocarcinoma|squamous|(tumou?r|cancer|carcinoma)[ _](cell[ _])?type|cell[ _]type|patholog",
    "D1": r"handed|dominant[ _]hand|hand[ _](dominance|preference)|laterality[ _]of[ _]hand",
    "D2": r"living|lives|household|cohabit|residen|home[ _]situation|social[ _]support",
}


def concepts_named(text: str) -> list[str]:
    return [name for name, pattern in CONCEPT_PATTERNS.items() if re.search(pattern, text.lower())]


def log_loss(target: np.ndarray, probability: np.ndarray) -> float:
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return float(-np.mean(target * np.log(p) + (1 - target) * np.log(1 - p)))


def calibration_error(target: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins."""

    parts = np.array_split(np.argsort(probability, kind="stable"), bins)
    return float(sum(len(part) * abs(target[part].mean() - probability[part].mean()) for part in parts if len(part))
                 / len(target))


def nuisance_metrics(prediction: pd.DataFrame, truth: pd.DataFrame, clip: float, population_ate: float) -> dict[str, Any]:
    if prediction["patient_id"].tolist() != truth["patient_id"].tolist():
        raise ValueError("predictions and truth cover different patients")
    a, y = prediction["treatment"].to_numpy(), prediction["outcome"].to_numpy()
    e, mu0, mu1 = (prediction[name].to_numpy() for name in ("e", "mu0", "mu1"))
    factual, result = np.where(a == 1, mu1, mu0), ate(prediction["aipw_score"].to_numpy())
    sample_effect = float((truth["y1"] - truth["y0"]).mean())
    return {
        **result, "bias": result["estimate"] - population_ate,
        "covers": bool(result["lower"] <= population_ate <= result["upper"]),
        "interval_width": result["upper"] - result["lower"],
        "sample_average_effect": sample_effect, "sample_error": result["estimate"] - sample_effect,
        "treatment_log_loss": log_loss(a, e), "outcome_log_loss": log_loss(y, factual),
        "treatment_calibration_error": calibration_error(a, e), "outcome_calibration_error": calibration_error(y, factual),
        "propensity_mse": float(np.mean((e - truth["propensity"]) ** 2)),
        "mu0_mse": float(np.mean((mu0 - truth["p0"]) ** 2)), "mu1_mse": float(np.mean((mu1 - truth["p1"]) ** 2)),
        "clipped_fraction": float(np.mean((e < clip) | (e > 1 - clip))), "patients": len(prediction),
    }


def value_accuracy(values: pd.DataFrame, name: str, concept: str, truth: pd.DataFrame, mapping_rows: pd.DataFrame,
                   mapping_truth: pd.DataFrame) -> dict[str, Any]:
    """Accuracy on estimation patients of a value-to-truth map learned on the discovery pilot patients only."""

    def as_key(series: pd.Series) -> np.ndarray:
        return np.array([None if pd.isna(v) else (f"{float(v):g}" if isinstance(v, (int, float)) else str(v))
                         for v in series.astype(object)], dtype=object)

    pilot, target = as_key(mapping_rows[name]), mapping_truth[concept].to_numpy()
    mapping = {key: int(np.sign(target[pilot == key].mean()) or 1) for key in {k for k in pilot if k is not None}}
    keys, actual = as_key(values[name]), truth[concept].to_numpy()
    state = values[f"{name}__state"]
    mapped = np.array([mapping.get(key, 0) if key is not None else 0 for key in keys])
    observed = state.to_numpy() == "observed"
    return {"accuracy": float((mapped == actual).mean()),
            "accuracy_when_observed": float((mapped == actual)[observed].mean()) if observed.any() else None,
            "value_map": mapping, **{f"{kind}_rate": float((state == kind).mean())
                                     for kind in ("not_documented", "documented_unknown", "failure")}}


def supplied_accuracy(values: pd.DataFrame, truth: pd.DataFrame) -> dict[str, Any]:
    """Exact accuracy for the supplied-concept extraction, whose labels are known in advance."""

    labels = {"C1": ("ecog_performance_status", ("2", "0")), "M": ("tumor_histology", ("Squamous cell carcinoma", "Adenocarcinoma")),
              "D1": ("handedness", ("Left-handed", "Right-handed")), "D2": ("living_arrangement", ("Lives alone", "Lives with family"))}
    result = {}
    for concept, (name, options) in labels.items():
        expected = np.where(truth[concept] > 0, options[1], options[0])
        result[concept] = {"accuracy": float((values[name].fillna("").to_numpy(dtype=object) == expected).mean())}
    number = values["creatinine_clearance"].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    expected_number = np.where(truth["C2"] > 0, 90.0, 40.0)
    result["C2"] = {"accuracy": float((number == expected_number).mean()),
                    "mean_absolute_error_when_observed": float(np.nanmean(np.abs(number - expected_number)))}
    for concept, name in (("C1", "ecog_performance_status"), ("C2", "creatinine_clearance"), ("M", "tumor_histology"),
                          ("D1", "handedness"), ("D2", "living_arrangement")):
        state = values[f"{name}__state"]
        result[concept].update({f"{kind}_rate": float((state == kind).mean())
                                for kind in ("not_documented", "documented_unknown", "failure")})
    return result


def catalog_metrics(catalog: Mapping[str, Any], values: pd.DataFrame, truth: pd.DataFrame, pilot_truth: pd.DataFrame,
                    screen: Sequence[Mapping[str, Any]] | None, *, threshold: float = 0.9) -> dict[str, Any]:
    """Coverage of the generating variables, kept separate from causal-variable selection precision."""

    pilot = pd.DataFrame(catalog["pilot"])
    descriptions = {feature["name"]: feature["description"] for feature in catalog["features"]}
    lineage = {row["name"]: row["origin_candidates"] for row in catalog["variables"]}
    # A variable may denote a concept by its name, its description, or the names
    # of the candidates merged into it; whether it recovers the concept is then
    # decided by its extracted values.
    denoted = {name: concepts_named(" ; ".join([name, description, *lineage[name]]).replace("_", " "))
               for name, description in descriptions.items()}
    matches: dict[str, list[dict[str, Any]]] = {concept: [] for concept in CONCEPT_PATTERNS}
    for name in descriptions:
        for concept in denoted[name]:
            matches[concept].append({"variable": name, **value_accuracy(values, name, concept, truth, pilot, pilot_truth)})
    recovered = {concept: any(m["accuracy"] >= threshold for m in rows) for concept, rows in matches.items()}
    proposed = {concept: any(concept in concepts_named(c["name"].replace("_", " ")) for c in catalog["candidates"])
                for concept in CONCEPT_PATTERNS}
    origin_sets = [{concept for origin in row["origin_candidates"] for concept in concepts_named(origin.replace("_", " "))}
                   for row in catalog["variables"]]
    result = {
        "proposed_by_discovery": proposed, "recovered": recovered,
        "named_in_catalog": {concept: bool(rows) for concept, rows in matches.items()},
        "confounder_recall": (recovered["C1"] + recovered["C2"]) / 2, "both_confounders": recovered["C1"] and recovered["C2"],
        "matches": matches, "duplicate_variables": sum(max(0, sum(m["accuracy"] >= threshold for m in rows) - 1) for rows in matches.values()),
        "variables_with_mixed_origins": sum(len(s) > 1 for s in origin_sets),
        "irrelevant_variables": sum(not concepts for concepts in denoted.values()),
        "irrelevant_variable_names": [name for name, concepts in denoted.items() if not concepts],
        "variables_never_observed_in_pilot": sum(row["pilot_observed_fraction"] == 0 for row in catalog["variables"]),
        "counts": catalog["counts"], "usage": catalog["usage"],
        "rejected_definitions": len(catalog["dropped_definitions"]),
    }
    if screen is not None:
        chosen = [row["concept"] for row in screen if row["candidate_confounder"]]
        # Recodings of one another were tested as one unit, so they count once.
        units = {tuple(row["removed_together"]) for row in screen if row["candidate_confounder"]}
        carries = {c: {m["variable"] for m in matches[c] if m["accuracy"] >= threshold} for c in ("C1", "C2")}
        true = carries["C1"] | carries["C2"]
        found = {c for c in ("C1", "C2") if carries[c] & set(chosen)}
        result["screen"] = {"candidates": chosen, "precision": (sum(bool(set(unit) & true) for unit in units) / len(units)) if units else None,
                            "confounder_recall": len(found) / 2}
    return result


def evaluate(paths: Paths, config: ExperimentConfig, seeds: Sequence[int], population: Mapping[str, float]) -> pd.DataFrame:
    files = sorted(p for p in paths.root.glob("seed_*/**/*") if p.is_file() and p.suffix in {".parquet", ".json"})
    files += sorted((paths.root / "oracle" / "predictions").glob("**/*.parquet"))
    write_json({str(p.relative_to(paths.root)): sha256(p) for p in files}, paths.evaluation / "frozen_hashes.json")
    rows, catalogs, extractions = [], [], []
    for seed in seeds:
        if not paths.oracle(seed).exists():
            continue
        observed, oracle = pd.read_parquet(paths.observed(seed)), pd.read_parquet(paths.oracle(seed))
        estimation = (observed["role"] == "estimation").to_numpy()
        truth = oracle[estimation].reset_index(drop=True)
        a, y = (observed.loc[estimation, c].to_numpy() for c in ("treatment", "outcome"))
        crude = unadjusted(a, y)
        rows.append({"seed": seed, "condition": ORACLE_CONDITION, "method": "unadjusted", **crude,
                     "bias": crude["estimate"] - population["ate"], "interval_width": crude["upper"] - crude["lower"],
                     "covers": crude["lower"] <= population["ate"] <= crude["upper"], "patients": len(a)})
        sources = [(ORACLE_CONDITION, p) for p in sorted((paths.root / "oracle" / "predictions" / f"seed_{seed}").glob("*.parquet"))]
        sources += [(p.parents[1].name, p) for p in sorted(paths.seed(seed).glob("*/predictions/*.parquet"))]
        for condition, path in sources:
            rows.append({"seed": seed, "condition": condition, "method": path.stem,
                         **nuisance_metrics(pd.read_parquet(path), truth, config.propensity_clip, population["ate"])})
        for directory in sorted(p for p in paths.seed(seed).iterdir() if p.is_dir() and p.name != "texts"):
            key = {"seed": seed, "condition": directory.name}
            supplied, discovered = directory / "extraction_supplied.parquet", directory / "extraction_discovered.parquet"
            if supplied.exists():
                extractions.append({**key, **supplied_accuracy(pd.read_parquet(supplied), truth)})
            if discovered.exists():
                catalog = read_json(directory / "catalog.json")
                pilot_ids = [row["patient_id"] for row in catalog["pilot"]]
                screen = directory / "screen.json"
                catalogs.append({**key, **catalog_metrics(
                    catalog, pd.read_parquet(discovered), truth,
                    oracle.set_index("patient_id").loc[pilot_ids].reset_index(),
                    read_json(screen) if screen.exists() else None)})
    table = pd.DataFrame(rows)
    write_parquet(table, paths.evaluation / "estimates.parquet")
    table.to_csv(paths.evaluation / "estimates.csv", index=False)
    write_json(catalogs, paths.evaluation / "catalogs.json")
    write_json(extractions, paths.evaluation / "supplied_extraction.json")
    summary = summarize(table)
    summary.to_csv(paths.evaluation / "summary.csv", index=False)
    return summary


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Exploratory means over seeds; the coverage column is a count over few seeds, not an estimate of coverage."""

    groups = []
    for (condition, method), g in table.groupby(["condition", "method"], sort=False):
        bias = g["bias"].to_numpy()
        row = {"condition": condition, "method": method, "seeds": len(g), "mean_estimate": g["estimate"].mean(),
               "mean_bias": bias.mean(), "bias_monte_carlo_se": bias.std(ddof=1) / np.sqrt(len(bias)) if len(bias) > 1 else np.nan,
               "rmse": np.sqrt(np.mean(bias**2)), "mean_standard_error": g["standard_error"].mean(),
               "covered_seeds": int(g["covers"].sum())}
        for name in ("treatment_log_loss", "outcome_log_loss", "propensity_mse", "mu0_mse", "mu1_mse",
                     "treatment_calibration_error", "outcome_calibration_error", "clipped_fraction", "sample_error"):
            row[name] = g[name].mean() if name in g else np.nan
        groups.append(row)
    return pd.DataFrame(groups)
