"""Patient values for frozen definitions, with Stage 2's extraction prompt and schema.

Every cell has one of four states: ``observed``, ``not_documented`` (null),
``documented_unknown``, or ``failure`` (no valid answer after the repairs).
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .llm import LanguageModel

STATES = ("observed", "not_documented", "documented_unknown", "failure")


def supplied_features() -> list[dict[str, Any]]:
    """Diagnostic only: the five generating concepts, as investigator definitions."""

    def feature(name: str, description: str, value_type: str, values: list[str], measurement: str) -> dict[str, Any]:
        return {"name": name, "description": description, "value_type": value_type, "categories_or_unit": values,
                "measurement_definition": measurement,
                "missing_value_rule": "Use null when the record does not state it.",
                "conflict_resolution": {"strategy": "latest", "positive_category": None}}

    return [
        feature("ecog_performance_status", "Baseline ECOG performance status.", "ordinal",
                ["0", "1", "2", "3", "4"], "Record the documented ECOG score."),
        feature("creatinine_clearance", "Baseline creatinine clearance.", "continuous", ["mL/min"],
                "Record the documented creatinine clearance in mL/min."),
        feature("tumor_histology", "Histologic type of the tumor.", "categorical",
                ["Adenocarcinoma", "Squamous cell carcinoma", "Other histology"],
                "Record the documented histologic type."),
        feature("handedness", "The patient's dominant hand.", "categorical",
                ["Left-handed", "Right-handed", "Ambidextrous"], "Record the documented handedness."),
        feature("living_arrangement", "With whom the patient lives.", "categorical",
                ["Lives alone", "Lives with family", "Other arrangement"],
                "Record the documented living arrangement."),
    ]


def _key(value: Any) -> str:
    return re.sub(r"[\s_\-]+", " ", str(value)).strip().casefold()


def parse_cell(value: Any, feature: Mapping[str, Any]) -> tuple[Any, str]:
    """(value, state) of one reply cell; raises ValueError for an answer outside the definition."""

    if value is None:
        return None, "not_documented"
    if isinstance(value, str) and _key(value) == "documented unknown":
        return None, "documented_unknown"
    if isinstance(value, str) and _key(value) in {"", "null", "none", "not documented", "not mentioned"}:
        if _key(value) not in {_key(c) for c in feature["categories_or_unit"] or []}:
            return None, "not_documented"
    if feature["value_type"] == "continuous":
        if isinstance(value, bool):
            raise ValueError(f"{value!r} is not a number")
        match = re.fullmatch(r"\s*[<>≤≥~]?=?\s*(-?\d+(?:\.\d+)?)\s*[^\d]*", str(value))
        if match is None or not math.isfinite(float(match.group(1))):
            raise ValueError(f"{value!r} is not a number")
        return float(match.group(1)), "observed"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    for category in feature["categories_or_unit"]:
        if _key(category) == _key(value):
            return str(category), "observed"
    raise ValueError(f"{value!r} is not one of {feature['categories_or_unit']}")


def extract(frame: pd.DataFrame, features: Sequence[Mapping[str, Any]], model: LanguageModel, *,
            per_request: int = 10, repairs: int = 2) -> pd.DataFrame:
    """One row per patient with ``<name>`` and ``<name>__state`` columns.

    Reads only ``patient_id`` and ``text``; treatments and outcomes never reach a prompt.
    """

    from oci.inference.plain_handoff_stage2_analysis import _extraction_prompt, _extraction_response_schema
    from oci.inference.stage2_clinical_prompts import label

    groups = [list(features[i:i + per_request]) for i in range(0, len(features), per_request)]
    schemas = [{"type": "json_schema", "json_schema": {"name": "extraction", "schema": _extraction_response_schema(g)}}
               for g in groups]
    texts, ids = frame["text"].tolist(), frame["patient_id"].tolist()

    def one(job: tuple[int, int]) -> dict[str, tuple[Any, str]]:
        row, g = job
        best: dict[str, tuple[Any, str]] = {}

        def validate(reply: Any) -> dict[str, tuple[Any, str]]:
            if not isinstance(reply, Mapping):
                raise ValueError("the reply must be one JSON object")
            cells, problems = {}, []
            for feature in groups[g]:
                if label(feature) not in reply:
                    problems.append(f"missing key {label(feature)!r}")
                    continue
                try:
                    cells[feature["name"]] = parse_cell(reply[label(feature)], feature)
                except ValueError as error:
                    problems.append(f"{label(feature)}: {error}")
            best.update(cells)
            if problems:
                raise ValueError("; ".join(problems))
            return cells

        messages = _extraction_prompt(definitions=groups[g], rows=[{"text": texts[row]}])
        model.validated(messages, validate, max_tokens=60 * len(groups[g]) + 100, repairs=repairs,
                        response_format=schemas[g])
        return {feature["name"]: best.get(feature["name"], (None, "failure")) for feature in groups[g]}

    jobs = [(row, g) for g in range(len(groups)) for row in range(len(texts))]
    results = model.map(one, jobs)
    columns: dict[str, Any] = {"patient_id": ids}
    cells: list[dict[str, tuple[Any, str]]] = [{} for _ in texts]
    for (row, _), result in zip(jobs, results):
        cells[row].update(result)
    for feature in features:
        name = feature["name"]
        values = [cell[name][0] for cell in cells]
        columns[name] = (pd.array(values, dtype="Float64") if feature["value_type"] == "continuous"
                         else pd.array(values, dtype="string"))
        columns[f"{name}__state"] = [cell[name][1] for cell in cells]
    return pd.DataFrame(columns)


def design_matrix(values: pd.DataFrame, features: Sequence[Mapping[str, Any]], train: np.ndarray,
                  *, rare: int = 10, winsorize: float = 0.0) -> tuple[np.ndarray, list[str]]:
    """Encode extracted values with everything learned from the ``train`` rows only.

    Returns the matrix and, per column, the concept it belongs to. Labels are
    one-hot (labels seen in fewer than ``rare`` training rows share one
    column); numbers are standardized with training-mean imputation; each
    non-value state has its own indicator. An indicator needs at least
    ``rare`` training rows on each side: standardizing one that is on in a
    few rows would give those patients extreme inputs and weights.
    ``winsorize`` clips numbers to that quantile and its complement among the
    training rows, so that a few misread values cannot set the scale.
    """

    columns, owners, indicator = [], [], []
    for feature in features:
        name = feature["name"]
        state = values[f"{name}__state"].to_numpy()
        for missing in STATES[1:]:
            columns.append((state == missing).astype(float))
            owners.append(name)
            indicator.append(True)
        if feature["value_type"] == "continuous":
            number = values[name].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
            seen = number[train][np.isfinite(number[train])]
            if winsorize > 0 and len(seen):
                low, high = np.quantile(seen, [winsorize, 1 - winsorize])
                number, seen = np.clip(number, low, high), np.clip(seen, low, high)
            center, scale = (seen.mean(), seen.std()) if len(seen) else (0.0, 0.0)
            columns.append(np.where(np.isfinite(number), number - center, 0.0) / (scale if scale > 0 else 1.0))
            owners.append(name)
            indicator.append(False)
            continue
        text = values[name].astype("string").fillna("").to_numpy(dtype=object)
        observed = state == "observed"
        counts = pd.Series(text[train][observed[train]]).value_counts()
        common = sorted(counts[counts >= rare].index)
        for level in common:
            columns.append(((text == level) & observed).astype(float))
            owners.append(name)
            indicator.append(True)
        columns.append((observed & ~np.isin(text, common)).astype(float))
        owners.append(name)
        indicator.append(True)
    matrix = np.column_stack(columns) if columns else np.zeros((len(values), 0))
    ones = matrix[train].sum(axis=0)
    keep = np.where(np.array(indicator, dtype=bool), np.minimum(ones, len(train) - ones) >= rare,
                    matrix[train].std(axis=0) > 0)
    return matrix[:, keep].astype(np.float32), [owner for owner, k in zip(owners, keep) if k]


def redundancy_groups(values: pd.DataFrame, features: Sequence[Mapping[str, Any]], threshold: float = 0.9) -> dict[str, list[str]]:
    """Variable -> all variables that are near recodings of it, itself included.

    Two variables are linked when the bias-corrected Cramer's V of their
    answers (value or non-value state) is at least ``threshold``; groups are
    connected components. Uses extracted values only, never treatments or
    outcomes.
    """

    names, codes = [feature["name"] for feature in features], {}
    for name in names:
        answer = values[name].astype("string").fillna("").to_numpy(dtype=object) + "|" + values[f"{name}__state"].to_numpy(dtype=object)
        codes[name] = pd.factorize(answer)[0]

    def association(first: str, second: str) -> float:
        table = pd.crosstab(codes[first], codes[second]).to_numpy(dtype=float)
        n, (r, c) = table.sum(), table.shape
        if min(r, c) < 2:
            return 0.0
        expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / n
        phi = max(0.0, ((table - expected) ** 2 / expected).sum() / n - (r - 1) * (c - 1) / (n - 1))
        r, c = r - (r - 1) ** 2 / (n - 1), c - (c - 1) ** 2 / (n - 1)
        return float(np.sqrt(phi / (min(r, c) - 1)))

    group = {name: {name} for name in names}
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if second not in group[first] and association(first, second) >= threshold:
                joined = group[first] | group[second]
                for name in joined:
                    group[name] = joined
    return {name: sorted(group[name]) for name in names}
