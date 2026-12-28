from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from oci.text_recovery import evaluate, extraction, prose
from oci.text_recovery.config import (ExperimentConfig, Paths, TrainingConfig, assert_no_oracle_columns, load_observed,
                                      save_config)
from oci.text_recovery.texts import Assembler, filler_sentences, patient_rng, split_sentences, t1_segments
from synthetic_data.probability_dgp import ProbabilityDGP, generate_probability_cohort


class WordTokenizer:
    """One token per word or punctuation mark."""

    def __call__(self, texts, add_special_tokens=False, truncation=False):
        return {"input_ids": [re.findall(r"\w+|[^\w\s]", text) for text in texts]}


# ---------------------------------------------------------------- data generating process

def test_population_quantities_match_the_design():
    population = ProbabilityDGP().population()
    assert population["ate"] == pytest.approx(0.20)
    assert population["unadjusted_difference"] == pytest.approx(0.36)
    assert population["confounding_bias"] == pytest.approx(0.16)


def test_cohort_probabilities_and_pairing_across_gamma():
    constant = generate_probability_cohort(20000, 101, ProbabilityDGP())
    modified = generate_probability_cohort(20000, 101, ProbabilityDGP(gamma=0.15))
    assert set(constant["propensity"].round(6)) == {0.1, 0.5, 0.9}
    assert constant["p0"].between(0.1 - 1e-9, 0.5 + 1e-9).all() and constant["p1"].between(0.3 - 1e-9, 0.7 + 1e-9).all()
    assert (constant["tau"] == 0.2).all() and set(modified["tau"].round(6)) == {0.05, 0.35}
    shared = ["C1", "C2", "M", "D1", "D2", "treatment", "uniform_outcome", "y0"]
    pd.testing.assert_frame_equal(constant[shared], modified[shared])
    crude = constant.loc[constant.treatment == 1, "outcome"].mean() - constant.loc[constant.treatment == 0, "outcome"].mean()
    assert crude == pytest.approx(0.36, abs=0.03)


def test_invalid_probabilities_are_refused():
    with pytest.raises(ValueError, match="leave"):
        ProbabilityDGP(gamma=0.35)


# ---------------------------------------------------------------- text

def test_filler_is_neutral_and_disjoint_from_the_facts():
    text = " ".join(filler_sentences())
    assert len(filler_sentences()) > 300
    assert not re.search(r"\d|\b(left|right|alone|family|hand|ecog|creatinine|carcinoma|patient|treatment)\b", text, re.I)


@pytest.mark.parametrize("target", [128, 512, 2048])
def test_assembled_documents_keep_every_fact_once_within_tolerance(target):
    assembler = Assembler(WordTokenizer(), 0.05)
    row = {"C1": 1, "C2": -1, "M": 1, "D1": -1, "D2": 1}
    positions = set()
    for index in range(30):
        rng = patient_rng(101, target, index)
        segments = t1_segments(row, rng)
        text = assembler.assemble(segments, target, rng)
        assert all(text.count(segment) == 1 for segment in segments)
        assert 0.95 * target <= assembler.lengths([text])[0] <= 1.05 * target
        positions.add(text.index("ECOG"))
    assert len(positions) > 10


def test_text_randomness_does_not_depend_on_the_values():
    assembler = Assembler(WordTokenizer(), 0.05)

    def order(row):
        return [s.split(":")[0] for s in t1_segments(row, patient_rng(7, 128, 3))]

    low, high = dict.fromkeys(["C1", "C2", "M", "D1", "D2"], -1), dict.fromkeys(["C1", "C2", "M", "D1", "D2"], 1)
    assert order(low) == order(high)
    with pytest.raises(ValueError, match="fact text"):
        assembler.assemble(["word " * 200], 128, patient_rng(7, 128, 3))


ROW = {"C1": 1, "C2": -1, "M": 1, "D1": -1, "D2": 1}
GOOD = ("The patient lives with family and has an ECOG performance status of 0. They are left-handed. Creatinine clearance "
        "was measured at 40 mL/min, and tumor histology showed adenocarcinoma.")


def test_core_validator_accepts_a_faithful_core():
    assert prose.validate_core(GOOD, ROW) == []
    assert len(split_sentences(GOOD)) == 3 and " ".join(split_sentences(GOOD)) == GOOD


@pytest.mark.parametrize("old,new", [
    ("of 0", "of 2"), ("40 mL/min", "90 mL/min"), ("adenocarcinoma", "squamous cell carcinoma"), ("left-handed", "right-handed"),
    ("with family", "alone"), (" They are left-handed.", ""), ("The patient lives", "The 64-year-old patient lives"),
    ("They are", "She is"), ("adenocarcinoma", "stage IV adenocarcinoma"),
    ("adenocarcinoma.", "adenocarcinoma, so gemcitabine is planned."), ("40 mL/min", "40 mL/min/1.73 m2")])
def test_core_validator_rejects_errors(old, new):
    assert prose.validate_core(GOOD.replace(old, new), ROW)


# ---------------------------------------------------------------- isolation

def test_estimator_inputs_refuse_oracle_columns_and_misaligned_texts(tmp_path):
    paths = Paths(tmp_path)
    frame = pd.DataFrame({"patient_id": ["a", "b"], "treatment": [0, 1], "outcome": [1, 0], "role": "estimation", "fold": [0, 1]})
    paths.observed(1).parent.mkdir(parents=True)
    frame.assign(C1=1).to_parquet(paths.observed(1))
    with pytest.raises(ValueError, match="oracle columns"):
        load_observed(paths, 1)
    frame.to_parquet(paths.observed(1))
    paths.text(1, "T1_128").parent.mkdir(parents=True)
    pd.DataFrame({"patient_id": ["b", "a"], "text": ["x", "y"], "n_tokens": [1, 1]}).to_parquet(paths.text(1, "T1_128"))
    with pytest.raises(ValueError, match="do not match"):
        load_observed(paths, 1, "T1_128")
    with pytest.raises(ValueError):
        assert_no_oracle_columns(pd.DataFrame({"tau": [1]}), "x")


def test_settings_cannot_change_within_an_output_directory(tmp_path):
    save_config(Paths(tmp_path), ExperimentConfig())
    save_config(Paths(tmp_path), ExperimentConfig())
    with pytest.raises(ValueError, match="different settings"):
        save_config(Paths(tmp_path), ExperimentConfig(n=10))


def test_cohort_stage_separates_truth_and_partitions_patients(tmp_path):
    from oci.text_recovery.pipeline import stage_cohort

    paths, config = Paths(tmp_path), ExperimentConfig(n=500)
    stage_cohort(paths, config, 101)
    observed = load_observed(paths, 101)
    assert set(observed.columns) == {"patient_id", "treatment", "outcome", "role", "fold"}
    assert (observed["role"] == "discovery").sum() == 100
    assert observed.loc[observed["role"] == "estimation", "fold"].value_counts().tolist() == [80] * 5
    assert (observed.loc[observed["role"] == "discovery", "fold"] == -1).all()


# ---------------------------------------------------------------- extraction

FEATURES = extraction.supplied_features()


def test_cells_keep_four_states():
    ecog, clearance, histology = FEATURES[0], FEATURES[1], FEATURES[2]
    assert extraction.parse_cell(2, ecog) == ("2", "observed")
    assert extraction.parse_cell(2.0, ecog) == ("2", "observed")
    assert extraction.parse_cell("40 mL/min", clearance) == (40.0, "observed")
    assert extraction.parse_cell("squamous_cell carcinoma", histology) == ("Squamous cell carcinoma", "observed")
    assert extraction.parse_cell(None, ecog) == (None, "not_documented")
    assert extraction.parse_cell("documented_unknown", ecog) == (None, "documented_unknown")
    for value, feature in ((7, ecog), ("40 to 90", clearance), (True, clearance), ("sarcoma", histology)):
        with pytest.raises(ValueError):
            extraction.parse_cell(value, feature)


class FakeModel:
    """Replies per patient; the reply may change after a repair request."""

    def __init__(self, replies):
        self.replies, self.prompts = replies, []

    def map(self, function, items):
        return [function(item) for item in items]

    def validated(self, messages, validate, *, max_tokens, repairs, temperature=0.0, response_format=None):
        self.prompts.append(messages[-1]["content"])
        problems = []
        for reply in self.replies.pop(0)[:repairs + 1]:
            try:
                return validate(reply), problems
            except ValueError as error:
                problems.append(str(error))
        return None, problems


def test_extraction_salvages_valid_cells_and_marks_failures():
    good = {"ecog performance status": 0, "creatinine clearance": 90, "tumor histology": None,
            "handedness": "documented_unknown", "living arrangement": "Lives alone"}
    bad = {**good, "tumor histology": "sarcoma"}
    model = FakeModel([[good], [bad, bad, bad]])
    frame = pd.DataFrame({"patient_id": ["a", "b"], "text": ["note a", "note b"], "treatment": [1, 0]})
    values = extraction.extract(frame, FEATURES, model)
    assert values["tumor_histology__state"].tolist() == ["not_documented", "failure"]
    assert values["handedness__state"].tolist() == ["documented_unknown"] * 2
    assert values["creatinine_clearance"].tolist() == [90.0, 90.0]
    assert values["ecog_performance_status"].tolist() == ["0", "0"]
    assert "note a" in model.prompts[0] and "treatment" not in model.prompts[0].split("Patient record")[1].split("End of")[0]


def test_one_invalid_merge_group_does_not_discard_the_valid_ones():
    from oci.text_recovery.catalog import valid_merge_groups

    def variable(name, labels):
        return {"definition": {
            "name": name, "description": f"{name}.", "value_type": "binary", "unit": None, "categories": labels,
            "label_definitions": {label: {"meaning": f"is {label}", "established_by": f"text says {label}"} for label in labels},
            "measurement_definition": "Record it.", "missing_value_rule": "Null when absent.",
            "conflict_resolution": {"strategy": "latest", "positive_category": None}}}

    members = {"V01": variable("handedness", ["Left", "Right"]), "V02": variable("dominant_hand", ["Left", "Right"]),
               "V03": variable("residence", ["Alone", "Family"]), "V04": variable("tumor_type", ["Squamous", "Adenocarcinoma"])}
    good = {"members": ["V01", "V02"], "reason": "same", "definition": members["V01"]["definition"],
            "category_crosswalk": [{"member": m, "member_label": x, "shared_label": x} for m in ("V01", "V02") for x in ("Left", "Right")]}
    bad = {"members": ["V03", "V04"], "reason": "wrong", "definition": members["V03"]["definition"], "category_crosswalk": []}
    valid, problems = valid_merge_groups({"groups": [good, bad, {"members": ["V03"]}]}, members)
    assert [group["members"] for group in valid] == [["V01", "V02"]] and len(problems) == 1
    valid, problems = valid_merge_groups({"groups": [good, good]}, members)
    assert len(valid) == 1 and "more than one group" in problems[0]


def test_winsorizing_keeps_a_misread_number_from_setting_the_scale():
    number = np.tile([40.0, 90.0], 1000)
    number[:10:2] = 57600.0
    values = pd.DataFrame({"x": number, "x__state": "observed"})
    features, rows = [{"name": "x", "value_type": "continuous"}], np.arange(len(number))
    plain, _ = extraction.design_matrix(values, features, rows)
    clipped, _ = extraction.design_matrix(values, features, rows, winsorize=0.01)
    low, high = number == 40.0, number == 90.0
    assert abs(plain[high].mean() - plain[low].mean()) < 0.1
    assert clipped[high].mean() - clipped[low].mean() == pytest.approx(2.0, abs=0.01)


def test_design_matrix_learns_only_from_training_rows():
    n = 60
    values = pd.DataFrame({
        "x": pd.array([10.0] * 30 + [1000.0] * 29 + [None], dtype="Float64"), "x__state": ["observed"] * 59 + ["not_documented"],
        "h": pd.array((["A", "B"] * 15) + ["C"] * 30, dtype="string"), "h__state": ["observed"] * n})
    features = [{"name": "x", "value_type": "continuous"}, {"name": "h", "value_type": "categorical"}]
    train = np.arange(30)
    matrix, owners = extraction.design_matrix(values, features, train)
    # x is constant in training and C is never seen there, so neither has a column.
    assert owners == ["h", "h"] and (matrix[30:] == 0).all()
    everything, owners = extraction.design_matrix(values, features, np.arange(n))
    # One undocumented row is too rare for its own indicator.
    assert np.isfinite(everything).all() and owners.count("x") == 1


# ---------------------------------------------------------------- nuisances and effects

torch = pytest.importorskip("torch")


def test_only_the_factual_outcome_head_is_trained():
    from oci.text_recovery.heads import losses

    logits = torch.zeros(4, 3, requires_grad=True)
    sum(losses(logits, torch.tensor([1., 1., 0., 0.]), torch.tensor([1., 0., 1., 0.]))).mean().backward()
    assert (logits.grad[:2, 1] == 0).all() and (logits.grad[2:, 2] == 0).all()
    assert (logits.grad[:2, 2] != 0).all() and (logits.grad[2:, 1] != 0).all()


def test_true_values_with_shared_heads_remove_the_confounding():
    from oci.text_recovery.estimate import ate, score_frame, unadjusted
    from oci.text_recovery.heads import cross_fit, drop_one_screen

    cohort = generate_probability_cohort(4000, 11, ProbabilityDGP())
    a, y = cohort["treatment"].to_numpy(), cohort["outcome"].to_numpy()
    fold = np.random.default_rng(0).permutation(np.arange(4000) % 5)
    seen = []

    def build(train):
        seen.append(set(train))
        return cohort[["C1", "C2", "M", "D1", "D2"]].to_numpy(np.float32)

    nuisances, logs = cross_fit(build, a, y, fold, TrainingConfig(), 11)
    assert all(not (rows & set(np.flatnonzero(fold == k))) for k, rows in enumerate(seen))
    result = ate(score_frame(cohort["patient_id"], fold, a, y, nuisances, 0.02)["aipw_score"].to_numpy())
    assert abs(result["estimate"] - 0.2) < 3.5 * result["standard_error"]
    assert unadjusted(a, y)["estimate"] > 0.3
    assert np.mean((nuisances[:, 0] - cohort["propensity"]) ** 2) < 0.005

    x = cohort[["C1", "M"]].to_numpy(np.float32)
    screen = drop_one_screen(lambda train: (x, ["C1", "M"]), a, y, fold, {"C1": ["C1"], "M": ["M"]}, TrainingConfig(), 11, inner=2)
    assert {row["concept"]: row["candidate_confounder"] for row in screen}["C1"]
    assert screen[0]["treatment_loss_change"] > screen[1]["treatment_loss_change"]


def test_screen_removes_recodings_together():
    from oci.text_recovery.heads import drop_one_screen

    cohort = generate_probability_cohort(4000, 12, ProbabilityDGP())
    levels = {name: pd.array(np.where(cohort[c] > 0, "a", "b"), dtype="string")
              for name, c in (("ecog", "C1"), ("performance", "C1"), ("clearance", "C2"), ("home", "D2"))}
    values = pd.DataFrame({**levels, **{f"{name}__state": ["observed"] * 4000 for name in levels}})
    features = [{"name": name, "value_type": "categorical"} for name in levels]
    groups = extraction.redundancy_groups(values, features)
    assert groups["ecog"] == groups["performance"] == ["ecog", "performance"] and groups["home"] == ["home"]
    fold = np.random.default_rng(0).permutation(np.arange(4000) % 5)
    screen = drop_one_screen(lambda train: extraction.design_matrix(values, features, train), cohort["treatment"].to_numpy(),
                             cohort["outcome"].to_numpy(), fold, groups, TrainingConfig(), 12, inner=2)
    assert {row["concept"] for row in screen if row["candidate_confounder"]} == {"ecog", "performance", "clearance"}


def test_rare_states_get_no_column():
    n = 1000
    state = ["failure"] * 2 + ["observed"] * (n - 2)
    values = pd.DataFrame({"h": pd.array([None, None] + ["A", "B"] * (n // 2 - 1), dtype="string"), "h__state": state})
    matrix, _ = extraction.design_matrix(values, [{"name": "h", "value_type": "categorical"}], np.arange(n))
    assert matrix.shape[1] == 2 and (matrix[:2] == 0).all()


def test_validation_split_is_inside_training_and_shared():
    from oci.text_recovery.heads import validation_split

    train = np.arange(100, 200)
    fit, validation = validation_split(train, 5, 2, 0.15)
    assert len(validation) == 15 and set(fit) | set(validation) == set(train) and not set(fit) & set(validation)
    assert (validation_split(train, 5, 2, 0.15)[1] == validation).all()


# ---------------------------------------------------------------- evaluation

def test_value_map_comes_from_pilot_patients_and_is_scored_on_others():
    truth = pd.DataFrame({"C1": [1, 1, -1, -1]})
    pilot = pd.DataFrame({"ecog": ["0", "0", "2"]})
    values = pd.DataFrame({"ecog": pd.array(["0", "2", "2", None], dtype="string"),
                           "ecog__state": ["observed"] * 3 + ["not_documented"]})
    report = evaluate.value_accuracy(values, "ecog", "C1", truth, pilot, pd.DataFrame({"C1": [1, 1, -1]}))
    assert report["value_map"] == {"0": 1, "2": -1}
    assert report["accuracy"] == 0.5 and report["accuracy_when_observed"] == pytest.approx(2 / 3)
    assert report["not_documented_rate"] == 0.25


def test_concept_patterns_separate_the_variables():
    for text, expected in (("ecog performance status", ["C1"]), ("creatinine clearance", ["C2"]), ("tumor histology", ["M"]),
                           ("handedness", ["D1"]), ("living arrangement", ["D2"]), ("document index", [])):
        assert evaluate.concepts_named(text) == expected


def test_perfect_probabilities_have_zero_oracle_error():
    cohort = generate_probability_cohort(5000, 3, ProbabilityDGP())
    from oci.text_recovery.estimate import score_frame

    frame = score_frame(cohort["patient_id"], np.zeros(5000), cohort["treatment"].to_numpy(), cohort["outcome"].to_numpy(),
                        cohort[["propensity", "p0", "p1"]].to_numpy(), 0.02)
    metrics = evaluate.nuisance_metrics(frame, cohort, 0.02, 0.2)
    assert metrics["propensity_mse"] == metrics["mu0_mse"] == metrics["clipped_fraction"] == 0
    assert abs(metrics["bias"]) < 4 * metrics["standard_error"]
    json.dumps(metrics)


def test_recovery_follows_merge_lineage_but_needs_correct_values():
    cohort = generate_probability_cohort(400, 5, ProbabilityDGP())
    pilot_truth, truth = cohort[:200].reset_index(drop=True), cohort[200:].reset_index(drop=True)

    def table(frame):
        clearance = np.where(frame["C2"] > 0, 90.0, 40.0)
        noise = np.where(np.arange(len(frame)) % 2 == 0, "0", "2")
        return pd.DataFrame({"patient_id": frame["patient_id"], "kidney_lab": pd.array(clearance, dtype="Float64"),
                             "kidney_lab__state": "observed", "ecog": pd.array(noise, dtype="string"), "ecog__state": "observed",
                             "form": pd.array(noise, dtype="string"), "form__state": "observed"})

    names = {"kidney_lab": ["creatinine_clearance", "serum_creatinine"], "ecog": ["ecog_performance_status"], "form": ["privacy_notice"]}
    catalog = {"features": [{"name": n, "description": "A value."} for n in names], "candidates": [{"name": "creatinine_clearance"}],
               "variables": [{"name": n, "origin_candidates": o, "pilot_observed_fraction": 1.0} for n, o in names.items()],
               "pilot": json.loads(json.dumps(table(pilot_truth).astype(object).to_dict("records"))), "counts": {}, "usage": {},
               "dropped_definitions": []}
    screen = [{"concept": "kidney_lab", "removed_together": ["kidney_lab"], "candidate_confounder": True}]
    report = evaluate.catalog_metrics(catalog, table(truth), truth, pilot_truth, screen)
    assert report["recovered"]["C2"] and not report["recovered"]["C1"] and report["named_in_catalog"]["C1"]
    assert report["confounder_recall"] == 0.5 and report["irrelevant_variable_names"] == ["form"]
    assert report["screen"] == {"candidates": ["kidney_lab"], "precision": 1.0, "confounder_recall": 0.5}
