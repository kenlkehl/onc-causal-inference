"""Small synthetic checks of the private Round 8 laws. No estimators are used."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r8_dgps as dg
from oci.swarm_pipeline.schema import PatientEncounter, PatientHistory

LAWS = dg.get_adversarial_healthcare_r8_sealed_eval_laws()
BY_NAME = {law.law_id.removeprefix("r8_"): law for law in LAWS}


def test_manifest_and_draw_contract():
    assert len(BY_NAME) == len({law.stream for law in LAWS}) == 12
    assert Counter(law.evaluation_group for law in LAWS) == {
        "null": 3,
        "powered": 4,
        "weak": 1,
        "structural": 2,
        "control": 2,
    }
    manifest = dg.compute_r8_sealed_eval_manifest()
    assert manifest == dg.compute_r8_sealed_eval_manifest()
    digest = manifest.pop("manifest_sha256")
    wire = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert digest == hashlib.sha256(wire.encode()).hexdigest()
    assert manifest["draws"] == tuple(range(8))
    assert [item["law_id"] for item in manifest["laws"]] == [law.law_id for law in LAWS]
    for bad in (-1, 8, True, False, np.bool_(True), 3.0, "1", None):
        with pytest.raises(ValueError):
            LAWS[0].sample_draw(bad)


@pytest.mark.parametrize("law", LAWS, ids=lambda law: law.law_id)
def test_census_and_centered_score(law):
    assert 800 <= law.n_ctx <= 1200 and 200 <= law.n_q <= 320
    t = dg._population(law)
    ref = dg._reference(law)
    assert len(set(map(tuple, t.x))) == len(t.x)
    assert np.all(t.mass > 0) and t.mass.sum() == pytest.approx(1)
    assert ref.ate == pytest.approx(t.mass @ t.tau)
    assert ref.randomized_sd > 0
    assert ref.cate_sd == pytest.approx(math.sqrt(t.mass @ (t.tau - ref.ate) ** 2))
    if law.evaluation_group == "structural":
        assert ref.bounds[0] < ref.ate < ref.bounds[1]
        assert ref.z is None and math.isinf(ref.eif_variance)
        return
    assert np.all((t.prop > 0) & (t.prop < 1))
    assert not np.any(t.unsupported)
    if ref.cate_sd == 0:
        assert law.evaluation_group in ("null", "control")
        assert ref.z == ref.ate == 0 and abs(ref.naive_bias) > 0.01
        assert np.array_equal(t.a0.mu, t.a1.mu)
        assert np.array_equal(t.a0.variance, t.a1.variance)
        return
    w = t.prop * (1 - t.prop)
    d = t.tau - np.average(t.tau, weights=t.mass * w)
    # Directly condition on each possible assignment for both raw moments.
    first, second = 0.0, 0.0
    for a, arm in enumerate((t.a0, t.a1)):
        weight = t.mass * (t.prop if a else 1 - t.prop)
        coeff = d * (a - t.prop)
        first += weight @ coeff**2
        second += weight @ (coeff**4 + coeff**2 * arm.residual)
    assert ref.z == pytest.approx(math.sqrt(law.n_ctx) * first / math.sqrt(second - first**2))
    if law.evaluation_group == "powered":
        assert ref.z >= 4
    if law.evaluation_group == "weak":
        assert 0 < ref.z <= 2


@pytest.mark.parametrize("law", LAWS, ids=lambda law: law.law_id)
def test_small_round_trip_and_replay(law):
    small = replace(law, n_ctx=64, n_q=24)
    study, truth = small.sample_draw(3)
    repeat, _ = small.sample_draw(np.int64(3))
    other, _ = small.sample_draw(4)
    study.validate()
    assert study.input_digest() == repeat.input_digest()
    assert study.input_digest() != other.input_digest()
    assert not np.array_equal(study.A_ctx, other.A_ctx)
    assert not study.manual_feature_names and study.study_id == truth.study_id
    assert truth.tier == "adv_r8_sealed"
    meta = truth.metadata
    assert meta["evaluation_group"] == law.evaluation_group and meta["split"] == "sealed_eval"
    assert meta["identifiable"] == (law.evaluation_group != "structural")
    assert meta["unsupported_q_mask"].dtype == np.bool_
    assert truth.ate_query == truth.cate_q.mean()
    assert truth.ate_pop == dg._reference(law).ate
    table = dg._population(law)
    index = {tuple(row): j for j, row in enumerate(table.x)}
    for context in (True, False):
        x = study.X_manual_ctx if context else study.X_manual_q
        charts = study.histories_ctx if context else study.histories_q
        if charts is None:
            assert law.evaluation_group == "control" and x.shape[1] == 216
        else:
            assert x.shape[1] == 24
            for h in charts:
                if h.encounters:
                    for v in h.encounters:
                        assert v.day <= 0
                        assert v.available_day is None or v.day <= v.available_day <= 0
        rows = [
            index[dg._read_record(law.family_id, row, None if charts is None else charts[j])]
            for j, row in enumerate(x)
        ]
        if context:
            np.testing.assert_array_equal(meta["true_prop_ctx"], table.prop[rows])
            np.testing.assert_array_equal(meta["true_y0_ctx"], table.a0.mu[rows])
            np.testing.assert_array_equal(meta["true_y1_ctx"], table.a1.mu[rows])
        else:
            np.testing.assert_array_equal(truth.prop_q, table.prop[rows])
            np.testing.assert_array_equal(truth.cate_q, table.tau[rows])
            np.testing.assert_array_equal(meta["unsupported_q_mask"], table.unsupported[rows])
    if law.outcome_type == "rmst":
        assert study.horizon == study.rmst_horizon == 364
        np.testing.assert_array_equal(study.event_ctx, study.event_indicator_ctx)
        np.testing.assert_array_equal(study.Y_ctx, study.event_time_ctx)
        assert set(study.Y_ctx[study.event_ctx == 1]) <= {42, 126, 252}
        assert set(study.Y_ctx[study.event_ctx == 0]) <= {84, 196, 364}
    else:
        assert study.horizon is study.event_ctx is study.event_time_ctx is None


@pytest.mark.parametrize("name", ["home_register", "home_transfer", "balance_training"])
def test_survival_by_complete_event_loss_cross_product(name):
    t = dg._population(BY_NAME[name])
    days = np.array([42, 126, 252, 364])
    for arm in (t.a0, t.a1):
        for i, (h, g) in enumerate(zip(arm.hazard, arm.follow)):
            p = np.array([h[0], (1 - h[0]) * h[1], (1 - h[0]) * (1 - h[1]) * h[2], np.prod(1 - h)])
            mean = p @ days
            assert mean == pytest.approx(arm.mu[i])
            assert p @ (days - mean) ** 2 == pytest.approx(arm.variance[i])
            if g[-1] == 0:
                assert name == "home_transfer" and math.isinf(arm.residual[i])
                continue
            loss = (1 - g[1], g[1] - g[2], g[2])
            after = np.array([np.average(days[j + 1 :], weights=p[j + 1 :]) for j in range(3)])
            first, second = 0.0, 0.0
            for day, prob in zip(days, p):
                for censor, chance in zip((84, 196, 364), loss):
                    residual = 0.0
                    for j, visit in enumerate(days[:-1]):
                        if visit <= min(day, censor):
                            residual += (visit - after[j]) * (int(day == visit) - h[j]) / g[j]
                    first += prob * chance * residual
                    second += prob * chance * residual**2
            assert first == pytest.approx(0, abs=1e-10)
            assert second == pytest.approx(arm.residual[i])


def test_support_gaps_and_matched_positive_controls():
    p = dg._population(BY_NAME["winter_policy"])
    j = p.x[:, 3] >= 2
    np.testing.assert_array_equal(p.unsupported, j)
    np.testing.assert_array_equal(p.prop == 0, j)
    assert np.all(dg._population(BY_NAME["winter_window"]).prop[j] == 0.022)
    lower = p.mass @ ((~j) * p.a1.mu - p.a0.mu)
    assert dg._reference(BY_NAME["winter_policy"]).bounds == pytest.approx(
        (lower, lower + p.mass[j].sum())
    )
    h = dg._population(BY_NAME["home_transfer"])
    j = (h.x[:, 0] == 1) & (h.x[:, 2] >= 2)
    np.testing.assert_array_equal(h.unsupported, j)
    assert np.all((h.prop > 0) & (h.prop < 1))
    assert np.all(h.a1.follow[j, 1:] == 0) and np.all(h.a0.follow > 0)
    assert np.all(dg._population(BY_NAME["home_register"]).a1.follow[j, 2] > 0)
    endpoints = []
    for bound in (126, 364):
        treated = h.a1.mu.copy()
        risk = h.a1.hazard[j, 0]
        treated[j] = risk * 42 + (1 - risk) * bound
        endpoints.append(h.mass @ (treated - h.a0.mu))
    assert dg._reference(BY_NAME["home_transfer"]).bounds == pytest.approx(endpoints)


def test_posterior_uses_missing_lab_and_negative_report():
    table = dg._population(BY_NAME["sugar_chart"])
    row = list(map(tuple, table.x)).index((1, 3, 2, 0, -1))
    # Three glucose checks, two high codes, no HbA1c and thirst denied.
    good = 0.45 * (4 * 0.29**3 * 0.71) * (3 * 0.19**2 * 0.81) * 0.16 * 0.57 * 0.77
    poor = 0.55 * (4 * 0.64**3 * 0.36) * (3 * 0.66**2 * 0.34) * 0.48 * 0.82 * 0.30
    post = poor / (good + poor)
    assert table.mass[row] == pytest.approx(0.45 * (good + poor))
    assert table.prop[row] == pytest.approx(0.15 + 0.44 * post + 0.12 + 0.13 - 0.06)
    for arm, p in ((table.a0, 0.36 + 0.41 * post), (table.a1, 0.64 - 0.33 * post)):
        assert arm.mu[row] == pytest.approx(p)
        assert arm.variance[row] == pytest.approx(p * (1 - p))


@pytest.mark.parametrize("family,events", [("knee", dg._knee_events), ("gait", dg._gait_events)])
def test_equal_bag_different_clinical_evidence(family, events):
    manual = np.zeros(24)

    def bag(visits):
        return Counter(c for v in visits for c in (*(v.icd10cm or ()), *(v.cpt or ())))

    for seed in range(10):
        neg, pos = [events(random.Random(seed), sign) for sign in (-1, 1)]
        assert bag(neg) == bag(pos)
        assert sorted(v.day for v in neg) == sorted(v.day for v in pos)
        for visits, sign in ((neg, -1), (pos, 1)):
            for sequence in (tuple(visits), tuple(reversed(visits))):
                chart = PatientHistory(encounters=sequence)
                assert dg._read_record(family, manual, chart)[-1] == sign


def test_ties_recency_and_no_increment():
    inj = PatientEncounter(-89, icd10cm=("J44.1",), cpt=("20610",))
    therapy = PatientEncounter(-89, icd10cm=("J44.1",), cpt=("97110",), available_day=-3)
    manual = np.zeros(24)
    for visits in ((inj, therapy), (therapy, inj)):
        h = PatientHistory(encounters=visits)
        assert dg._read_record("knee", manual, h)[-1] == 0
        assert dg._read_record("pulmonary", manual, h)[-2:] == (2, 2)
    earlier = PatientHistory(encounters=(replace(inj, day=-90), therapy))
    assert dg._read_record("pulmonary", manual, earlier)[-2:] == (2, 1)
    old = PatientHistory(encounters=(replace(inj, day=-450), therapy))
    assert dg._read_record("pulmonary", manual, old)[-2:] == (1, 1)
    data = dg._history("function", (0, -1, 1), random.Random(13), random.Random(14), False)
    for feed in (None, (), earlier.encounters):
        assert dg._read_record("function", manual, replace(data, encounters=feed)) == (0, -1, 1)


def test_billing_shift_preserves_register_and_changes_capture():
    manual = np.zeros(24)
    for k in (2, 7):
        row = (0, -1, k, 2)
        recorded = [0, 0]
        for query in (False, True):
            for seed in range(24):
                h = dg._history("renal", row, random.Random(seed), random.Random(seed + 100), query)
                assert dg._read_record("renal", manual, h) == row
                recorded[query] += sum(v.cpt is not None for v in h.encounters)
        assert (recorded[0] > recorded[1]) == (k >= 4)


@pytest.mark.parametrize(
    "name,expected_rmse",
    [("knee_course", 4.929765), ("knee_margin", 0.437318), ("balance_training", 100.010109)],
)
def test_effect_information_lost_with_sign_hidden(name, expected_rmse):
    t = dg._population(BY_NAME[name])
    positive, negative = t.x[:, 2] == 1, t.x[:, 2] == -1
    np.testing.assert_array_equal(t.x[positive, :2], t.x[negative, :2])
    np.testing.assert_array_equal(t.mass[positive], t.mass[negative])
    # Condition on the first two coordinates and the absolute sign.
    mse = (2 * t.mass[positive]) @ ((t.tau[positive] - t.tau[negative]) / 2) ** 2
    assert math.sqrt(mse) == pytest.approx(expected_rmse, abs=1e-6)


@pytest.mark.parametrize(
    "name,expected_risk", [("winter_policy", 0.14830474), ("home_transfer", 0.210787115)]
)
def test_irreducible_error_for_coarsened_support_labels(name, expected_risk):
    t = dg._population(BY_NAME[name])
    # The discarded last coordinate is recent flare count or home visit count.
    masses = {}
    for row, p, gap in zip(t.x, t.mass, t.unsupported):
        masses.setdefault(tuple(row[:-1]), [0.0, 0.0])[int(gap)] += p
    assert sum(min(pair) for pair in masses.values()) == pytest.approx(expected_risk, abs=1e-8)
