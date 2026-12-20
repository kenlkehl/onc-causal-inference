from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import (
    reader_diagnostics,
    reader_holdout,
    reader_membership,
    reader_summary,
)


def test_prior_visits_and_exclusions():
    people = []
    for i, site in enumerate(reader_holdout.NAMES):
        pool = 10000 * i + np.arange(5120)
        people.append(("reserved", "extra", Path(site), pool))
    rows = reader_membership.compare(people, ([0, 32, 4097], [0, 4097, 4098]))
    assert rows[0]["earlier_either"] == 2 and rows[0]["earlier_query"] == 1
    assert rows[1]["earlier_either"] == 2
    assert sum(r["earlier_either"] for r in rows) == 4
    with pytest.raises(ValueError, match="membership"):
        reader_membership.compare(people, ([0, 10002], []))
    with pytest.raises(ValueError, match="membership"):
        reader_membership.compare(people, ([], []))


def test_distinct_cohorts():
    rows = pd.DataFrame({"cohort": list(reader_holdout.NAMES)})
    x = reader_summary.eligible(rows)
    assert len(x) == 2 and "ovary_q01" not in x.cohort.to_numpy()
    with pytest.raises(ValueError, match="missing"):
        reader_summary.eligible(rows.iloc[:2])


def test_decile_selection():
    rows = []
    for p, site in enumerate(reader_holdout.NAMES):
        labels = {
            "reader": "large",
            "method": "reference",
            "ot": "binary",
            "cohort": site,
            "policy": "random",
            "constant": False,
        }
        stats = {key: np.full((10, 2), (p + 1) * 0.10) for key in "ctd"}
        rows.append((labels, {}, stats))
    obs, total = reader_diagnostics.collect(rows)
    assert len(obs) == 3
    for tag, expected in [("all", 20.0), ("new_patients", 25.0)]:
        chosen = total[total["set"] == tag]
        assert len(chosen) == 30
        assert np.allclose(chosen.predicted, expected)
        assert np.allclose(chosen.gap_rms, 0)


def test_sensitivity_keeps_older_patients_separate(tmp_path):
    from itertools import product

    from scripts.estimator_lab import evidence_browser as page
    from scripts.estimator_lab import metrics, reader_order, study_mix
    from scripts.estimator_lab.reader_replication import summarize as repeated
    from scripts.estimator_lab.replicate_draw import two

    labels = {
        "large": "Text",
        "both": "Both",
        "full": "Text with quantities",
        "all": "Both with quantities",
    }
    methods = [*labels, "means", "routine", "both_routine", "documented"]
    plan = {"methods": labels, "text": "full", "combined": "all"}
    root = tmp_path / "evaluation/summary"
    ranking = []
    truth = np.array([[0.2, 0.4], [0.4, 0.7], [0.5, 0.9]])
    detail = []
    items = []
    again = []
    design = []
    for site, ot, policy in product(
        reader_holdout.NAMES, page.OUTCOMES, ["random", "observed"]
    ):
        facts = {
            "cohort": site,
            "ot": ot,
            "law": "new",
            "repeat": 0,
            "size": "large",
            "policy": policy,
            "censor": "none",
            "supported": True,
        }
        design.append(facts)
        err = 0.10 if site in reader_summary.NEW_PATIENTS else 0.30
        pred = truth - err
        pred[:, 1] = truth[:, 1]
        rows = two(pred, pred, truth, 1)
        for name in methods:
            scores = {}
            curve = {}
            for key, k in [("c", 0), ("t", 1), ("d", None)]:
                x, y = (
                    (pred[:, k], truth[:, k])
                    if k is not None
                    else (np.diff(pred)[:, 0], np.diff(truth)[:, 0])
                )
                scores.update(
                    {key + field: v for field, v in metrics.calibration(x, y).items()}
                )
                curve[key] = np.tile(np.array([np.mean(x), np.mean(y)]), (10, 1))
                again.append({**facts, "method": name, "channel": key, **rows[key]})
            for entry in reader_order.checked(pred, truth, scores, 1.0, ot):
                ranking.append({**facts, "method": name, **entry})
            detail.append({**facts, "method": name, **scores})
            items.append(
                (
                    {**facts, "method": "reference", "reader": name, "constant": False},
                    scores,
                    curve,
                )
            )

    frame = pd.DataFrame(detail)
    cases = pd.DataFrame(design)
    reader_summary.summarize(cases, frame, root)
    reader_summary.summarize(
        reader_summary.eligible(cases),
        reader_summary.eligible(frame),
        root / "eligible",
    )
    _, profile = reader_diagnostics.collect(items)
    direct = root / "eligible/profiles"
    direct.mkdir()
    profile[profile["set"] == "new_patients"].assign(set="all").to_csv(
        direct / "deciles.csv", index=False
    )
    repeat = root.parent / "replicate/summary/eligible"
    repeat.mkdir(parents=True)
    repeated(reader_summary.eligible(pd.DataFrame(again)), []).to_csv(
        repeat / "overall.csv", index=False
    )
    # Mirror the real bundle layout. Rank diagnostics include only new
    # people. Assign identical illustrative losses to all mechanism families.
    order_root = root / "eligible/order"
    order_root.mkdir()
    reader_order.table(reader_summary.eligible(pd.DataFrame(ranking)), []).to_csv(
        order_root / "overall.csv", index=False
    )
    pairs = [
        ("both", "all"),
        ("large", "full"),
        ("full", "all"),
        ("documented", "all"),
    ]
    by_family = [
        {
            "ot": ot,
            "policy": "both",
            "metric": metric,
            "law": law,
            "method": method,
            "cases": 4,
            "first": 0.1,
            "second": 0.1,
        }
        for ot, metric, law, method in product(
            page.OUTCOMES,
            study_mix.CHANNELS,
            study_mix.LAWS,
            (*labels, "documented"),
        )
    ]
    (tmp_path / "study_mix").mkdir()
    study_mix.write(
        tmp_path / "study_mix/changes.csv", list(study_mix.compare(pairs, by_family))
    )
    result = page.reserved(root, plan, labels)
    assert len(result["mix"]) == len(pairs)
    assert result["ranking"]["large"]["binary"]["d"]["error"] == pytest.approx(10)
    assert result["data"]["all"]["binary"]["large"]["cate"] == 10
    assert result["data"]["additional=ovarian"]["binary"]["both"]["cate"] == 30
    assert result["data"]["additional=three"]["rmst"]["large"]["cases"] == 6
    assert result["repeated"]["both"]["binary"]["d"]["cases"] == 4
