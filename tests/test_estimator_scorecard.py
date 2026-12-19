import pandas as pd
import pytest

from scripts.estimator_lab import scorecard
from scripts.estimator_lab.chart_check import CASES
from scripts.estimator_lab.external import LAW


def test_standalone_results_keep_null_laws(tmp_path):
    code = "a" * 64
    (tmp_path / "experiment.txt").write_text(code)
    for family, laws in (("chart", CASES), ("external", LAW)):
        table = []
        pairs = []
        regimes = []
        strata = []
        deciles = []
        for ot in ("binary", "continuous", "rmst"):
            total = {k: 0.1 for k in scorecard.REQUIRED}
            total.update(method="selected", ot=ot, view="text", cases=20)
            table.append(total)
            for i in range(2):
                regimes.append(dict(**total, obs=i))
            for f in laws:
                row = dict(**total, law=f)
                if f == "null":
                    row["gain"] = None
                strata.append(row)
            for j in range(1, 11):
                for arm in "ctd":
                    deciles.append(
                        {
                            "component": arm,
                            "ot": ot,
                            "view": "text",
                            "decile": j,
                            "populations": 3,
                            "studies": 20,
                            "pred": j,
                            "truth": j,
                            "pred_relative": j,
                            "truth_relative": j,
                            "gap": 0,
                            "gap_lo": 0,
                            "gap_hi": 0,
                            "rms": 0,
                        }
                    )
            pairs.append(
                dict(
                    ot=ot,
                    view="text",
                    against="common",
                    reference_view="text",
                    pairs=20,
                    populations=3,
                    **{k + suffix: 0.1 for k in scorecard.PAIR for suffix in ("", "_lo", "_hi")},
                )
            )
        for k, rows in [
            ("all", table),
            ("paired", pairs),
            ("law", strata),
            ("obs", regimes),
            ("decile", deciles),
        ]:
            pd.DataFrame(rows).to_csv(tmp_path / f"{family}_{k}.csv", index=False)
    payload = scorecard.tables(tmp_path, code)
    row = payload["chart|binary|text"]
    assert row["laws"][0]["law"] == "null"
    assert row["laws"][0]["gain"] is None
    assert row["total"]["cerr"] == 0.1
    with pytest.raises(ValueError):
        scorecard.tables(tmp_path, "x" * 64)
    path = tmp_path / "local.html"
    scorecard.build(payload, code, path)
    html = path.read_text()
    assert code in html and "<!--DATA-->" not in html
    assert "src=" not in html and "fetch(" not in html
    with pytest.raises(FileExistsError):
        scorecard.build(payload, code, path)


def test_comparing_input_views_reverses_paired_intervals():
    result = {"view": "adapted", "reference_view": "indirect", "against": "selected"}
    for k in scorecard.PAIR:
        result.update({k: -2, k + "_lo": -3.2, k + "_hi": 0.1})
    data = pd.DataFrame([result, {**result, "reference_view": "adapted", "against": "common"}])
    both = scorecard.paired_views(data)
    assert len(both) == 3
    assert both.iloc[2].view == "indirect"
    assert both.iloc[2].reference_view == "adapted"
    for k in scorecard.PAIR:
        assert tuple(both.iloc[2][s] for s in (k, k + "_lo", k + "_hi")) == (2, -0.1, 3.2)
