import csv
import gzip
import io
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts.estimator_lab import reader_evidence as archive


def test_narrow_allowlist_and_aggregate_content():
    names = archive.names()
    assert len(names) > 80
    assert "evaluation/summary/overall.csv" in names
    assert all(
        k.endswith(".csv") and ".." not in k and "forecasts" not in k for k in names
    )
    header = ["method", "value"]
    assert (
        archive.parse("f", [header, ["ref", "-.009"]]) == b"method,value\nref,-.009\n"
    )
    for bad in (
        [],
        [header],
        [["pAtient_ID"], ["hello"]],
        [["x", "x"], ["a", "b"]],
        [header, ["x"]],
        [header, ["a\r", "3"]],
        [header, ["=formula", "4"]],
    ):
        with pytest.raises(ValueError):
            archive.parse("f", bad)


def test_scores_only_allow_sufficient_statistics(tmp_path):
    p = tmp_path / "scores.csv.gz"
    value = dict.fromkeys(archive.SCORES, "0.125")
    value.update(
        ot="binary",
        cohort="a",
        law="b",
        policy="c",
        method="example",
        extra="do not release",
    )

    def update(*rows):
        with gzip.open(p, "wt", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(value))
            w.writeheader()
            w.writerows(rows)
        return archive.subset(p)

    out = update(value, dict(value, method="alternate"))
    assert b"do not release" not in out
    assert tuple(next(csv.DictReader(io.StringIO(out.decode())))) == archive.SCORES
    with pytest.raises(ValueError, match="repeated"):
        update(value, value)
    with pytest.raises(ValueError, match="nonfinite"):
        update(dict(value, dmse="nan"))


def test_deterministic_archive_and_integrity(tmp_path):
    path = tmp_path / "reader.zip"
    first = [("v/k.csv", b"case,avg\na,1\n"), ("protocol.json", b"{}\n")]
    archive.serialize(first, path)
    known = path.read_bytes()
    archive.serialize(first[::-1], path)
    assert path.read_bytes() == known and archive.verify(path) == 2
    with ZipFile(path, "a") as z:
        z.writestr("other", b"unexpected")
    with pytest.raises(ValueError, match="checksum"):
        archive.verify(path)
    for bad in ([], first + first, [("SHA256SUMS", b"")], [("../x", b"")]):
        with pytest.raises(ValueError):
            archive.serialize(bad, path)


def test_rebuild_uses_only_extracted_files(tmp_path, monkeypatch):
    folder = tmp_path / "dest"
    base = folder / "evaluation"
    base.mkdir(parents=True)
    sample = SimpleNamespace(root=folder, output=tmp_path / "page.html")
    plan = {"text": "a", "combined": "b", "methods": {"b": [], "a": []}}
    for key, v in [("plan", plan), ("labels", {"b": "Reader B", "a": "Reader A"})]:
        (base / (key + ".json")).write_bytes(archive.dump(v))

    def stub(args):
        assert (
            not args.partial
            and args.root == folder
            and args.reserved == base / "summary"
        )
        assert json.loads(args.plan.read_text()) == plan
        assert list(json.loads(args.labels.read_text())) == ["a", "b"]
        args.output.write_text("ok")

    monkeypatch.setattr(archive.evidence_browser, "main", stub)
    archive.render(sample.root, sample.output)
    assert sample.output.read_text() == "ok"


def test_reconstructs_a_complete_comparison(tmp_path):
    protocol = {
        "outcomes": ["binary", "continuous", "rmst"],
        "groups": ["clinic"],
        "scenarios": ["zero"],
        "policies": ["random", "observed"],
        "draws": 1,
        "plan": {"methods": {"extra": []}},
    }
    plans = ["means", "routine", "documented", "both_routine", "extra"]
    conditions = []
    scores = []
    records = []
    for ot in protocol["outcomes"]:
        unit = 1 if ot == "continuous" else 100
        for policy in protocol["policies"]:
            case = {
                "ot": ot,
                "cohort": "clinic",
                "law": "zero",
                "repeat": "0",
                "policy": policy,
            }
            valid = not (ot == "rmst" and policy == "observed")
            conditions.append(dict(case, supported=str(valid)))
            if not valid:
                continue
            for model in plans:
                # Arm zero is constant and correct. Under treatment the true
                # means are .2 and .6. Predictions are .2 and .4.
                row = dict(case, method=model, size="small", censor="none")
                for k in archive.SCORES[8:]:
                    row[k] = str(
                        0
                        if k.startswith("c")
                        else {
                            "mse": 0.02,
                            "pvar": 0.01,
                            "var": 0.04,
                            "cov": 0.02,
                            "ave": 0.01,
                            "cmse": 0.01,
                            "bias": -0.1,
                            "calsq": 0.02,
                        }[k[1:]]
                    )
                scores.append(row)
        for model in plans:
            v = unit * 0.1
            records.append(
                {
                    "ot": ot,
                    "method": model,
                    "cases": 1 if ot == "rmst" else 2,
                    "avg": v,
                    "cate": v * 2**0.5,
                    "arm": v,
                    "cal": v,
                    "cerr": 0,
                    "ccal": 0,
                    "cbias": 0,
                    "cpred": 0,
                    "clevel": 0,
                    "within": v,
                    "gain": 75,
                    "bias": -v,
                    "pred": v,
                    "slope": 2,
                    "sd": 2 * v,
                    "terr": v * 2**0.5,
                    "tcal": v * 2**0.5,
                    "tbias": -v,
                    "tpred": v,
                    "tlevel": v,
                    "tslope": 2,
                }
            )
    archive.reproduce(protocol, conditions, scores, records)
    for bad in (scores[:-1], scores + scores[:1]):
        with pytest.raises(ValueError, match="forecast"):
            archive.reproduce(protocol, conditions, bad, records)
    with pytest.raises(ValueError, match="reproduce tcal"):
        archive.reproduce(
            protocol, conditions, scores, records[:-1] + [dict(records[-1], tcal=0)]
        )
    with pytest.raises(ValueError, match="centered"):
        archive.reproduce(
            protocol, conditions, [dict(scores[0], dcov=0.01)] + scores[1:], records
        )
    with pytest.raises(ValueError, match="incomplete"):
        archive.reproduce(protocol, conditions[:-1], scores, records)

    def csvpart(label, data):
        b = io.StringIO()
        w = csv.DictWriter(b, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
        return ("evaluation/" + label + ".csv", b.getvalue().encode())

    parts = [
        csvpart("summary/draws", conditions),
        csvpart("summary/overall", records),
        csvpart("study_scores", scores),
        ("evaluation/protocol.json", archive.dump(protocol)),
        ("evaluation/plan.json", archive.dump(protocol["plan"])),
        ("evaluation/labels.json", archive.dump({"extra": "Additional"})),
    ]
    path = tmp_path / "comparison.zip"
    archive.serialize(parts, path)
    assert archive.verify(path) == len(parts)
    archive.serialize(parts[:-1] + [("evaluation/labels.json", b"{}")], path)
    with pytest.raises(ValueError, match="label"):
        archive.verify(path)


def test_release_only_designed_aggregate_trial_values():
    from itertools import product

    path = "transport_paths/rank_trial/resolution.csv"
    data = [archive.RANK_HEADER]
    for n, amp, metric in product(
        (500, 4000, 20000), (0.0, 0.03, 0.12), archive.RANK_METRICS
    ):
        data.append([str(n), str(amp), metric, "256"] + ["0"] * 12)
    assert b"predicted_statistic" in archive.parse(path, data)
    for file, rows in [
        ("ordinary.csv", data),
        (path, data[:-1]),
        (path, data + data[1:2]),
    ]:
        with pytest.raises(ValueError):
            archive.parse(file, rows)


def test_aggregate_reader_weights_are_numeric_and_complete():
    from itertools import product

    path = "transport_paths/summary/weights.csv"
    header = ["setting", "ot", "policy", "text", "combined"]
    grid = product(
        ("table", "mixed", "series"),
        ("binary", "continuous", "rmst"),
        ("random", "observed"),
    )
    data = [header, *[[*key, "0.4", "0.7"] for key in grid]]
    assert b"text_weight,combined_weight" in archive.parse(path, data)
    with pytest.raises(ValueError):
        archive.parse("notes.csv", data)
    for rows in [data[:-1], data + [data[1]], [header + ["id"], *data[1:]]]:
        with pytest.raises(ValueError):
            archive.parse(path, rows)
    for value in ("nan", "inf", "1.5", "note text"):
        with pytest.raises(ValueError):
            archive.parse(path, [header, [*data[1][:3], value, "0.5"], *data[2:]])
