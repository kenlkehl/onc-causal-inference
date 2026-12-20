import csv
from itertools import product

import pytest

from scripts.estimator_lab import evidence_browser as report


def sample_comparison(root):
    """Artificial display data with three correctly paired forecast summaries."""
    folder = root / "transport_paths/summary"
    folder.mkdir(exist_ok=True, parents=True)
    families = ("table", "series", "mixed")
    methods = [
        "means",
        *[
            s + "_" + k
            for s, k in product(
                ("text", "combined"), ("base", "half", "curves", "adaptive")
            )
        ],
    ]
    for name in ("balanced", "setting", "policy"):
        with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "setting",
                    "policy",
                    "origin",
                    "ot",
                    "method",
                    "cases",
                    *report.FIELDS,
                ],
            )
            writer.writeheader()
            for ot, s, p, m in product(
                report.OUTCOMES,
                families if name != "balanced" else [""],
                ("observed", "random") if name == "policy" else [""],
                methods,
            ):
                unit = 0.055 if ot == "continuous" else 1.0
                factor = {
                    "base": 1.20,
                    "half": 1.03,
                    "curves": 1.07,
                    "adaptive": 1.05,
                    "means": 1.35,
                }[m.split("_")[-1]]
                e = unit * factor
                out = dict.fromkeys(report.FIELDS, 1.0)
                out.update(
                    cate=5 * e,
                    within=4 * e,
                    avg=3 * e,
                    cerr=8 * e,
                    terr=9 * e,
                    ccal=2.5 * e,
                    tcal=2.7 * e,
                    cases={"balanced": 36, "setting": 12, "policy": 6}[name],
                    method=m,
                    setting=s,
                    policy=p,
                    origin="external",
                    ot=ot,
                    sd=5 * unit,
                )
                writer.writerow(out)
    return folder


def test_transfer_consistency(tmp_path):
    folder = sample_comparison(tmp_path)
    panel = report.time_comparison(tmp_path)
    assert set(panel["data"]) == set(panel["terms"])
    assert panel["blend"] and panel["focus"] == "text_half"
    assert len(panel["data"]) == 10
    original = (folder / "balanced.csv").read_text()
    for key, value in [("cases", 35), ("ccal", 0.0)]:
        with (folder / "balanced.csv").open("w", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(original.splitlines()))
            rows[0][key] = value
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(ValueError):
            report.time_comparison(tmp_path)


def test_reject_incompatible_mixture(tmp_path):
    folder = sample_comparison(tmp_path)
    data = folder / "policy.csv"
    rows = list(csv.DictReader(data.read_text().splitlines()))
    for x in rows:
        if x["method"] == "text_half":
            x["cerr"] = 20.0
    with data.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="mixture"):
        report.time_comparison(tmp_path)
