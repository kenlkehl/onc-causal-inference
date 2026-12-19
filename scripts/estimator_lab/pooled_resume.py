"""Resume the large matched clinical-history comparison one study at a time.

Only the estimator is given an input. The separate scoring step checks the
frozen feature and model identities, study labels and patient fingerprints
before retaining a result. Existing complete panels are read-only.
"""

import argparse
import json
import time
from pathlib import Path

import oci.estimator_lab

from . import metrics
from . import pooled_panel as panel


def write(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".writing")
    with tmp.open("w") as f:
        json.dump(content, f, allow_nan=False)
    tmp.replace(path)


def provenance(a):
    package = Path(oci.estimator_lab.__file__).parent
    inputs = [Path(__file__), Path(metrics.__file__), *sorted(package.glob("*.py"))]
    return {
        "frozen": panel.spec(a, "ensemble"),
        "estimator": {p.name: panel.digest(p) for p in inputs},
    }


def part(directory, version, i, expected, generate, predict):
    """Keep a study after checking pairing, even if later work is interrupted."""
    history = []
    start = time.monotonic()
    count = 0
    f = directory / "ensemble" / f"{i}.json"
    log = directory / "checkpoints" / str(i)
    header = log / "identity.json"
    if header.exists():
        if json.loads(header.read_text()) != version:
            raise ValueError("different code or cached features")
    else:
        if log.exists() or f.exists():
            raise ValueError("unidentified cache")
        write(header, version)
    for index, example in enumerate(generate()):
        path = log / f"{index}.json"
        if path.exists():
            row = json.loads(path.read_text())
        else:
            prediction = predict(example.study)
            row = {
                **example.labels,
                "sha": metrics.fingerprint(example),
                **metrics.score(prediction, example),
            }
            count += 1
        if (
            index >= len(expected)
            or expected[index]["sha"] != row["sha"]
            or metrics.fingerprint(example) != row["sha"]
            or any(
                expected[index][k] != v or row[k] != v
                for k, v in example.labels.items()
            )
        ):
            raise ValueError("unmatched study or cache")
        history.append(row)
        if not path.exists():
            write(path, row)
        if index % 6 == 5 or index == 0:
            print(i, index + 1, count, round(time.monotonic() - start, 1), flush=True)
    if len(expected) != len(history):
        raise ValueError("incomplete population")
    summary = {"version": version["frozen"], "cases": history}
    if f.exists():
        if json.loads(f.read_text()) != summary:
            raise ValueError("changed completed results")
    else:
        write(f, summary)


def run(a):
    version = provenance(a)
    baseline = panel.spec(a, "initial")
    recorded, views = panel.inputs(a)
    predict = panel.build(a, "ensemble")
    for i in a.indices:
        data = json.loads((a.out / "initial" / f"{i}.json").read_text())
        if data["version"] != baseline or len(data["cases"]) != 60 * len(a.readers):
            raise ValueError("missing locked comparator")

        def generate(i=i):
            return panel.simulator.cases(
                i, recorded, views, panel.data.SMALL, panel.data.LARGE
            )

        part(a.out, version, i, data["cases"], generate, predict)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(12))
    p.add_argument("--features", type=Path, default=Path("lab/pooled/checked.npz"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--models", type=Path, default=Path("lab/learners"))
    p.add_argument(
        "--regression", type=Path, default=Path("lab/release/regression.npz")
    )
    p.set_defaults(readers=list(panel.READERS))
    run(p.parse_args())
