"""Tell the treatment estimator which columns constitute a rotated embedding."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from oci.estimator_lab import network
from oci.estimator_lab.basis import sources, whiten

from . import clean_panel, metrics, reader_panel
from .confirm_models import digest
from .extra_panel import predict
from .history import DEVELOP
from .transport_eval import PROJECTION

VIEWS = tuple(f"view_rotate{j}+view_local" for j in range(1, 4))


def mark(study, width):
    if not 0 < width <= study.x.shape[1] or study.embedded:
        raise ValueError("expected a leading block of dense coordinates")

    def reorder(z):
        return np.column_stack((z[:, width:], z[:, :width]))

    return replace(
        study, x=reorder(study.x), query=reorder(study.query), embedded=width
    )


def alignment(x, y, n):
    """Post-fit diagnostic of source stability allowing sign flips and reorderings."""
    if x.shape != y.shape or not 0 < n < len(x):
        raise ValueError("incompatible embeddings")
    a = sources(whiten(x, n), n)[0]
    b = sources(whiten(y, n), n)[0]
    similarity = a[:n].T @ b[:n] / n
    row, col = linear_sum_assignment(-np.abs(similarity))
    corr = np.abs(similarity[row, col])
    signed = b[:, col] * np.sign(similarity[row, col])
    error = a[n:, row] - signed[n:]
    return {
        "inputs": int(x.shape[1]),
        "rank": len(row),
        "mean_alignment": float(corr.mean()),
        "worst_alignment": float(corr.min()),
        "query_difference": float(np.sqrt(np.mean(error**2))),
    }


def run(a):
    start = time.monotonic()
    if digest(a.model) != PROJECTION:
        raise ValueError("original treatment model required")
    model = network.load(a.model)
    status = []
    values = []
    for i in a.indices:
        raw, names, _ = clean_panel.inputs(i)
        channels, version = reader_panel.payload(i, a.paths, ["view_large", *VIEWS])
        name = DEVELOP[i]
        file = a.output / (name + ".json")
        base = a.panels / name
        refs = {
            "aligned": "learned_fusion",
            **{f"plain{j}": v for j, v in enumerate(VIEWS, 1)},
        }
        files = {k: base / f"{v}.json" for k, v in refs.items()}
        panels = {k: json.loads(p.read_text()) for k, p in files.items()}
        data = {k: v["cases"] for k, v in panels.items()}
        metadata = {
            "code": digest(Path(__file__)),
            "id": name,
            "input": version,
            "trials": {k: digest(p) for k, p in files.items()},
            "treatment": PROJECTION,
        }
        if any(len(cases) != 15 for cases in data.values()):
            raise ValueError("missing trials")
        for k in refs:
            if panels[k]["spec"]["predictor"] != PROJECTION:
                raise ValueError("different reference")
        if file.exists():
            result = json.loads(file.read_text())
            if result["metadata"] != metadata:
                raise ValueError("different inputs")
        elif not a.report:
            control = channels["view_large"]
            alignments = []
            for j, v in enumerate(VIEWS, 1):
                x = channels[v]
                np.testing.assert_array_equal(control[:, 80:], x[:, 80:])
                if panels[f"plain{j}"]["spec"]["inputs"] != version[v]:
                    raise ValueError("different rotation")
                audit = alignment(control[:, :80], x[:, :80], clean_panel.N)
                alignments.append({"cohort": name, "rotation": j, **audit})
            answers = []
            examples = clean_panel.studies(
                i,
                ("input",),
                reader=lambda _, r=raw, c=names, x=channels[VIEWS[0]]: (
                    r,
                    c,
                    {"input": x},
                ),
            )
            for j, ex in enumerate(examples):
                tag = metrics.fingerprint(ex)
                if (
                    tag != data["plain1"][j]["sha"]
                    or len({d[j]["responses"] for d in data.values()}) != 1
                ):
                    raise ValueError("different patient panel")
                pred = predict(mark(ex.study, 80), model)
                answers.append({"sha": tag, "scores": metrics.score(pred, ex)})
                print(i, j, round(time.monotonic() - start, 1), flush=True)
            result = {"metadata": metadata, "alignment": alignments, "answers": answers}
            reader_panel.atomic(file, result)
        else:
            raise ValueError("incomplete run")
        status.extend(result["alignment"])
        for j, (orig, obs) in enumerate(
            zip(data["plain1"], result["answers"], strict=True)
        ):
            if orig["sha"] != obs["sha"]:
                raise ValueError("different observation")
            scores = {k: d[j]["scores"]["selected"] for k, d in data.items()}
            scores["marked"] = obs["scores"]
            values.extend({**orig["labels"], "view": k, **v} for k, v in scores.items())
    if a.report:
        import pandas as pd

        target = a.output / "summary"
        target.mkdir(exist_ok=True, parents=True)
        frame = pd.DataFrame(values)
        if frame.duplicated(["cohort", "ot", "view", "law"]).any():
            raise ValueError("duplicate studies")
        pd.DataFrame(status).to_csv(target / "alignment.csv", index=False)
        frame.to_csv(target / "cases.csv", index=False)
        for key in ["overall", "law", "cohort"]:
            by = [] if key == "overall" else [key]
            metrics.summary(frame, ["ot", "view", *by]).to_csv(
                target / f"{key}.csv", index=False
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--panels", type=Path, default=Path("lab/reader_work/dev"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument(
        "--paths",
        type=Path,
        nargs="+",
        default=[
            Path(f"lab/reader_work/{k}/develop") for k in ["recorded", "rotation"]
        ],
    )
    p.add_argument("--report", action="store_true")
    run(p.parse_args())
