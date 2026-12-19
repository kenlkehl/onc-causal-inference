"""Pair directional updates against two archived treatment forecasts."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab import network
from oci.representation_lab import directional

from . import clean_panel, metrics, reader_panel
from . import guided_panel as previous
from .confirm_models import digest
from .history import DEVELOP


def paired(row, spec, first):
    if (
        row["conditions"] != spec
        or row["key"] != first["key"]
        or row["labels"] != first["labels"]
        or set(row["scores"]) != set(directional.METHODS)
    ):
        raise ValueError("different study")
    for k in ("locked", "mixture"):
        old = first["scores"][k]
        new = row["scores"][k]
        np.testing.assert_allclose(
            [new[m] for m in old], [old[m] for m in old], rtol=1e-5, atol=2e-7
        )
    return row


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.21)
    model = network.load(a.model)
    rows, details = [], []
    for i in a.indices:
        meta, ref, raw, columns, x = previous.conditions(a, i)
        if len(ref) != 15:
            raise ValueError("incomplete reference")
        examples = clean_panel.studies(
            i, ("ready",), reader=lambda _, r=raw, c=columns, m=x: (r, c, {"ready": m})
        )
        for j, (case, old) in enumerate(zip(examples, ref, strict=True)):
            original = a.original / a.view / DEVELOP[i] / f"trial_{j:02d}.json"
            locked = previous.validated(json.loads(original.read_text()), meta, old)
            spec = {
                "baseline": digest(original),
                "source": digest(Path(directional.__file__)),
                "driver": digest(Path(__file__)),
            }
            if metrics.fingerprint(case) != locked["key"]:
                raise ValueError("changed study")
            file = previous.file(a, i, j)
            if not file.exists() and not a.report:
                y, detail = directional.predict(
                    case.study, model, device=a.device, block=a.block
                )
                obs = {
                    "conditions": spec,
                    "key": locked["key"],
                    "labels": locked["labels"],
                    "scores": {k: metrics.score(v, case) for k, v in y.items()},
                    "details": detail,
                }
                reader_panel.atomic(file, paired(obs, spec, locked))
                print(
                    i,
                    j,
                    round(detail["triple_mass"], 4),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            row = paired(json.loads(file.read_text()), spec, locked)
            rows.extend(
                {**row["labels"], "method": k, **v} for k, v in row["scores"].items()
            )
            details.append({**row["labels"], **row["details"]})
    if a.report:
        import pandas as pd

        df = pd.DataFrame(rows)
        if df.duplicated(["cohort", "law", "ot", "method"]).any():
            raise ValueError("duplicate studies")
        target = a.output / a.view / "summary"
        target.mkdir(parents=True, exist_ok=True)
        df.to_csv(target / "cases.csv", index=False)
        pd.DataFrame(details).to_csv(target / "evidence.csv", index=False)
        for name, columns in (
            ("overall", []),
            ("law", ["law"]),
            ("cohort", ["cohort"]),
        ):
            metrics.summary(df, ["ot", "method", *columns]).to_csv(
                target / f"{name}.csv", index=False
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(len(DEVELOP)))
    p.add_argument("--original", type=Path, default=Path("lab/reader_work/guided"))
    p.add_argument("--panels", type=Path, default=Path("lab/reader_work/dev"))
    p.add_argument(
        "--paths",
        type=Path,
        nargs="+",
        default=[Path("lab/neural/dirPaired/values/develop")],
    )
    p.add_argument("--view", default="learned_fusion")
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--block", type=int, default=768)
    p.add_argument("--report", action="store_true")
    run(p.parse_args())
