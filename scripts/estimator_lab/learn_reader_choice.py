"""Learn when to use numeric history from one randomized response per patient.

The six fits always exclude the entire target cancer and never use the mixed
studies for learning. Fit and report are different commands. The estimator
module does not import any study generator or benchmark.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.pseudo import working_response
from oci.estimator_lab.study import Study
from oci.representation_lab import reader_weights as model
from oci.trajectory_learning.observations import Records

from . import (
    crossover_audit,
    crossover_summary,
    crossover_trial,
    extra_panel,
    fit_reader_choice,
    metrics,
    path_study,
    reader_eval,
    reader_trials,
    transport_curves,
    transport_eval,
    transport_mixed,
    transport_records,
)
from .confirm_models import digest
from .development import Example

PARENT = "3363bafebb04e8155bbd7e05a73566641985b0c4ae4fdfa0d0012e61420a0681"
INPUTS = ("text", "combined")
ORIGINS = ("table", "series")
METHODS = ("fixed", "learned", "robust")
DRAWS = fit_reader_choice.DRAWS
PILOT = fit_reader_choice.PILOT
SEED = 58923017


def protocol(a, groups):
    old = copy.copy(a)
    old.out = a.source
    data, ref = transport_mixed.protocol(old, groups)
    if (
        extra_panel.checksum(data) != PARENT
        or json.loads((a.source / "forecast_protocol.json").read_text()) != data
    ):
        raise ValueError("different crossover forecasts")
    if (
        len(groups) != 6
        or len({s.family for s in groups}) != 6
        or any(s.internal != PILOT for s in groups)
    ):
        raise ValueError("patient partition changed")
    files = (
        Path(__file__),
        Path(fit_reader_choice.__file__),
        *(
            Path(m.__file__)
            for m in (
                model,
                crossover_audit,
                crossover_summary,
                crossover_trial,
                transport_mixed,
                reader_eval,
                metrics,
            )
        ),
    )
    spec = {
        "parent": PARENT,
        "rules": list(model.RULES),
        "inputs": list(INPUTS),
        "train": list(ORIGINS),
        "pilot": PILOT,
        "seed": SEED,
        "draws": DRAWS,
        "methods": list(METHODS),
        "files": {p.name: digest(p) for p in files},
    }
    path = a.out / "plan.json"
    if not path.exists() and not a.frozen:
        a.out.mkdir(parents=True, exist_ok=True)
        extra_panel.put(path, spec)
    stamp = extra_panel.checksum(spec)
    if json.loads(path.read_text()) != spec or (a.frozen and stamp != a.frozen):
        raise ValueError("protocol mismatch")
    return stamp, ref


def normalize(study):
    if study.outcome == "continuous":
        return max(1.0e-8, float(study.y.std()))
    return study.unit * max(0.05, float(working_response(study)[0].std()))


def label(i, design, ot, policy, case):
    kind, repeat, law = design
    return {
        "index": i,
        "lock": PARENT,
        "setting": kind,
        "repeat": repeat,
        "law": law,
        "ot": ot,
        "policy": policy,
        "sample": reader_eval.study_id(case),
    }


def examples(a, i, s, training=False):
    matrix = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    table = matrix[s.rows, :70]
    recorded = Records.load(a.home / "data" / str(i) / "numeric.npz", s.rows)
    paths = path_study.Paths.collect(recorded, s.n)
    for j, design in enumerate(crossover_trial.design()):
        if training and design[0] not in ORIGINS:
            continue
        for ot, policy, case in crossover_trial.generate(*design, i, table, paths):
            file = transport_mixed.destination(a.source, i, design, ot, policy)
            yield j, ot, case, file, label(i, design, ot, policy, case)


def observed(x, s, obs, ot):
    """A factual study. The reserved pilot group is never supplied as context."""
    return Study(
        x[: s.n], obs.treatment, obs.response, x[s.n :], ot, obs.event, obs.horizon
    )


def prepare(a, i, s, ref):
    """Cache each signature without reading scores or any forecast file."""
    raw, d = transport_eval.read(a, i, s, ref["representation"])
    if extra_panel.checksum(d) != ref["features"][i]:
        raise ValueError("different historical representation")
    curves, _ = transport_curves.checked(a.source / "features", i, s, a.home)
    studies = transport_mixed.designs(s.n, raw, curves)
    rows = {}
    for _, ot, case, file, info in examples(a, i, s):
        study = observed(studies["text"].base, s, case, ot)
        usable = all(working_response(study)[1])
        unit = normalize(study)
        specs = (
            {
                k: vars(model.evidence(item.support, study))
                for k, item in studies.items()
            }
            if usable
            else {}
        )
        rows[file.stem] = {
            "info": info,
            "scale": unit,
            "supported": usable,
            "values": specs,
        }
    if len(rows) != len(crossover_trial.design()) * 6:
        raise ValueError("incomplete signature set")
    path = a.out / "evidence" / f"{i}.json"
    payload = {"lock": a.frozen, "rows": rows, "hash": extra_panel.checksum(rows)}
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError("different design signals")
    reader_eval.write(path, payload)
    print(i, len(rows), payload["hash"], flush=True)


def signals(a, i):
    payload = json.loads((a.out / "evidence" / f"{i}.json").read_text())
    rows = payload["rows"]
    if payload["lock"] != a.frozen or extra_panel.checksum(rows) != payload["hash"]:
        raise ValueError("different signals")
    return rows


def retrieve(file, info, signature):
    """Only the data loader verifies hashes. The learner gets arm forecasts only."""
    record = json.loads(file.read_text())
    crossover_summary.validate(record, info, file=file)
    if signature["info"] != info or signature["supported"] != record["supported"]:
        raise ValueError("changed patient observations")
    if not record["supported"]:
        return None
    for key, signal in signature["values"].items():
        if abs(record["weights"][key] - signal["pooled"]) > 1.0e-8:
            raise ValueError("changed pooled weighting")
    return record


def load_cube(path, level, signature, limit, part):
    evidence = model.Evidence(**signature["values"][level])
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        base = f[level + "_base"][part]
        after = f[level + "_curves"][part]
        cube = model.candidates(base, after, evidence, limit=limit)
        np.testing.assert_allclose(
            f[level + "_adaptive"][part], cube[:, :, 2], atol=2.0e-9, rtol=1.0e-8
        )
        np.testing.assert_allclose(
            f[level + "_half"][part],
            model.combine(cube, model.reference()),
            atol=1.0e-11,
        )
    return cube


def pilot_draws(i, j, ot, case):
    """Generate a separate trial from the reserved source rows.

    One assigned observation per person and draw. Identical assignments and
    outcomes across the two alternative context policies and both input views.
    """
    rng = np.random.default_rng([SEED, i, j, reader_trials.ENDPOINTS.index(ot)])
    treatment, y, _ = crossover_audit.conditional(
        case.target[:PILOT], ot, case.unit, rng, DRAWS
    )
    return treatment, y


def limit(ot, case):
    if ot == "continuous":
        return None
    return 1.0 if ot == "binary" else case.horizon


def create_pilots(a, i, s):
    panel = signals(a, i)
    training = []
    paired = {}
    for j, ot, case, file, info in examples(a, i, s, training=True):
        if info["setting"] not in ORIGINS:
            raise ValueError("new study type submitted for training")
        saved = panel[file.stem]
        if retrieve(file, info, saved) is None:
            continue
        treatment, y = pilot_draws(i, j, ot, case)
        if (j, ot) in paired:
            a0, y0 = paired[j, ot]
            np.testing.assert_array_equal(a0, treatment)
            np.testing.assert_array_equal(y0, y)
        paired[j, ot] = treatment, y
        for level in INPUTS:
            cube = load_cube(file, level, saved, limit(ot, case), slice(0, PILOT))
            training.append((cube, treatment, y, saved["scale"]))
    rng = np.random.default_rng([SEED, i, 4580091])
    rng.shuffle(training)
    dest = a.out / "randomized" / f"{i}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        k: np.asarray(v)
        for k, v in zip(
            ("forecasts", "assignment", "observed", "scale"),
            zip(*training, strict=True),
            strict=True,
        )
    }
    if dest.exists():
        with np.load(dest, allow_pickle=False) as found:
            if set(found.files) != set(arrays):
                raise ValueError("different pilot inputs")
            for k, v in arrays.items():
                np.testing.assert_array_equal(v, found[k])
    else:
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as out:
            np.savez(out, **arrays)
        tmp.replace(dest)
    print("source", i, len(paired), len(training), flush=True)
    return digest(dest)


def materialize(a, groups):
    result = [create_pilots(a, i, s) for i, s in enumerate(groups)]
    dest = a.out / "randomized" / "inputs.json"
    record = {
        "version": a.frozen,
        "fit": fit_reader_choice.libraries(),
        "sites": result,
    }
    if dest.exists() and json.loads(dest.read_text()) != record:
        raise ValueError("different pilot archive")
    reader_eval.write(dest, record)


def fitted(a):
    folder = a.out / "randomized"
    spec = json.loads((folder / "mixtures.json").read_text())
    if spec["inputs"] != fit_reader_choice.check(folder, a.frozen):
        raise ValueError("mismatched pilots")
    records = spec["records"]
    if spec["version"] != a.frozen or spec["hash"] != fit_reader_choice.checksum(
        records
    ):
        raise ValueError("invalid learned mixtures")
    active = {}
    explain = []
    for row in records:
        key = row["held"], row["draw"], row["method"]
        if key in active or not 0.0 <= row["gap"] <= 2.0e-6:
            raise ValueError("invalid fit")
        coeff = np.asarray(row["values"])
        model.combine(np.zeros((1, 2, model.K)), coeff)
        active[key] = coeff
        for rule, v in zip(model.RULES, coeff, strict=True):
            explain.append(
                {k: x for k, x in row.items() if k != "values"}
                | {"rule": rule, "coefficient": v}
            )
    if set(active) != {
        (i, k, name) for i in range(6) for k in range(DRAWS) for name in METHODS
    }:
        raise ValueError("missing pilot fits")
    return active, pd.DataFrame(explain)


def check_reference(saved, level, values):
    ref = {r["method"]: r for r in saved["rows"] if r["origin"] == "external"}
    for name, stat in values.items():
        expected = ref[level + "_" + name]
        if any(abs(expected[k] - v) > 1.0e-7 for k, v in stat.items()):
            raise ValueError("different control forecasts or targets")


def score(a, groups, coeff):
    rows = []
    for i, s in enumerate(groups):
        panel = signals(a, i)
        for _, ot, case, file, info in examples(a, i, s):
            saved = panel[file.stem]
            old = retrieve(file, info, saved)
            if old is None:
                continue
            part = slice(PILOT, None)
            # The study features do not enter scoring. Supply a dummy column,
            # with the correct factual follow-up and query size.
            dummy = np.zeros((len(s.rows), 1))
            study = Study(
                dummy[: s.n],
                case.treatment,
                case.response,
                dummy[s.n + PILOT :],
                ot,
                case.event,
                case.horizon,
            )
            ex = Example(study, case.target[part], case.unit, {})
            for level in INPUTS:
                tags = {
                    k: info[k] for k in ("setting", "law", "policy", "ot", "repeat")
                }
                tags.update(site=i, origin="external", configuration=level)
                cube = load_cube(file, level, saved, limit(ot, case), part)
                for k in range(DRAWS if info["setting"] == "mixed" else 1):
                    controls = {}
                    if k == 0:
                        controls = {
                            "base": cube[:, :, 0],
                            "curves": cube[:, :, 1],
                            "half": model.combine(cube, model.reference()),
                            "adaptive": cube[:, :, 2],
                        }
                        check_reference(
                            old,
                            level,
                            {
                                name: metrics.score(v, ex)
                                for name, v in controls.items()
                            },
                        )
                    for method in METHODS:
                        controls[method] = model.combine(cube, coeff[i, k, method])
                    for name, values in controls.items():
                        row = metrics.score(values, ex)
                        rows.append({**tags, "method": name, "draw": k, **row})
        print("scored", i, len(rows), flush=True)
    return pd.DataFrame(rows)


def report(a, groups):
    coeff, weights = fitted(a)
    frame = score(a, groups, coeff)
    dest = a.out / "summary"
    dest.mkdir(exist_ok=True)
    weights.to_csv(dest / "weights.csv", index=False)
    primary = frame[frame.draw == 0]
    repeated = frame[frame.setting == "mixed"]
    focus = primary[primary.setting == "mixed"]
    for key, sub, by in (
        ("setting", primary, ["setting"]),
        ("policy", focus, ["policy"]),
        ("law", focus, ["law"]),
        ("site", focus, ["site"]),
        ("pilots", repeated, ["draw"]),
    ):
        metrics.summary(sub, ["ot", "configuration", "method", *by]).to_csv(
            dest / (key + ".csv"), index=False
        )
    joint = pd.concat(
        [
            crossover_summary.balanced(primary[primary.configuration == g]).assign(
                configuration=g
            )
            for g in INPUTS
        ]
    )
    joint.to_csv(dest / "balanced.csv", index=False)
    print("rows", len(frame), len(focus), len(repeated), flush=True)


def main(a):
    groups = transport_records.populations(a.root)
    stamp, ref = protocol(a, groups)
    if a.action == "lock":
        print(stamp)
        return
    if not a.frozen:
        raise ValueError("lock the analysis first")
    if a.action == "prepare":
        for i, s in enumerate(groups):
            prepare(a, i, s, ref)
    elif a.action == "pilots":
        materialize(a, groups)
    else:
        report(a, groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=("lock", "prepare", "pilots", "report"))
    p.add_argument(
        "--source", type=Path, default=Path("lab/reader_work/transport_paths")
    )
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--frozen")
    main(p.parse_args())
