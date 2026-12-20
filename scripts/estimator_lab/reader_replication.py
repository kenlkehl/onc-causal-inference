"""Second independent treatment and outcome draw for the locked reader study.

Run one single-thread process per shard. Treatment prediction code receives
only observed studies. Both simulated response surfaces stay in the scorer.
"""

import argparse
import json
import time
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from oci.estimator_lab import network
from oci.representation_lab import followup

from . import (
    extra_panel,
    hybrid_followup,
    metrics,
    reader_diagnostics,
    reader_eval,
    reader_outputs,
    reader_summary,
)
from . import reader_trials as sim
from . import replicate_draw as draw
from .development import Example
from .reader_holdout import CONTEXT, NAMES, QUERY


def methods(protocol):
    plan = protocol["plan"]
    members = sorted({"large", "both", "documented", plan["text"], plan["combined"]})
    if members != protocol["secondary"]["readers"] or not protocol["forecasts"]:
        raise ValueError("requires stored forecasts for the prespecified readers")
    return [*members, "means"]


def settings(a, protocol):
    deps = [
        Path(__file__),
        Path(draw.__file__),
        Path(hybrid_followup.__file__),
        Path(followup.__file__),
    ]
    return {
        "purpose": "second-independent-factual-draw-v1",
        "primary": a.frozen,
        "code": reader_eval.file_sha(deps),
        "schedule": draw.SEED,
        "readers": methods(protocol),
        "followup": protocol["plan"]["combined"],
        "alternates": list(hybrid_followup.METHODS)[1:],
    }


def forecast(study, model, *, unadjusted=False, compare=False):
    """Only the one observed treatment per person is available here."""
    if compare and (unadjusted or study.outcome != "rmst"):
        raise ValueError("invalid follow-up comparison")
    out = {
        "reference": extra_panel.means(study)
        if unadjusted
        else extra_panel.predict(study, model)
    }
    if compare:
        responses = hybrid_followup.responses(study)
        if responses is None:
            raise ValueError("failed support check")
        for tag in ("calibrated", "limited"):
            v = responses[tag]
            same = next(
                (
                    name
                    for name in out
                    if np.array_equal(
                        responses["original" if name == "reference" else name].signal,
                        v.signal,
                    )
                    and responses[
                        "original" if name == "reference" else name
                    ].low_followup
                    == v.low_followup
                    and responses[
                        "original" if name == "reference" else name
                    ].max_weight
                    == v.max_weight
                ),
                None,
            )
            out[tag] = out[same] if same else hybrid_followup.intervene(study, model, v)
        gap = responses["calibrated"].signal - responses["limited"].signal
        update = np.array([gap[study.a == arm].mean() for arm in (0, 1)])
        out["mean"] = np.clip(out["limited"] + study.unit * update, 0.0, study.unit)
    return out


def designs(a, samples):
    labels = json.loads((a.root / "manifest.json").read_text())["documented_columns"]
    frame = np.load(a.root / "train/documented.fp64.npy", mmap_mode="r")
    for i in a.indices:
        key, rows, values = samples[i]
        measured = frame[rows]
        inputs = reader_eval.feature_sets(i, values, measured, labels)
        inputs["means"] = inputs["large"]
        cov = sim.ranks(measured, CONTEXT)
        for r, law in product(a.repeats, sim.LAWS):
            surface = sim.mechanism(cov, CONTEXT, i, law, r)
            for ot, policy in product(sim.ENDPOINTS, sim.POLICIES):
                x, y = draw.paired(surface, ot, policy)
                before = reader_eval.path_for(a, i, r, law, policy, ot)
                after = reader_eval.path_for(
                    SimpleNamespace(out=a.out / "replicate"), i, r, law, policy, ot
                )
                yield before, after, key, inputs, x, y


def stamp(digest, key, case):
    return {
        "cohort": key,
        "digest": reader_eval.study_id(case),
        "oracle": reader_eval.oracle_id(case),
        "frozen": digest,
        "labels": {**case.description, "supported": reader_eval.supported(case)},
    }


def check(path, spec, members, *, incomplete=False):
    saved = json.loads(path.read_text())
    if saved["spec"] != spec:
        raise ValueError("changed patient study")
    needed = set(members) if spec["labels"]["supported"] else set()
    scores = saved["scores"]
    if not set(scores) <= needed or (not incomplete and set(scores) != needed):
        raise ValueError("missing or extra predictions")
    reader_outputs.verify(path, scores, saved.get("forecasts", {}))
    return saved


def run(a, samples, plan):
    start = time.monotonic()
    model = network.load(a.model)
    for _before, path, key, inputs, _primary, case in designs(a, samples):
        spec = stamp(a.replication, key, case)
        state = (
            check(path, spec, plan["readers"], incomplete=True)
            if path.is_file()
            else {"spec": spec, "scores": {}, "forecasts": {}}
        )
        label = case.description
        ot = label["ot"]
        if not spec["labels"]["supported"]:
            reader_eval.write(path, state)
            continue
        for name in plan["readers"]:
            if name in state["scores"]:
                continue
            s = reader_eval.observed(inputs[name], case, ot)
            out = forecast(
                s,
                model,
                unadjusted=name == "means",
                compare=ot == "rmst" and name == plan["followup"],
            )
            state["forecasts"][name] = reader_outputs.save(path, name, out, QUERY)
            ex = Example(s, case.target, case.unit, {})
            state["scores"][name] = {k: metrics.score(mu, ex) for k, mu in out.items()}
            reader_eval.write(path, state)
        print(
            key,
            label["repeat"],
            label["law"],
            ot,
            label["policy"],
            round(time.monotonic() - start, 1),
            flush=True,
        )


def collect(a, protocol, samples, plan):
    rows = []
    fd = []
    coverage = []
    for origin, path, cohort, inputs, x, y in designs(a, samples):
        if (
            not np.array_equal(x.target, y.target)
            or x.unit != y.unit
            or x.horizon != y.horizon
        ):
            raise ValueError("different conditional responses")
        detail = {
            k: y.description[k]
            for k in ("ot", "law", "repeat", "policy", "censor", "size")
        }
        detail["cohort"] = cohort
        first = check(
            origin,
            stamp(a.frozen, cohort, x),
            [*protocol["plan"]["methods"], *reader_eval.BASELINES],
        )
        second = check(path, stamp(a.replication, cohort, y), plan["readers"])
        one, two = (d["spec"]["labels"]["supported"] for d in (first, second))
        coverage.append({**detail, "first": one, "second": two, "paired": one and two})
        if not two:
            continue
        for name in plan["readers"]:
            more = detail["ot"] == "rmst" and name == plan["followup"]
            opts = ["reference", *(plan["alternates"] if more else [])]
            b = reader_outputs.read(path, name, second["forecasts"][name], QUERY, opts)
            if set(second["scores"][name]) != set(opts):
                raise ValueError("incomplete alternatives")
            fresh = Example(
                reader_eval.observed(inputs[name], y, detail["ot"]),
                y.target,
                y.unit,
                {},
            )
            for kind, mu in b.items():
                stats = second["scores"][name][kind]
                reader_diagnostics.comparison(fresh, mu, stats)
                if more:
                    fd.append({**detail, "method": kind, **stats})
            if not one:
                continue
            names = (
                protocol["secondary"]["methods"] if name != "means" else ["reference"]
            )
            u = reader_outputs.read(
                origin, name, first["forecasts"][name], QUERY, names
            )["reference"]
            earlier = Example(
                reader_eval.observed(inputs[name], x, detail["ot"]),
                x.target,
                x.unit,
                {},
            )
            reader_diagnostics.comparison(earlier, u, first["scores"][name])
            v = b["reference"]
            moments = draw.two(u, v, y.target, y.unit)
            for channel, vals in moments.items():
                loss = (
                    first["scores"][name][channel + "mse"]
                    + second["scores"][name]["reference"][channel + "mse"]
                ) / 2.0
                if not np.isclose(vals["mse"], loss, rtol=1.0e-9, atol=1.0e-10):
                    raise ValueError("mismatched replication error")
                rows.append({**detail, "method": name, "channel": channel, **vals})
    return pd.DataFrame(coverage), pd.DataFrame(rows), pd.DataFrame(fd)


def summarize(frame, fields):
    out = []
    keys = ["ot", "method", "channel", *fields]
    for key, d in frame.groupby(keys):
        out.append({**dict(zip(keys, key, strict=True)), **draw.summary(d, key[0])})
    return pd.DataFrame(out)


def report(a, protocol, samples, plan):
    cover, data, fd = collect(a, protocol, samples, plan)
    expected = (
        len(NAMES)
        * sim.REPEATS
        * len(sim.LAWS)
        * len(sim.POLICIES)
        * len(sim.ENDPOINTS)
    )
    if (
        len(cover) != expected
        or cover.duplicated(["cohort", "ot", "law", "repeat", "policy"]).any()
        or len(data) != int(cover.paired.sum()) * len(plan["readers"]) * 3
        or len(fd)
        != int(cover.loc[cover.ot == "rmst", "second"].sum())
        * (len(plan["alternates"]) + 1)
    ):
        raise ValueError("incomplete comparison")
    dest = a.out / "replicate/summary"
    save(dest, cover, data, fd)
    save(
        dest / "eligible",
        reader_summary.eligible(cover),
        reader_summary.eligible(data),
        reader_summary.eligible(fd),
    )


def save(dest, cover, data, fd):
    dest.mkdir(exist_ok=True, parents=True)
    cover.to_csv(dest / "support.csv", index=False)
    data.to_csv(dest / "study_moments.csv.gz", index=False)
    for name, cols in (
        ("overall", []),
        ("cohort", ["cohort"]),
        ("policy", ["policy"]),
        ("mechanism", ["law"]),
        ("strength", ["size"]),
        ("source", ["censor"]),
        ("design", ["law", "policy"]),
    ):
        summarize(data, cols).to_csv(dest / (name + ".csv"), index=False)
    pd.concat(
        [
            summarize(data[data.cohort != k], []).assign(omit=k)
            for k in sorted(data.cohort.unique())
        ]
    ).to_csv(dest / "omissions.csv", index=False)
    for name, cols in (
        ("overall", []),
        ("policy", ["policy"]),
        ("cohort", ["cohort"]),
        ("source", ["censor"]),
        ("case", ["law"]),
        ("layers", ["policy", "censor"]),
    ):
        metrics.summary(fd, ["ot", "method", *cols]).to_csv(
            dest / ("followup_" + name + ".csv"), index=False
        )
    print(
        len(cover),
        "planned",
        int(cover.paired.sum()),
        "supported pairs",
        len(fd),
        "follow-up scores",
    )


def main(a):
    protocol, samples = reader_eval.check(a)
    plan = settings(a, protocol)
    key = extra_panel.checksum(plan)
    path = a.out / "replicate/protocol.json"
    if not a.replication:
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError("changed replication")
        reader_eval.write(path, plan)
        print(key)
        return
    if a.replication != key or json.loads(path.read_text()) != plan:
        raise ValueError("unknown replication protocol")
    if a.report:
        report(a, protocol, samples, plan)
    else:
        run(a, samples, plan)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", required=True)
    p.add_argument("--replication")
    p.add_argument("--inputs", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument(
        "--indices",
        nargs="+",
        type=int,
        choices=range(len(NAMES)),
        default=list(range(len(NAMES))),
    )
    p.add_argument(
        "--repeats",
        nargs="+",
        type=int,
        choices=range(sim.REPEATS),
        default=list(range(sim.REPEATS)),
    )
    p.add_argument(
        "--compare-weights", type=Path, default=Path("lab/reader_work/calibration")
    )
    p.add_argument("--group-device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--report", action="store_true")
    p.set_defaults(retain_predictions=True)
    args = p.parse_args()
    if (not args.replication and args.report) or any(
        len(set(x)) != len(x) or (args.report and len(x) != count)
        for x, count in [(args.indices, len(NAMES)), (args.repeats, sim.REPEATS)]
    ):
        p.error("need complete, disjoint comparison")
    main(args)
