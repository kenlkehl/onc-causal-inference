"""Paired developmental evaluation on previously unseen functions of raw series."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab import adaptive, network
from oci.trajectory_learning.observations import Records

from . import extra_panel, metrics, path_study, reader_eval, reader_panel, reader_trials
from .confirm_models import digest
from .history import DEVELOP
from .transport_eval import PROJECTION

VIEWS = {
    "text": "view_large",
    "pfn": "view_large+view_pfn",
    "lines": "view_large+view_readings+view_changes",
    "curves": "view_large+view_temporal",
    "series": "view_large+view_series",
    "recorded": "view_large+view_longitudinal",
    "combined": "view_large+view_series+view_longitudinal",
}


def folders(a):
    return (
        a.work / "recorded/develop",
        a.work / "width15/pfn/values/develop",
        a.work / "matched/values/develop",
        a.out / "inputs",
    )


def protocol(a):
    if digest(a.model) != PROJECTION:
        raise ValueError("unexpected study model")
    return {
        "version": 1,
        "methods": VIEWS,
        "model": PROJECTION,
        "n": reader_panel.N,
        "laws": list(path_study.LAWS),
        "code": {
            Path(k.__file__).name: digest(Path(k.__file__))
            for k in (
                adaptive,
                network,
                reader_eval,
                metrics,
                path_study,
                reader_panel,
                reader_trials,
                extra_panel,
            )
        },
        "panel": digest(Path(__file__)),
        "sources": {
            key: [digest(folder / (key + ".npz")) for folder in (*folders(a), a.series)]
            for key in DEVELOP
        },
    }


def component_probe(x, z, n):
    """Diagnostic ability to decode *each* raw trajectory summary, after fitting.

    No estimated targets, decoder or selected channel identities are returned
    to the treatment estimator. The fixed penalty is the same across all views.
    """
    augmented = reader_panel.canonical(x, n)
    scale = augmented[:n].std(0)
    ok = scale > 1.0e-8
    u = ((augmented[:, ok] - augmented[:n, ok].mean(0)) / scale[ok]).clip(-6.0, 6.0)
    u -= u[:n].mean(0)
    target = z.reshape(len(z), -1)
    mu = target[:n].mean(0)
    ridge = u[:n].T @ u[:n] + 0.03 * n * np.eye(u.shape[1])
    coef = np.linalg.solve(ridge, u[:n].T @ (target[:n] - mu))
    errors = (target[n:] - mu - u[n:] @ coef) ** 2
    return 1 - errors.reshape(-1, z.shape[1], 4).mean((0, 1)) / (
        (z[n:] - mu.reshape(1, -1, 4)) ** 2
    ).mean((0, 1))


def run(a, info):
    start = time.monotonic()
    model = network.load(a.model)
    for i in a.indices:
        key = DEVELOP[i]
        raw, tags = reader_panel.payload(i, folders(a), tuple(VIEWS.values()))
        if any(
            tags[v] != [info["sources"][key][j] for j in expected]
            for v, expected in zip(
                VIEWS.values(),
                ((0,), (0, 1), (0, 2, 2), (0, 3), (0, 0), (0, 3), (0, 0, 3)),
                strict=True,
            )
        ):
            raise ValueError("reader mismatch")
        values = {name: raw[view] for name, view in VIEWS.items()}
        with np.load(
            a.work / "recorded/develop" / (key + ".npz"), allow_pickle=False
        ) as f:
            rows = f["rows"]
        paths = path_study.Paths.collect(
            Records.load(a.series / (key + ".npz"), rows), reader_panel.N
        )
        dest = a.out / "studies" / key
        print(key, len(rows), paths.z.shape, flush=True)
        for law in path_study.LAWS:
            surface = path_study.mechanism(paths, i, law)
            for ot in reader_trials.ENDPOINTS:
                first = None
                for policy in reader_trials.POLICIES:
                    case = reader_trials.observe(surface, ot, policy)
                    if first is None:
                        first = case.target
                    np.testing.assert_array_equal(first, case.target)
                    fingerprint = reader_eval.study_id(case)
                    target = dest / f"{law}_{ot}_{policy}.json"
                    spec = {
                        "frozen": a.frozen,
                        "cohort": key,
                        "study": fingerprint,
                        "supported": reader_eval.supported(case),
                    }
                    if target.exists():
                        if json.loads(target.read_text())["spec"] != spec:
                            raise ValueError("different observations")
                        continue
                    if not spec["supported"]:
                        reader_eval.write(
                            target,
                            {"spec": spec, "details": case.description, "scores": {}},
                        )
                        continue
                    scores = {
                        "means": reader_eval.estimate(
                            values["text"], case, ot, model, True
                        )
                    }
                    for name, x in values.items():
                        scores[name] = reader_eval.estimate(x, case, ot, model, False)
                    reader_eval.write(
                        target,
                        {"spec": spec, "details": case.description, "scores": scores},
                    )
                    print(
                        key,
                        law,
                        ot,
                        policy,
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
        diagnostic = {
            name: component_probe(x, paths.z, paths.n).tolist()
            for name, x in values.items()
        }
        reader_eval.write(
            dest / "probes.json",
            {
                "frozen": a.frozen,
                "diagnostic": diagnostic,
                "channels": paths.z.shape[1],
            },
        )


def analyze(a):
    conditions = []
    scores, probes = [], []
    for key in DEVELOP:
        dest = a.out / "studies" / key
        for law in path_study.LAWS:
            for ot in reader_trials.ENDPOINTS:
                for policy in reader_trials.POLICIES:
                    z = json.loads((dest / f"{law}_{ot}_{policy}.json").read_text())
                    d = z["details"]
                    if (
                        z["spec"]["frozen"] != a.frozen
                        or z["spec"]["cohort"] != key
                        or set(z["scores"])
                        != ({"means", *VIEWS} if z["spec"]["supported"] else set())
                        or (d["ot"], d["policy"], d["law"]) != (ot, policy, law)
                    ):
                        raise ValueError("mismatched study")
                    conditions.append(
                        {"cohort": key, **d, "supported": z["spec"]["supported"]}
                    )
                    group = "individual" if law in path_study.LAWS[:4] else law
                    for method, result in z["scores"].items():
                        scores.append(
                            {
                                "cohort": key,
                                "method": method,
                                "family": group,
                                **d,
                                **result,
                            }
                        )
        a0 = json.loads((dest / "probes.json").read_text())
        if a0["frozen"] != a.frozen or set(a0["diagnostic"]) != set(VIEWS):
            raise ValueError("incomplete diagnostic")
        for name, measure in a0["diagnostic"].items():
            probes.append(
                {
                    "cohort": key,
                    "channels": a0["channels"],
                    "method": name,
                    **dict(zip(path_study.LAWS[:4], measure, strict=True)),
                }
            )
    a.report.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(conditions).to_csv(a.report / "conditions.csv", index=False)
    fr = pd.DataFrame(scores)
    if not np.isfinite(fr["dmse"]).all():
        raise ValueError("non-finite result")
    fr.to_csv(a.report / "cases.csv.gz", index=False)
    pd.DataFrame(probes).to_csv(a.report / "probes.csv", index=False)
    for by in ("overall", "cohort", "law", "family", "policy", "size", "family_policy"):
        keys = ("ot", "method", *(by.split("_") if by != "overall" else []))
        metrics.summary(fr, keys).to_csv(a.report / (by + ".csv"), index=False)
    omitted = []
    for k in DEVELOP:
        omitted.append(metrics.summary(fr[fr.cohort != k]).assign(omit=k))
    pd.concat(omitted, ignore_index=True).to_csv(a.report / "omit.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--frozen")
    p.add_argument("--report", type=Path)
    p.add_argument("--indices", type=int, nargs="+", choices=range(6))
    args = p.parse_args()
    current = protocol(args)
    mark = args.out / "protocol.json"
    label = extra_panel.checksum(current)
    if not args.frozen:
        if args.report or args.indices:
            p.error("lock first")
        if not mark.exists():
            extra_panel.put(mark, current)
        if json.loads(mark.read_text()) != current:
            raise ValueError("changed protocol")
        print(label)
    elif args.frozen != label or current != json.loads(mark.read_text()):
        raise ValueError("changed inputs")
    elif args.report:
        analyze(args)
    elif args.indices:
        run(args, current)
    else:
        p.error("please specify study indices")
