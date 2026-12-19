"""Commit to readers and study conditions before accessing response mechanisms.

Uses only simulated, unsealed studies. The treatment predictor accepts
`Study` alone. Scores and oracle means are unavailable inside that call.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.pseudo import km_influence
from oci.estimator_lab.study import Study

from . import extra_panel, metrics, reader_holdout, reader_outputs
from . import reader_trials as sim
from .confirm_models import digest
from .development import Example
from .extra_panel import checksum
from .notes_panel import BASIC
from .reader_holdout import CONTEXT, NAMES, QUERY
from .transport_eval import PROJECTION


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


def file_sha(files):
    return {"/".join(Path(f).parts[-3:]): digest(Path(f)) for f in files}


def batch(base, key, location, field, rows):
    """Only the outputs of frozen prediction tools are eligible as inputs."""
    if (
        Path(location).is_absolute()
        or ".." in Path(location).parts
        or not field.startswith("view_")
    ):
        raise ValueError("invalid feature source")
    path = base / location / "extra" / (key + ".npz")
    with np.load(path, allow_pickle=False) as f:
        if str(f["group"]) != "extra":
            raise ValueError("expected the reserved patient group")
        np.testing.assert_array_equal(f["rows"], rows)
        x = f[field]
    if (
        x.ndim != 2
        or not 1 <= x.shape[1] <= 512
        or len(x) != len(rows)
        or not np.isfinite(x[:CONTEXT]).any()
        or np.isinf(x).any()
    ):
        raise ValueError("missing or invalid measurements")
    return x, digest(path)


REQUIRED = {
    "large": [["recorded", "view_large"]],
    "numeric": [["recorded", "view_series"]],
    "both": [["recorded", "view_large"], ["recorded", "view_series"]],
}
BASELINES = ("routine", "documented", "both_routine", "means")


def check_plan(doc):
    if (
        set(doc) != {"methods", "text", "combined", "rationale"}
        or not doc["rationale"].strip()
    ):
        raise ValueError("expected primary choices and rationale")
    how = doc["methods"]
    if (
        any(how.get(k) != v for k, v in REQUIRED.items())
        or set(how) & set(BASELINES)
        or not all(doc[k] in how for k in ("text", "combined"))
    ):
        raise ValueError("missing required reference or conflicting choice")
    for k, v in how.items():
        if not k.isidentifier() or not v or len({tuple(r) for r in v}) != len(v):
            raise ValueError("invalid predictor name or duplicate feature set")


def prepared(a):
    draft = json.loads(a.plan.read_text())
    check_plan(draft)
    code = [
        Path(__file__),
        Path(__file__).with_name("reader_summary.py"),
        Path(sim.__file__),
        Path(reader_holdout.__file__),
        Path(reader_outputs.__file__),
        Path(__file__).with_name("reader_diagnostics.py"),
        Path(__file__).with_name("calibration_bins.py"),
        Path(metrics.__file__),
        Path(extra_panel.__file__),
        Path(__file__).with_name("notes_panel.py"),
        Path(__file__).with_name("history.py"),
        *sorted(Path(network.__file__).parent.glob("*.py")),
    ]
    model = digest(a.model)
    if model != PROJECTION:
        raise ValueError("unexpected treatment weights")
    common = {
        "algorithm": model,
        "code": file_sha(code),
        "n": CONTEXT,
        "q": QUERY,
        "groups": list(NAMES),
        "plan": draft,
        "version": "reader-reserved-2",
        "forecasts": bool(getattr(a, "retain_predictions", False)),
        "meta": digest(a.root / "manifest.json"),
        "table": digest(a.root / "train/documented.fp64.npy"),
        "scenarios": list(sim.LAWS),
        "policies": list(sim.POLICIES),
        "draws": sim.REPEATS,
        "outcomes": list(sim.ENDPOINTS),
        "routine": list(BASIC),
    }
    group_device = getattr(a, "group_device", None)
    if group_device and not getattr(a, "compare_weights", None):
        raise ValueError("group comparison requires the reference prediction bank")
    if getattr(a, "compare_weights", None):
        from .reader_weights import selection

        a.secondary_models, common["secondary"] = selection(
            a.compare_weights, a.model, draft, group_device=group_device
        )
    results = []
    stamps = {}
    for key, rows in reader_holdout.select(a.root):
        if len(rows) != CONTEXT + QUERY or len(np.unique(rows)) != len(rows):
            raise ValueError("invalid patient split")
        refs = {}
        values = {}
        sources = {}
        for name, sequence in draft["methods"].items():
            parts = []
            for loc, col in sequence:
                if (loc, col) not in refs:
                    tensor, identity = batch(a.inputs, key, loc, col, rows)
                    refs[loc, col] = tensor
                    if sources.setdefault(loc, identity) != identity:
                        raise ValueError("input changed while building the study")
                parts.append(refs[loc, col])
            values[name] = np.column_stack(parts)
        stamps[key] = {
            "selection": checksum(rows.tolist()),
            "sources": sources,
            "width": {k: v.shape[1] for k, v in values.items()},
        }
        results.append((key, rows, values))
    common["inputs"] = stamps
    return common, results


def check(a):
    protocol, samples = prepared(a)
    identity = checksum(protocol)
    path = a.out / "protocol.json"
    if not a.frozen:
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("a different comparison already exists")
        write(path, protocol)
        print(identity, flush=True)
        return None
    if identity != a.frozen or json.loads(path.read_text()) != protocol:
        raise ValueError("frozen reader set or scoring procedure changed")
    return protocol, samples


def feature_sets(i, values, table, names):
    regular = table[:, [names.index(t) for t in BASIC]]
    rng = np.random.default_rng([838005, i])
    return {
        **values,
        "routine": regular,
        "documented": table[:, rng.permutation(table.shape[1])],
        "both_routine": np.column_stack((values["both"], regular)),
    }


def supported(case):
    if case.event is None:
        return True
    for arm in (0.0, 1.0):
        patients = case.treatment == arm
        if (
            not patients.any()
            or not km_influence(
                case.response[patients] / case.horizon, case.event[patients]
            )[1]
        ):
            return False
    return True


def observed(x, case, endpoint):
    # Copy only the study inputs into the frozen estimator's interface.
    return Study(
        x[:CONTEXT],
        case.treatment,
        case.response,
        x[CONTEXT:],
        endpoint,
        case.event,
        case.horizon,
    )


def estimate(x, case, endpoint, model, unadjusted):
    study = observed(x, case, endpoint)
    mu = extra_panel.means(study) if unadjusted else extra_panel.predict(study, model)
    # All inference has completed before the reference surfaces enter scoring.
    example = Example(study, case.target, case.unit, {})
    return metrics.score(mu, example)


def path_for(a, i, r, law, policy, endpoint):
    return (
        a.out
        / "scores"
        / str(i)
        / str(r)
        / (law + "_" + policy + "_" + endpoint + ".json")
    )


def oracle_id(case):
    """Check ordered query responses without exposing them to a candidate."""
    from hashlib import sha256

    return sha256(np.asarray(case.target, dtype="<f8").tobytes()).hexdigest()


def study_id(case):
    from hashlib import sha256

    hasher = sha256(
        json.dumps(case.description, sort_keys=True, allow_nan=False).encode()
    )
    for x in (case.treatment, case.response, case.event, case.target):
        if x is not None:
            hasher.update(np.asarray(x, dtype="<f8").tobytes())
    return hasher.hexdigest()


def run(a, samples, secondary=None):
    retain = getattr(a, "retain_predictions", False)
    group_device = (secondary or {}).get("group_comparison", {}).get("device")
    if group_device:
        import torch

        torch.set_num_threads(1)
        if group_device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.125)
    if secondary:
        from . import reader_weights
    start = time.monotonic()
    model = network.load(a.model)
    names = json.loads((a.root / "manifest.json").read_text())["documented_columns"]
    clinical = np.load(a.root / "train/documented.fp64.npy", mmap_mode="r")
    finished = 0
    for i in a.indices:
        key, rows, values = samples[i]
        table = clinical[rows]
        ready = feature_sets(i, values, table, names)
        u = sim.ranks(table, CONTEXT)
        for r in a.repeats:
            for law in sim.LAWS:
                surface = sim.mechanism(u, CONTEXT, i, law, r)
                for endpoint in sim.ENDPOINTS:
                    for policy in sim.POLICIES:
                        path = path_for(a, i, r, law, policy, endpoint)
                        case = sim.observe(surface, endpoint, policy)
                        spec = {
                            "cohort": key,
                            "digest": study_id(case),
                            "oracle": oracle_id(case),
                            "frozen": a.frozen,
                            "labels": {
                                **case.description,
                                "supported": supported(case),
                            },
                        }
                        archives = {}
                        if path.is_file():
                            doc = json.loads(path.read_text())
                            if doc["spec"] != spec:
                                raise ValueError("stale predictions")
                            scores = doc["scores"]
                            extra = doc.get("secondary", {})
                            archives = doc.get("forecasts", {})
                            if retain:
                                reader_outputs.verify(path, scores, archives)
                            elif archives:
                                raise ValueError("unexpected prediction archive")
                        else:
                            scores = {}
                            extra = {}
                        if secondary:
                            reader_weights.verify(scores, extra, secondary)
                        elif extra:
                            raise ValueError("unexpected secondary scores")
                        if not spec["labels"]["supported"]:
                            if scores:
                                raise ValueError("cannot report extrapolated outcomes")
                            write(path, {"spec": spec, "scores": {}})
                            print(
                                i,
                                r,
                                law,
                                endpoint,
                                policy,
                                "no horizon support",
                                flush=True,
                            )
                            continue
                        methods = {**ready, "means": ready["large"]}
                        if not set(scores) <= set(methods):
                            raise ValueError("unknown result")
                        for name, x in methods.items():
                            if name in scores:
                                continue
                            study = observed(x, case, endpoint)
                            compared = secondary and name in secondary["readers"]
                            if compared:
                                arm_means = reader_weights.predict(
                                    study, a.secondary_models, group_device=group_device
                                )
                            else:
                                mu = (
                                    extra_panel.means(study)
                                    if name == "means"
                                    else extra_panel.predict(study, model)
                                )
                                arm_means = {"reference": mu}
                            if retain:
                                archives[name] = reader_outputs.save(
                                    path, name, arm_means, len(study.query)
                                )
                            # Only the scoring stage has access to query labels or means.
                            ex = Example(study, case.target, case.unit, {})
                            values = {
                                k: metrics.score(v, ex) for k, v in arm_means.items()
                            }
                            scores[name] = values["reference"]
                            if compared:
                                extra[name] = values
                            block = {"spec": spec, "scores": scores}
                            if retain:
                                block["forecasts"] = archives
                            if secondary:
                                block["secondary"] = extra
                            write(path, block)
                            finished += 1
                        print(
                            i,
                            r,
                            law,
                            endpoint,
                            policy,
                            finished,
                            round(time.monotonic() - start, 1),
                            flush=True,
                        )


def main(a):
    entry = check(a)
    if entry is None:
        return
    protocol, samples = entry
    if a.report:
        from .reader_summary import report

        report(a, protocol, path_for)
        if "secondary" in protocol:
            from . import reader_weights

            reader_weights.report(a, protocol, path_for)
        if protocol["forecasts"]:
            from . import reader_diagnostics

            reader_diagnostics.audit(a, protocol, samples)
    else:
        if len(set(a.indices)) != len(a.indices) or len(set(a.repeats)) != len(
            a.repeats
        ):
            raise ValueError("duplicate cases")
        run(a, samples, protocol.get("secondary"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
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
        "--compare-weights",
        type=Path,
        help="optional secondary comparison of frozen combination rules",
    )
    p.add_argument(
        "--group-device",
        choices=("cpu", "cuda"),
        help="include the secondary comparison of curvature and mean alignment",
    )
    p.add_argument(
        "--retain-predictions",
        action="store_true",
        help="archive only the two-arm query forecasts for further audit",
    )
    p.add_argument("--frozen")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if not args.frozen and (
        args.report
        or len(args.indices) != len(NAMES)
        or len(args.repeats) != sim.REPEATS
    ):
        p.error("first freeze the full design")
    main(args)
