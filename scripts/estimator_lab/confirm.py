"""Freeze and run a predeclared comparison on synthetic, unsealed studies.

The score routine is the only place where each estimator's predictions meet
the conditional means. The output stores aggregate errors, no patient rows.
Negative block numbers are for integration testing.
"""

import argparse
import fcntl
import hashlib
import json
import time
import warnings
from collections import Counter
from pathlib import Path

from . import calibration_bins, chart_check, external
from .chart_inputs import DEFAULT_LANGUAGE
from .confirm_models import (
    BASE,
    Previous,
    StudyEstimator,
    Transformer,
    classical,
    digest,
)
from .history import CHECK
from .metrics import fingerprint, score

PROGRAMS = ("study", "previous", "classical", "transformer")
CLINICAL = ("table", "text", "table+text")
VIEWS = (
    *CLINICAL,
    "neural",
    "short",
    "table+short",
    "recorded",
    "semantic",
    "table+semantic",
    "vocabulary",
    "indirect",
    "adapted",
)


def implementation():
    here = Path(__file__).resolve().parents[2]
    directory = here / "scripts" / "estimator_lab"
    files = list((here / "oci" / "estimator_lab").glob("*.py"))
    files += [
        directory / (name + ".py")
        for name in (
            "chart_inputs",
            "residual_notes",
            "chart_check",
            "confirm",
            "confirm_models",
            "external",
            "metrics",
            "calibration_bins",
            "development",
            "notes_panel",
            "history",
            "text_inputs",
            "coverage",
        )
    ]
    files += [
        here / name
        for name in (
            "scripts/pfn_estimator/classical.py",
            "scripts/pfn_estimator/run.py",
            "oci/evaluation/continuous.py",
            "oci/evaluation/rmst.py",
            "oci/evaluation/reference_features.py",
            "oci/evaluation/cate_baselines.py",
            "oci/tabular_pfn/model.py",
        )
    ]
    return {str(f.relative_to(here)): digest(f) for f in sorted(files)}


def configuration(a):
    return {
        "study": digest(a.bundle / "model.json"),
        "previous": digest(a.previous),
        "alternative": digest(a.alternative) if a.alternative else None,
        "transformer": BASE,
        "source": implementation(),
        "clinical": list(CLINICAL),
        "views": list(VIEWS),
        "language": DEFAULT_LANGUAGE,
        "external": external.BLOCKS,
        "check": list(CHECK),
    }


def describe(conf):
    return hashlib.sha256(json.dumps(conf, sort_keys=True).encode()).hexdigest()


def expected_blocks(family, method):
    if family == "chart":
        return list(range(len(CHECK)))
    if family != "external":
        raise ValueError("unrecognized family")
    rows = list(range(external.BLOCKS))
    return [i for i in rows if method != "transformer" or external.setup(i)[0] <= 5000]


def verify_features(src, key, conf, views):
    names = {t for v in views for t in v.split("+")} - {"table", "recorded", "neural"}
    if "adapted" in names:
        names.remove("adapted")
        names.add("indirect")
    if "neural" in {t for v in views for t in v.split("+")}:
        names.add("text")
    for name in names:
        root = src / key
        info = json.loads((root / (name + ".json")).read_text())
        if (
            info["bundle_sha256"] != conf["study"]
            or info.get("auxiliary") != (name if name in ("vocabulary", "indirect") else None)
            or info["mode"] != name
            or info["sha256"] != digest(root / (name + ".npz"))
        ):
            raise ValueError("a chart representation changed")
        if name == "semantic" and info.get("language_settings") != conf["language"]:
            raise ValueError("different language checkpoint or reading settings")
        if info["language_model"] != (name == "semantic") or info["short"] != (name == "short"):
            raise ValueError("wrong measurement condition")


def cases(a, i, conf):
    if a.family == "external":
        yield from external.studies(i, small=i < 0)
    else:
        views = VIEWS if a.method == "study" else CLINICAL
        if i < 0:
            views = CLINICAL
        else:
            verify_features(a.features, CHECK[i], conf, views)
        yield from chart_check.studies(i, a.features, views, root=a.root)


def evaluate(fn, ex):
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        values = fn(ex.study)
    elapsed = time.perf_counter() - start
    issues = Counter(x.category.__name__ for x in log)
    if any(issubclass(x.category, RuntimeWarning) for x in log):
        raise ArithmeticError(str([str(x.message)[:180] for x in log]))
    if not values and ex.study.outcome != "rmst":
        raise ValueError("no prediction")
    return {
        "labels": ex.labels,
        "sha": fingerprint(ex),
        "scored": bool(values),
        "scores": {name: score(v, ex) for name, v in values.items()},
        "selected_curve": calibration_bins.profiles(values["selected"], ex)
        if "selected" in values
        else None,
        "warnings": dict(issues),
        "seconds": elapsed,
    }


def entry(a):
    if a.method == "study":
        return StudyEstimator(a.bundle, a.alternative)
    if a.method == "previous":
        return Previous(a.previous)
    if a.method == "classical":
        return classical
    if a.method == "transformer":
        return Transformer(a.checkpoint, a.device)
    raise ValueError("unknown method")


def score_block(a, fn, i, folder, conf):
    identity = describe(conf)
    done = folder / f"block_{i}.jsonl"
    partial = done.with_suffix(".partial")
    previous = []
    if partial.exists():
        # Truncate only a torn final line on an interrupted worker.
        with partial.open("r+b") as f:
            while True:
                point = f.tell()
                line = f.readline()
                if not line.endswith(b"\n"):
                    f.truncate(point)
                    break
                previous.append(json.loads(line))
    n = 0
    with partial.open("a") as f:
        for n, ex in enumerate(cases(a, i, conf), 1):
            if n <= len(previous):
                row = previous[n - 1]
                if (
                    row["experiment"] != identity
                    or row["sha"] != fingerprint(ex)
                    or row["labels"] != ex.labels
                ):
                    raise ValueError("partial study mismatch")
                continue
            result = evaluate(fn, ex)
            f.write(json.dumps(dict(result, experiment=identity), allow_nan=False) + "\n")
            f.flush()
            if n % 12 == 0:
                print(i, n, round(result["seconds"], 3), flush=True)
            if a.limit and n >= a.limit:
                break
    if n < len(previous) or not n:
        raise ValueError("wrong number of studies")
    partial.replace(done)


def run(a):
    if a.limit and not a.smoke:
        raise ValueError("limits are for software testing only")
    conf = configuration(a)
    code = describe(conf)
    design = a.out / "manifest.json"
    if a.lock:
        if a.smoke or a.method:
            raise ValueError("freeze before scoring")
        a.out.mkdir(exist_ok=False, parents=True)
        design.write_text(json.dumps(conf, indent=2, sort_keys=True) + "\n")
        print("locked", code, conf["study"])
        return
    if a.smoke:
        rows = [-abs(a.smoke)]
        directory = a.out / ("dry_" + code[:8])
    else:
        if not a.frozen or a.frozen != code or json.loads(design.read_text()) != conf:
            raise ValueError("program or weights do not match the freeze")
        rows = expected_blocks(a.family, a.method)
        directory = a.out
    fn = entry(a)
    folder = directory / a.family / a.method
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for i in rows:
        done = folder / f"block_{i}.jsonl"
        if done.exists():
            continue
        with (folder / f"block_{i}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
            except BlockingIOError:
                continue
            if done.exists():
                continue
            print("begin", a.family, a.method, i, flush=True)
            score_block(a, fn, i, folder, conf)
            print("done", a.family, a.method, i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--features", type=Path, default=Path("lab/confirm_features"))
    p.add_argument("--previous", type=Path, default=Path("lab/mix_12288.npz"))
    p.add_argument("--alternative", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("outputs/18460820/base/research.pt"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--method", choices=PROGRAMS)
    p.add_argument("--family", choices=("chart", "external"), default="external")
    p.add_argument("--lock", action="store_true")
    p.add_argument("--frozen")
    p.add_argument("--smoke", type=int)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
