"""Make a small standalone, synthetic two-arm text study for the prediction CLI.

The deliberately simple language and large interaction make it possible
to inspect individual predictions. All names and responses are fictional.
This is an input example, not a benchmark or medical hypothesis.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np


def history(z):
    pattern, shape, place, history = z
    a = "narrow" if pattern < 0 else "broad"
    b = "round" if shape < 0 else "oval"
    c = "central" if place < 0 else "peripheral"
    d = "stable" if history < 0 else "increasing"
    return [
        {"day_from_index": -45, "text": f"Scan report. The signal is {a} and the focus is {b}."},
        {"day_from_index": -17, "text": f"Comparison. Location is {c}. The measured size is {d}."},
        {
            "day_from_index": -4,
            "text": f"Clinic summary. The {b} focus has a {a} signal. Location remains {c} and size is {d}.",
        },
    ]


def risks(z):
    center = 0.42 + 0.13 * z[3]
    contrast = 0.04 + 0.13 * z[0] * z[1] * z[2]
    return center + contrast * np.array([-0.5, 0.5])


def examples(n=4096, seed=9463):
    rng = np.random.default_rng(seed)
    patients = []
    for i, z in enumerate(rng.choice([-1, 1], size=(n, 4))):
        a = int(rng.random() < 0.5 + 0.23 * z[3])
        y = int(rng.random() < risks(z)[a])
        patients.append({"id": f"observed-{i}", "notes": history(z), "treatment": a, "y": y})
    new = []
    truth = []
    for j, z in enumerate(product((-1, 1), repeat=4)):
        person = {"id": f"new-{j}", "notes": history(z)}
        new.append(person)
        a, b = risks(z)
        truth.append({"id": person["id"], "mu0": float(a), "mu1": float(b), "cate": float(b - a)})
    return patients, new, truth


def randomized(n=4096, seed=113704):
    """New patients in a separate recognition exercise. Complete follow-up."""
    rng = np.random.default_rng(seed)
    for j, z in enumerate(rng.choice([-1, 1], size=(n, 4))):
        key = f"random-{j}"
        a = int(rng.random() < 0.5)
        yield (
            {"id": key, "notes": history(z)},
            {"id": key, "treatment": a, "probability": 0.5, "y": int(rng.random() < risks(z)[a])},
        )


def write(out, *, trial=False):
    out.mkdir(parents=True, exist_ok=False)
    c, q, g = examples()
    for name, items in [("context", c), ("query", q)]:
        (out / (name + ".jsonl")).write_text("".join(json.dumps(v) + "\n" for v in items))
    if trial:
        with (out / "trial.jsonl").open("x") as qf, (out / "responses.jsonl").open("x") as yf:
            for patient, response in randomized():
                qf.write(json.dumps(patient) + "\n")
                yf.write(json.dumps(response) + "\n")
    # The check is separate from both files read by prediction.
    (out / "check.json").write_text(json.dumps(g, indent=2) + "\n")


def compare(directory, path):
    estimates = json.loads(path.read_text())
    actual = json.loads((directory / "check.json").read_text())
    guess = estimates["patients"]
    if [row["id"] for row in actual] != [row["id"] for row in guess]:
        raise ValueError("unexpected patient order")
    print("New patient      True effect    Estimate    True risks    Estimated risks")
    for a, b in zip(actual, guess, strict=True):
        print(
            f"{a['id']:12s}      {a['cate']:8.1%}    {b['cate']:8.1%}   {a['mu0']:5.1%} {a['mu1']:5.1%}    {b['mu0']:5.1%} {b['mu1']:5.1%}"
        )
    print(
        f"Average effect    {np.mean([r['cate'] for r in actual]):8.1%}    {estimates['ate']:8.1%}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--check", type=Path)
    group.add_argument(
        "--trial",
        action="store_true",
        help="Also write a separately randomized study with complete follow-up.",
    )
    a = p.parse_args()
    if a.check:
        compare(a.directory, a.check)
    else:
        write(a.directory, trial=a.trial)
