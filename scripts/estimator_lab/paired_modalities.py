"""Hold the patients, factual outcomes and treatment estimator fixed.

Append the same temporal features to two larger text encoders. Also compare
the compact text reader with simple recent values and observation times.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from oci.trajectory_learning.observations import Records

from .confirm_models import digest
from .raw_histories import split


def recent(obs, n, width=32):
    """Two outputs per channel on the most frequently observed channels.

    Resolve multiple values on the same last day by averaging. For constant
    indicators, e.g. recorded visits, use the log observation count. Otherwise
    use the most recent value, with its context mean for missing readings.
    The second column encodes recency, with zero for never observed.
    """
    if not 2 <= n <= obs.n or width < 1 or min(len(obs.keys), len(obs.row)) == 0:
        raise ValueError("need context and available numeric measurements")
    shape = (obs.n, len(obs.keys))
    last = np.full(shape, -np.inf)
    ix = (obs.row, obs.channel)
    np.maximum.at(last, ix, obs.day)
    count = np.zeros(shape)
    np.add.at(count, ix, 1.0)
    last_day = obs.day == last[ix]
    ids = (obs.row[last_day], obs.channel[last_day])
    val = np.zeros(shape)
    freq = np.zeros(shape)
    np.add.at(val, ids, obs.value[last_day])
    np.add.at(freq, ids, 1.0)
    val /= np.maximum(1.0, freq)
    coverage = (count[:n] > 0).sum(0)
    order = sorted(np.flatnonzero(coverage), key=lambda i: (-coverage[i], obs.keys[i]))
    if not order:
        raise ValueError("no observed context channels")
    outputs = []
    names = []
    for j in order[:width]:
        seen = count[:, j] > 0
        x = val[:n, j][seen[:n]]
        if np.ptp(x) < 1e-8:
            value = np.log1p(count[:, j])
        else:
            value = np.where(seen, val[:, j], x.mean())
        # day 0 is allowed. The logarithm contains no query-derived parameter.
        when = np.where(seen, 1.0 / (1.0 + np.log1p(-last[:, j])), 0.0)
        outputs.extend([value, when])
        names.append(obs.keys[j])
    return np.column_stack(outputs), names


def join(text, group, key, rows):
    file = text / group / (key + ".npz")
    with np.load(file, allow_pickle=False) as f:
        if str(f["group"]) != group:
            raise ValueError("mismatched text condition")
        np.testing.assert_array_equal(rows, f["rows"])
        x = f["learned_fusion"]
    if x.ndim != 2 or len(x) != len(rows) or not np.isfinite(x).all():
        raise ValueError("incomplete learned record")
    return x, digest(file)


def run(a):
    dest = a.out / "values"
    dest.mkdir(parents=True, exist_ok=False)
    pack = {"method": digest(Path(__file__)), "groups": {}}
    for key, rows in split(a.root, "develop"):
        source = a.series / (key + ".npz")
        observations = Records.load(source, rows)
        control, names = recent(observations, 4096)
        if len(rows) != 4608 or len(names) != 32:
            raise ValueError("unexpected sample size or channel coverage")
        pack["groups"][key] = {"channels": names, "source": digest(source)}
        for group in ("develop", "indirect"):
            data = a.neural / "combinedSeries" / "values" / group / (key + ".npz")
            with np.load(data) as f:
                if str(f["group"]) != group:
                    raise ValueError("mismatched source conditions")
                np.testing.assert_array_equal(rows, f["rows"])
                z = f["learned_series"]
                old = f["learned_text"]
            full, source1 = join(a.neural / "dirFull" / "values", group, key, rows)
            repeat, source2 = join(a.neural / "dirPaired" / "values", group, key, rows)
            version = digest(data) + source1 + source2 + pack["method"] + digest(source)
            out = dest / group / (key + ".npz")
            out.parent.mkdir(exist_ok=True, parents=True)
            with out.open("xb") as f:
                np.savez(
                    f,
                    rows=rows,
                    group=group,
                    model=version,
                    learned_recent=np.column_stack([old, control]),
                    learned_larger=np.column_stack([full, z]),
                    learned_repeated=np.column_stack([repeat, z]),
                )
            pack["groups"][key][group] = digest(out)
        print(key, len(names), old.shape, full.shape, repeat.shape, flush=True)
    (a.out / "manifest.json").write_text(json.dumps(pack, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--neural", type=Path, default=Path("lab/neural"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    run(p.parse_args())
