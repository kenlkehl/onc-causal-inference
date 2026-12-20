"""Audit previous exploratory use of proposed evaluation patients.

Checks an earlier design that sampled a fresh history subset for *each*
mechanism, in addition to the fixed populations in history_overlap. Only
aggregate counts leave the audit. No new assignment or response is drawn.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import history_overlap, metrics, notes_panel, reader_holdout, reader_summary
from .history import DEVELOP, cohorts


def earlier(populations, saved):
    all_context = []
    all_queries = []
    for i, name in enumerate(DEVELOP):
        # Verify this deterministic reconstruction against a saved study
        # fingerprint before inferring the row selections in that design.
        block = saved / f"block_{i}.jsonl"
        with block.open() as f:
            expected = [
                (row["labels"], row["sha"])
                for row in map(json.loads, f)
                if row["labels"]["view"] == "table"
            ]
        actual = [
            (ex.labels, metrics.fingerprint(ex))
            for ex in notes_panel.studies("notes_develop", i)
            if ex.labels["view"] == "table"
        ]
        if len(actual) != 3 * len(notes_panel.LAWS) or actual != expected:
            raise ValueError("cannot reproduce earlier design")
        rows = populations[name]
        for j in range(len(notes_panel.LAWS)):
            order = np.random.default_rng([72552, i, j]).permutation(len(rows))[:4608]
            all_context.append(rows[order[:4096]])
            all_queries.append(rows[order[4096:]])
    return np.unique(np.concatenate(all_context)), np.unique(
        np.concatenate(all_queries)
    )


def compare(work, prior):
    context, query = prior
    old = np.union1d(context, query)
    recap = []
    for tag, _, folder, rows in work:
        if tag != "reserved":
            continue
        n = reader_holdout.CONTEXT
        if len(rows) != n + reader_holdout.QUERY:
            raise ValueError("unexpected patient count")
        for part, indices in (("context", rows[:n]), ("query", rows[n:])):
            recap.append(
                {
                    "cohort": folder.name,
                    "portion": part,
                    "records": len(indices),
                    "earlier_fit": len(np.intersect1d(indices, context)),
                    "earlier_query": len(np.intersect1d(indices, query)),
                    "earlier_either": len(np.intersect1d(indices, old)),
                }
            )
    sites = {r["cohort"] for r in recap}
    exposed = {r["cohort"] for r in recap if r["earlier_either"]}
    if (
        len(recap) != 2 * len(reader_holdout.NAMES)
        or sites != set(reader_holdout.NAMES)
        or set(reader_summary.NEW_PATIENTS) != sites - exposed
    ):
        raise ValueError("changed membership, review prespecified population list")
    return recap


def main(out):
    home = Path("lab")
    root = home / "rich_arrays"
    work = list(history_overlap.groups(home, root))
    ids = json.loads((root / "train/patient_ids.json").read_text())
    history_overlap.inventory(ids, work)
    _, _, _, populations = cohorts(root)
    old = earlier(populations, home / "notes_develop_v1")
    results = compare(work, old)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
