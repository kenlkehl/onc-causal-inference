"""Report attrition and writing effort by writer without reading patient text or latent truth."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq


def report(root: Path) -> dict:
    counts = defaultdict(Counter)
    strata = {name: defaultdict(Counter) for name in ("writer_family", "history_days", "style", "joint")}
    lengths = defaultdict(list)
    problems = defaultdict(Counter)
    failed_checks = defaultdict(Counter)
    for path in sorted((root / "cohorts").glob("*/done/part-*.json")):
        summary = json.loads(path.read_text())["summary"]
        source = summary["source"]
        kept = set(summary["kept_ids"])
        tokens, repairs, missing = Counter(), Counter(), set()
        for pid, (writer, _, _) in source.items():
            counts[writer]["planned"] += 1
            counts[writer]["kept"] += int(int(pid) in kept)
        for pid, reason in summary["drop_reasons"].items():
            problems[source[pid][0]][reason.partition("(")[2].partition(")")[0]] += 1
        qc = path.parent.parent / "qc" / path.with_suffix(".jsonl").name
        with qc.open() as rows:
            for line in rows:
                result = json.loads(line)
                pid = str(result["patient_id"])
                for attempt in result["attempts"]:
                    repairs[pid] += int(attempt["repair"] > 0)
                    if attempt.get("completion_tokens") is not None:
                        tokens[pid] += attempt["completion_tokens"]
                    elif attempt.get("attempt") or attempt.get("repair"):
                        missing.add(pid)
                if not result["passed"]:
                    writer = source[str(result["patient_id"])][0]
                    failed_checks[writer].update(result["attempts"][-1]["failed"])
        index = path.parent.parent / "notes_index" / path.with_suffix(".parquet").name
        words = Counter()
        fields = ["patient_id", "requests", "patient_kept", "rendered_words"]
        for row in pq.read_table(index, columns=fields).to_pylist():
            pid = row["patient_id"]
            writer = source[str(pid)][0]
            if row["requests"] and str(pid) not in tokens:
                missing.add(str(pid))
            counts[writer]["requests"] += row["requests"]
            counts[writer]["notes_requested"] += int(row["requests"] > 0)
            counts[writer]["notes_retried"] += int(row["requests"] > 1)
            counts[writer]["extra_requests"] += max(0, row["requests"] - 1)
            if row["patient_kept"]:
                counts[writer]["kept_notes"] += 1
                words[pid] += row["rendered_words"]
        for pid, (writer, days, style) in source.items():
            for name, key in (("writer_family", writer), ("history_days", str(days)), ("style", style),
                              ("joint", f"{writer}/{days}/{style}")):
                group = strata[name][key]
                group["kept" if int(pid) in kept else "dropped"] += 1
                group["repairs"] += repairs[pid]
                group["tokens"] += tokens[pid]
                group["unknown"] += int(pid in missing)
        for pid, total in words.items():
            lengths[source[str(pid)][0]].append(total)
    if not counts:
        raise ValueError("no completed mixed-writer shards")
    status = "passed" if (root / "manifest.json").exists() else (
        "failed" if (root / "drop_report.json").exists() else "incomplete")
    writers = {}
    for name, values in sorted(counts.items()):
        writers[name] = {**values, "drop_fraction": 1 - values["kept"] / values["planned"],
                         "drop_notes": dict(problems[name]),
                         "failed_checks_at_drop": dict(failed_checks[name]),
                         "median_words_kept": median(lengths[name]) if lengths[name] else None}
    # Include work on dropped charts. Older shards lack API usage, so never impute it from words.
    breakdown = {}
    for name, groups in strata.items():
        breakdown[name] = {}
        for key, group in sorted(groups.items()):
            total = group["kept"] + group["dropped"]
            breakdown[name][key] = {
                "kept": group["kept"], "dropped": group["dropped"], "drop_fraction": group["dropped"] / total,
                "mean_repairs": group["repairs"] / total,
                "mean_completion_tokens": None if group["unknown"] else group["tokens"] / total,
            }
    return {"corpus_qc": status, "writers": writers, "by_source": breakdown}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    print(json.dumps(report(parser.parse_args().corpus), indent=2))
