"""Measurement statistics of a corpus profile against the record realism targets."""

from __future__ import annotations

from array import array
from collections import defaultdict

import numpy as np

from .contract import (
    LLM_SHARE_TOLERANCE,
    MEDIAN_TOLERANCE,
    NOTE_TYPES,
    PATIENT_NOTES_MEDIAN,
    PATIENT_NOTES_P90,
    PATIENT_WORDS_MEDIAN,
    PILOT_MIN_KEPT_PER_CONTEXT,
)

KEPT_BUCKETS = ((1, 20), (21, 40), (41, 80), (81, 150), (151, None))


def quantiles(values) -> dict:
    x = np.asarray(values if isinstance(values, array) else list(values), dtype=float)
    if not len(x):
        return {"n": 0, "median": None, "p10": None, "p90": None, "p99": None, "mean": None, "min": None,
                "max": None}
    q = np.quantile(x, [0.5, 0.1, 0.9, 0.99])
    return {"n": int(len(x)), "median": round(float(q[0]), 2), "p10": round(float(q[1]), 2),
            "p90": round(float(q[2]), 2), "p99": round(float(q[3]), 2), "mean": round(float(x.mean()), 2),
            "min": round(float(x.min()), 2), "max": round(float(x.max()), 2)}


def bucket_label(n: int) -> str:
    for lo, hi in KEPT_BUCKETS:
        if n >= lo and (hi is None or n <= hi):
            return f"{lo}-{hi}" if hi is not None else f"{lo}+"
    return "0"


class NoteStats:
    """Accumulate compact counts and lengths instead of retaining millions of dicts."""

    def __init__(self):
        self.lengths = defaultdict(lambda: array("I"))
        self.narrative = defaultdict(int)
        self.by_patient = defaultdict(lambda: defaultdict(int))
        self.counts = defaultdict(int)
        self.words = defaultdict(int)
        self.total_words = self.total_narrative = self.copied = self.n = 0

    def append(self, note: dict):
        pid, kind, length = note["patient_id"], note["note_type"], note["words"]
        self.lengths[kind].append(length)
        self.narrative[kind] += note["narrative_words"]
        self.by_patient[pid][kind] += 1
        self.counts[pid] += 1
        self.words[pid] += length
        self.total_words += length
        self.total_narrative += note["narrative_words"]
        self.copied += note.get("copied_words", 0)
        self.n += 1

    def __len__(self):
        return self.n


def profile(notes: list[dict] | NoteStats, patients: list[dict]) -> dict:
    """Per-type and per-patient length and share statistics."""
    stats = notes if isinstance(notes, NoteStats) else NoteStats()
    if stats is not notes:
        for note in notes:
            stats.append(note)
    ids = [p["patient_id"] for p in patients]
    out: dict = {"patients": len(ids), "notes": len(notes), "per_type": {}, "per_patient": {}, "acceptance": {}}
    checks: dict = {}
    for name, target in NOTE_TYPES.items():
        rows = stats.lengths[name]
        total = sum(rows)
        share = (stats.narrative[name] / total) if total else None
        w = quantiles(rows)
        out["per_type"][name] = {
            "label": target.label,
            "notes_per_patient": quantiles(stats.by_patient[i].get(name, 0) for i in ids),
            "words_per_note": w,
            "llm_share": round(share, 4) if share is not None else None,
            "target": {"median_words": target.median_words, "min_words": target.min_words,
                       "max_words": target.max_words, "llm_share": target.llm_share},
        }
        if rows:
            checks[name] = {
                "median_within_15pct": abs(w["median"] - target.median_words) <= MEDIAN_TOLERANCE * target.median_words,
                "p10_p90_inside_range": target.min_words <= w["p10"] and w["p90"] <= target.max_words,
                "llm_share_within_0.10": abs(share - target.llm_share) <= LLM_SHARE_TOLERANCE,
            }
    total = stats.total_words
    notes_q = quantiles(stats.counts[i] for i in ids)
    words_q = quantiles(stats.words[i] for i in ids)
    out["per_patient"] = {
        "notes": notes_q,
        "words": words_q,
        "words_per_note": quantiles(array("I", (x for v in stats.lengths.values() for x in v))),
        "llm_share": round(stats.total_narrative / total, 4) if total else None,
    }
    by_cohort: dict = defaultdict(int)
    for p in patients:
        by_cohort[p["cohort"]] += 1
    out["acceptance"] = {
        "note_types": checks,
        "patient_notes_median_in_range": bool(ids) and PATIENT_NOTES_MEDIAN[0] <= notes_q["median"]
        <= PATIENT_NOTES_MEDIAN[1],
        "patient_notes_p90_near_target": bool(ids) and abs(notes_q["p90"] - PATIENT_NOTES_P90)
        <= MEDIAN_TOLERANCE * PATIENT_NOTES_P90,
        "patient_words_median_in_range": bool(ids) and PATIENT_WORDS_MEDIAN[0] <= words_q["median"]
        <= PATIENT_WORDS_MEDIAN[1],
        "min_patients_per_context": min(by_cohort.values()) if by_cohort else 0,
        "pilot_size_met": bool(by_cohort) and min(by_cohort.values()) >= PILOT_MIN_KEPT_PER_CONTEXT,
    }
    flags = [v for c in checks.values() for v in c.values()]
    flags += [out["acceptance"][k] for k in ("patient_notes_median_in_range", "patient_words_median_in_range")]
    out["acceptance"]["all_length_and_share_targets_met"] = bool(flags) and all(flags)
    return out


def format_profile(prof: dict, title: str = "") -> str:
    """A plain-text table of the profile against the targets."""
    lines = [title] if title else []
    lines.append(f"patients {prof['patients']}, notes {prof['notes']}")
    head = (f"{'note type':<22}{'n/pt':>6}{'median':>8}{'target':>8}{'p10':>7}{'p90':>7}{'range':>12}"
            f"{'share':>7}{'target':>7}  ok")
    lines.append(head)
    for name, t in prof["per_type"].items():
        w = t["words_per_note"]
        tg = t["target"]
        ok = prof["acceptance"]["note_types"].get(name)
        flag = "-" if ok is None else ("yes" if all(ok.values()) else "NO " + ",".join(k for k, v in ok.items()
                                                                                     if not v))
        if w["n"]:
            lines.append(f"{name:<22}{t['notes_per_patient']['mean']:>6.2f}{w['median']:>8.0f}{tg['median_words']:>8}"
                         f"{w['p10']:>7.0f}{w['p90']:>7.0f}{tg['min_words']:>6}-{tg['max_words']:<5}"
                         f"{t['llm_share']:>7.2f}{tg['llm_share']:>7.2f}  {flag}")
        else:
            lines.append(f"{name:<22}{0:>6.2f}{'-':>8}{tg['median_words']:>8}")
    pp = prof["per_patient"]
    lines.append(f"notes per patient: median {pp['notes']['median']}, p10 {pp['notes']['p10']}, "
                 f"p90 {pp['notes']['p90']}, p99 {pp['notes']['p99']}, max {pp['notes']['max']} "
                 f"(target median {PATIENT_NOTES_MEDIAN[0]}-{PATIENT_NOTES_MEDIAN[1]}, p90 about {PATIENT_NOTES_P90})")
    lines.append(f"words per patient: median {pp['words']['median']}, p10 {pp['words']['p10']}, "
                 f"p90 {pp['words']['p90']}, p99 {pp['words']['p99']}, min {pp['words']['min']}, "
                 f"max {pp['words']['max']} (target median {PATIENT_WORDS_MEDIAN[0]}-{PATIENT_WORDS_MEDIAN[1]})")
    lines.append(f"LLM share of all words: {pp['llm_share']}")
    acc = prof["acceptance"]
    lines.append(f"length and share targets met: {acc['all_length_and_share_targets_met']}; "
                 f"patients per context: {acc['min_patients_per_context']} "
                 f"(pilot needs {PILOT_MIN_KEPT_PER_CONTEXT})")
    return "\n".join(lines)


__all__ = ["KEPT_BUCKETS", "bucket_label", "format_profile", "profile", "quantiles"]
