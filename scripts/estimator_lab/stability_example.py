"""An entirely fictional tiny example for numerical and portability checks.

The labels are periodic sequences, with no known true individual effects.
The five query records contain only features.
"""

import argparse
import json
from pathlib import Path


def example(i: int, *, query: bool) -> dict:
    notes = []
    for visit in range(5):
        weight = 65.0 + 0.41 * (i % 12) - 0.41 * visit
        hgb = 10.0 + 0.13 * (i % 29) + 0.07 * visit
        wbc = 4.0 + 0.25 * (i % 35) + 0.06 * visit
        platelets = 170 + (i * visit) % 55
        text = (
            f"Follow-up visit. Weight: {weight:.1f} kg. Most recent labs: "
            f"hemoglobin {hgb:.1f} g/dL, WBC {wbc:.1f} K/uL, platelet count {platelets}. "
            "These results were reviewed today."
        )
        notes.append({"day_from_index": -175 + 40 * visit, "text": text})
    row = {"id": f"patient{i:04d}", "notes": notes}
    if not query:
        row.update(treatment=i % 2, y=int(i % 5 < 2))
    return row


def generate(out: Path) -> None:
    out.mkdir(exist_ok=False, parents=True)
    for name, patients in (("context", range(80)), ("query", range(90, 95))):
        with (out / (name + ".jsonl")).open("x", encoding="utf-8") as file:
            for i in patients:
                print(json.dumps(example(i, query=name == "query")), file=file)


def examples():
    """Generate offline format examples using invented rows, never a study folder."""
    files = {}
    for name, indices, endpoint in (
        ("notes", range(80), "binary"),
        ("new_notes", range(90, 95), None),
        ("continuous", range(80), "continuous"),
        ("followup", range(80), "rmst"),
        ("new_combined", range(90, 95), None),
    ):
        lines = []
        for i in indices:
            row = example(i, query=endpoint is None)
            if name not in ("notes", "new_notes"):
                row["x"] = [i % 3, float(i % 11) if i % 7 else None]
                row["series"] = {
                    "lab|hemoglobin|g/dL": [
                        [-175 + 40 * j, round(10 + 0.13 * (i % 29) + 0.07 * j, 1)]
                        for j in range(5)
                    ],
                    "vital|weight_kg": [
                        [-175 + 40 * j, round(65 + 0.41 * (i % 12) - 0.41 * j, 1)]
                        for j in range(5)
                    ],
                }
            if endpoint == "continuous":
                row["y"] = round(0.25 * (i % 11) - 0.2 * (i % 7), 2)
            if endpoint == "rmst":
                # Within each arm include events, early censoring and
                # follow-up through the demonstration horizon of 365 days.
                row["y"] = min(365, 36 + (41 * (i // 2) + i % 2) % 447)
                row["event"] = int(row["y"] < 365 and (i // 2) % 4 != 0)
            lines.append(json.dumps(row, allow_nan=False))
        files["examples/" + name + ".jsonl"] = ("\n".join(lines) + "\n").encode("utf-8")
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    generate(parser.parse_args().out)
