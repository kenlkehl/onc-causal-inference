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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    generate(parser.parse_args().out)
