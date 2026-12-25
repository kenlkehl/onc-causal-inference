"""Check the public rerun across the Round 8 worker and launcher retirement.

Run with --current on the closing checkout to also check its exact public
source fingerprints. All operations are read-only. No fitting is requested.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DOC = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def raw_results(data):
    clean = {key: value for key, value in data.items() if key != "source"}
    if type(data["results"]) is list:
        clean["results"] = []
        for r in data["results"]:
            if r["source"] != data["source"]:
                raise ValueError("Inconsistent public source binding")
            clean["results"].append({k: v for k, v in r.items() if k != "source"})
    return json.dumps(clean, allow_nan=False, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--current", action="store_true", help="Also bind to current local sources."
    )
    args = parser.parse_args()
    closing = {}
    for tag, n in (("probes", 65), ("safeguards", 242)):
        filename = f"{tag}.json"
        original = read(DOC / "public" / filename)
        repeated = read(DOC / "public" / "closing" / filename)
        if (
            original["source"] == repeated["source"]
            or len(original["results"]) != n
            or raw_results(original) != raw_results(repeated)
        ):
            raise ValueError(f"Unexpected change across retirement for {tag}")
        closing[tag] = repeated
        print(f"Matched {n} {tag} across retirement, including unfavorable outcomes.")
    if args.current:
        sys.path.insert(0, str(DOC.parents[2]))
        from scripts.swarm.round8_probes import validate_public
        from scripts.swarm.round8_safeguards import validate_safeguards

        validate_public(closing["probes"], read(DOC / "lock.json"))
        validate_safeguards(closing["safeguards"])
        print("Closing public source bindings match this checkout.")


if __name__ == "__main__":
    main()
