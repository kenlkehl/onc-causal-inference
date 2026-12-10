"""Keep the prior-rounds challenger guide in step with the code it documents."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GUIDE = REPO / "docs" / "prior_rounds_challenger.md"
BEGIN = "<!-- BEGIN heldout_bench schema"
END = "<!-- END heldout_bench schema -->"


def test_challenger_guide_schema_matches_cli_output():
    from heldout_bench.program_schema import schema_markdown

    text = GUIDE.read_text(encoding="utf-8")
    start = text.index("\n", text.index(BEGIN)) + 1
    embedded = text[start:text.index(END)]
    assert embedded == schema_markdown(), (
        "docs/prior_rounds_challenger.md is out of date: replace the generated section with "
        "`python -m heldout_bench.cli schema --markdown`")


def test_challenger_guide_names_existing_program_keys():
    program = json.loads((REPO / "benchmarks" / "prior_rounds" / "program.json").read_text(encoding="utf-8"))
    text = GUIDE.read_text(encoding="utf-8")
    prose = text[:text.index(BEGIN)]
    for key in re.findall(r"`((?:targets|reserve_targets|novelty|tabular)\.[a-z_]+|draws_per_spec|"
                          r"submission_cap_multiplier|tag_vocabulary)`", prose):
        node = program
        for part in key.split("."):
            assert part in node, f"guide names program.json key {key!r}, which does not exist"
            node = node[part]
    for tag in re.findall(r"`([a-z]+(?:-[a-z]+)+)`", prose):
        assert tag in program["tag_vocabulary"], f"guide example tag {tag!r} is not in tag_vocabulary"


def test_challenger_guide_does_not_describe_the_training_prior():
    text = GUIDE.read_text(encoding="utf-8")
    prose = text[:text.index(BEGIN)].lower()  # the generated schema describes clinical columns only
    for word in ("legacy", "macro", "family", "families", "sparse_oci", "library/", "round_01.json",
                 "regime weight", "dirichlet", "beta-geometric"):
        assert word not in prose, f"the challenger guide must not mention {word!r}"
