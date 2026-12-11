"""The record realism contract's documented-column table matches each generator's copy."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONTRACT = REPO / "docs" / "design_notes" / "record_realism_targets_2026-12-11.md"
ROW = re.compile(r"^\| `([a-z0-9_]+)` \| ([a-z]+) \| (yes|no) \| ")


def contract_columns() -> dict[str, tuple[str, bool]]:
    """Name -> (type, heavy-tailed) from the contract's "Documented columns" tables."""

    text = CONTRACT.read_text()
    section = text[text.index("## Documented columns"):text.index("## Measurement")]
    out: dict[str, tuple[str, bool]] = {}
    for line in section.splitlines():
        match = ROW.match(line)
        if match:
            name, type_, heavy = match.groups()
            assert name not in out, name
            out[name] = (type_, heavy == "yes")
    return out


def test_contract_lists_the_generic_columns():
    columns = contract_columns()
    assert len(columns) == 70
    assert columns["phone_contact_count_180"] == ("count", True)
    assert columns["insurance_tier"] == ("ordinal", False)


def test_heldout_bench_copy_matches_the_contract():
    from heldout_bench.program_schema import COMMON_COLUMNS

    assert {c.name: (c.type, c.heavy_tailed) for c in COMMON_COLUMNS} == contract_columns()


def test_rich_records_copy_matches_the_contract():
    from synthetic_data.rich_records.contract import DOCUMENTED_COLUMNS

    copy = {c.name: (c.type, c.heavy_tailed) for c in DOCUMENTED_COLUMNS}
    assert len(copy) == len(DOCUMENTED_COLUMNS)
    assert copy == contract_columns()
    assert [c.name for c in DOCUMENTED_COLUMNS] == list(contract_columns())
